import argparse
import copy
import json
import platform
import subprocess
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision
from sklearn.metrics import f1_score

from data import (CLASSES, MEAN, STD, build_split, check_split, eval_loader,
                  read_split, train_loader)
from model import (EVAL_MODULES, LR_BACKBONE, LR_HEAD, TOP_MODULES,
                   WEIGHT_DECAY, build, count, set_train_mode)
from utils import RUNS, choose, run_dir, sha256

EPOCHS = 8
EXPECTED_COUNTS = {"scratch": 11179590, "frozen": 3078, "unfreeze": 8396806}
TOTAL_PARAMS = 11179590


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def device_name(device):
    if device.type == "cuda":
        return torch.cuda.get_device_name(0)
    return device.type


def save_batch_figure(root, parts):
    torch.manual_seed(1)
    x, y = next(iter(train_loader(root, parts)))
    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)
    fig, axes = plt.subplots(4, 4, figsize=(8, 9))
    for i, ax in enumerate(axes.flat):
        img = (x[i] * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
        ax.imshow(img)
        ax.set_title(CLASSES[y[i]], fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    Path("figures").mkdir(exist_ok=True)
    fig.savefig("figures/batch.png", dpi=120)
    plt.close(fig)


def initial_loss(root, parts, device):
    for regime in ("scratch", "frozen"):
        model, opt = build(regime, 1, device)
        loader = train_loader(root, parts)
        set_train_mode(model, regime)
        x, y = next(iter(loader))
        with torch.no_grad():
            loss = torch.nn.functional.cross_entropy(model(x.to(device)), y.to(device))
        print(f"{regime}: L0 = {loss.item():.4f}, ln 6 = {np.log(6):.4f}")


def params_report(device):
    ok = True
    print("| Режим | Всього | requires_grad=True | Групи AdamW (параметрів, lr) | Збігається |")
    print("|---|---|---|---|---|")
    for regime in ("scratch", "frozen", "unfreeze"):
        model, opt = build(regime, 1, device)
        total = count(model.parameters())
        trainable = count(p for p in model.parameters() if p.requires_grad)
        groups = [(count(g["params"]), g["lr"]) for g in opt.param_groups]
        clean = all(p.requires_grad for g in opt.param_groups for p in g["params"])
        match = total == TOTAL_PARAMS and trainable == EXPECTED_COUNTS[regime] and clean
        ok = ok and match
        print(f"| {regime} | {total} | {trainable} | {groups} | {'так' if match else 'ні'} |")
    return ok


def yn(flag):
    return "так" if flag else "ні"


def state_check(regime, root, parts, device, proper=True):
    model, opt = build(regime, 1, device)
    loader = train_loader(root, parts)
    saved = copy.deepcopy(model.state_dict())
    if proper:
        set_train_mode(model, regime)
    else:
        model.train()
    for i, (x, y) in enumerate(loader):
        if i == 5:
            break
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(x.to(device)), y.to(device))
        loss.backward()
        opt.step()
    now = model.state_dict()
    ok = True
    print("| Режим | Модуль | Параметри змінилися | Ковзні статистики BN змінилися | Збігається з очікуваним |")
    print("|---|---|---|---|---|")
    for name in TOP_MODULES:
        pkeys = [k for k, _ in model.named_parameters() if k.startswith(name + ".")]
        skeys = [k for k in now if k.startswith(name + ".") and
                 ("running_mean" in k or "running_var" in k or "num_batches_tracked" in k)]
        p_changed = any(not torch.equal(saved[k], now[k]) for k in pkeys)
        has_bn = len(skeys) > 0
        s_changed = any(not torch.equal(saved[k], now[k]) for k in skeys)
        frozen_module = name in EVAL_MODULES[regime]
        trainable = any(p.requires_grad for k, p in model.named_parameters() if k.startswith(name + "."))
        exp_p = trainable
        exp_s = not frozen_module
        match = p_changed == exp_p and (s_changed == exp_s if has_bn else True)
        ok = ok and match
        s_txt = yn(s_changed) if has_bn else "немає BN"
        print(f"| {regime} | {name} | {yn(p_changed)} | {s_txt} | {yn(match)} |")
    if not proper:
        k1, k2 = "layer1.0.bn1.running_mean", "layer1.0.bn1.running_var"
        print(f"max |Δ running_mean| layer1.0.bn1 = {(now[k1] - saved[k1]).abs().max().item():.6e}")
        print(f"max |Δ running_var|  layer1.0.bn1 = {(now[k2] - saved[k2]).abs().max().item():.6e}")
    return ok


def git_info():
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL).strip())
        return commit, dirty
    except Exception:
        return None, None


def predict(model, loader, device):
    model.eval()
    out = []
    with torch.no_grad():
        for x, _ in loader:
            out.append(model(x.to(device)).cpu())
    return torch.cat(out).numpy()


def train_run(regime, seed, root, parts, device, split_hash):
    model, opt = build(regime, seed, device)
    loader = train_loader(root, parts)
    val = eval_loader(root, parts, "validation")
    val_y = np.array([CLASSES.index(c) for _, c in parts["validation"]])
    n = len(loader.dataset)
    losses, f1s = [], []
    start = time.time()
    for epoch in range(EPOCHS):
        set_train_mode(model, regime)
        total = 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
        logits = predict(model, val, device)
        losses.append(total / n)
        f1s.append(float(f1_score(val_y, logits.argmax(1), average="macro")))
        print(f"{regime} seed{seed} epoch {epoch + 1}: loss {losses[-1]:.4f} f1 {f1s[-1]:.4f}")
    elapsed = time.time() - start

    d = run_dir(regime, seed)
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "val_logits.npy", logits)
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, d / "model.pt")
    commit, dirty = git_info()
    log = {
        "regime": regime,
        "seed": seed,
        "epochs": EPOCHS,
        "steps_per_epoch": int(np.ceil(n / 32)),
        "total_steps": EPOCHS * int(np.ceil(n / 32)),
        "train_transform": f"RandomResizedCrop(160, scale=(0.7, 1.0)), RandomHorizontalFlip(), ToTensor(), Normalize({MEAN}, {STD})",
        "eval_transform": f"Resize((160, 160)), ToTensor(), Normalize({MEAN}, {STD})",
        "optimizer": "AdamW",
        "weight_decay": WEIGHT_DECAY,
        "adamw_defaults": {"betas": [0.9, 0.999], "eps": 1e-8, "amsgrad": False},
        "lr_head": LR_HEAD,
        "lr_backbone": LR_BACKBONE if regime == "unfreeze" else None,
        "param_groups": [{"params": count(g["params"]), "lr": g["lr"]} for g in opt.param_groups],
        "eval_modules": EVAL_MODULES[regime],
        "bn": {"momentum": 0.1, "eps": 1e-5},
        "loss": "CrossEntropyLoss(mean)",
        "train_loader": {"batch_size": 32, "shuffle": True, "drop_last": False, "num_workers": 0},
        "eval_loader": {"batch_size": 64, "shuffle": False, "num_workers": 0},
        "git_commit": commit,
        "git_dirty": dirty,
        "split_sha256": split_hash,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "device": device_name(device),
        "train_loss": losses,
        "val_f1": f1s,
        "train_time_s": elapsed,
    }
    (d / "run.json").write_text(json.dumps(log, indent=2, ensure_ascii=False))
    return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    args = ap.parse_args()
    device = get_device()

    build_split(args.data)
    parts = read_split()
    split_hash = sha256("split.csv")

    print("\nоділ\n")
    assert check_split(parts)
    save_batch_figure(args.data, parts)

    print("\nПочаткова втрата\n")
    initial_loss(args.data, parts, device)

    print("\nПараметри та групи оптимізатора\n")
    assert params_report(device)

    print("\nЩо змінюється під час навчання\n")
    for regime in ("frozen", "unfreeze"):
        assert state_check(regime, args.data, parts, device)
        print()

    print("\nДослід із model.train() у режимі frozen\n")
    state_check("frozen", args.data, parts, device, proper=False)

    print("\Сім запусків\n")
    for regime, seed in RUNS:
        train_run(regime, seed, args.data, parts, device, split_hash)

    runs = [json.loads((run_dir(r, s) / "run.json").read_text()) for r, s in RUNS]
    regime, seed = choose(runs)
    ckpt = torch.load(run_dir(regime, seed) / "model.pt", map_location="cpu")
    torch.save({
        "state_dict": ckpt,
        "regime": regime,
        "seed": seed,
        "classes": CLASSES,
        "img_size": 160,
    }, "lab3_model.pt")
    print(f"\nВибрано: {regime}, seed {seed}")


if __name__ == "__main__":
    main()
