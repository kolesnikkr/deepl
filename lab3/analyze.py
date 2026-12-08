import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score
from torchvision import models

from PIL import Image

from data import CLASSES, Images, eval_loader, eval_tf, read_split
from utils import RUNS, choose, load_runs, sha256


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    args = ap.parse_args()

    split_hash = sha256("split.csv")
    runs = load_runs()
    for r in runs:
        if r["split_sha256"] != split_hash:
            raise SystemExit(f"split.csv не збігається з журналом {r['regime']}_seed{r['seed']}")

    print("Сім запусків\n")
    print("| # | Режим | Зерно | Втрата train, епоха 8 | macro-F1 validation, епоха 8 | Час навчання, с |")
    print("|---|---|---|---|---|---|")
    for i, r in enumerate(runs, 1):
        print(f"| {i} | {r['regime']} | {r['seed']} | {r['train_loss'][-1]:.4f} | {r['val_f1'][-1]:.4f} | {r['train_time_s']:.0f} |")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
    colors = {"scratch": "tab:red", "frozen": "tab:blue", "unfreeze": "tab:green"}
    styles = {1: "-", 2: "--", 3: ":"}
    for r in runs:
        x = range(1, len(r["val_f1"]) + 1)
        label = f"{r['regime']} {r['seed']}"
        axes[0].plot(x, r["train_loss"], styles[r["seed"]], color=colors[r["regime"]], label=label)
        axes[1].plot(x, r["val_f1"], styles[r["seed"]], color=colors[r["regime"]], label=label)
    axes[0].set_title("Втрата на train")
    axes[1].set_title("macro-F1 на validation")
    for ax in axes:
        ax.set_xlabel("Епоха")
        ax.grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    Path("figures").mkdir(exist_ok=True)
    fig.savefig("figures/curves.png", dpi=120)
    plt.close(fig)

    f = {(r["regime"], r["seed"]): r["val_f1"][-1] for r in runs}
    fz = [f[("frozen", s)] for s in (1, 2, 3)]
    fu = [f[("unfreeze", s)] for s in (1, 2, 3)]
    f_scratch = f[("scratch", 1)]
    mean_fz, mean_fu = np.mean(fz), np.mean(fu)
    r_fz, r_fu = max(fz) - min(fz), max(fu) - min(fu)
    R = max(r_fz, r_fu)
    d_pre = mean_fz - f_scratch
    d_unf = mean_fu - mean_fz

    print("\nРозклад ефектів\n")
    print("| Величина | Значення |")
    print("|---|---|")
    for name, v in [("F_frozen (середнє)", mean_fz), ("R_frozen", r_fz),
                    ("F_unfreeze (середнє)", mean_fu), ("R_unfreeze", r_fu),
                    ("R", R), ("F_scratch,1", f_scratch),
                    ("Δ_pre", d_pre), ("Δ_unf", d_unf), ("Δ_pre + Δ_unf", d_pre + d_unf)]:
        print(f"| {name} | {v:.4f} |")
    for name, d in [("Δ_pre", d_pre), ("Δ_unf", d_unf)]:
        verdict = "різниця не відрізняється від розкиду" if abs(d) <= R else "ефект вартий перевірки, але не доведений"
        print(f"{name}: |Δ| = {abs(d):.4f}, R = {R:.4f} -> {verdict}")

    regime, seed = choose(runs)
    ckpt = torch.load("lab3_model.pt", map_location="cpu")
    assert ckpt["regime"] == regime and ckpt["seed"] == seed, "lab3_model.pt не відповідає правилу вибору"
    print(f"\n## Вибір\n\nВибрано: {regime}, seed {seed}, macro-F1 validation = {f[(regime, seed)]:.4f}")
    if abs(d_unf) <= R:
        print("|Δ_unf| <= R: вибір між frozen і unfreeze визначив шум")

    parts = read_split()
    model = models.resnet18(weights=None)
    model.fc = torch.nn.Linear(512, 6)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    logits = []
    with torch.no_grad():
        for x, _ in eval_loader(args.data, parts, "test"):
            logits.append(model(x))
    logits = torch.cat(logits)
    probs = torch.softmax(logits, dim=1).numpy()
    pred = logits.argmax(1).numpy()
    true = np.array([CLASSES.index(c) for _, c in parts["test"]])
    test_f1 = f1_score(true, pred, average="macro")
    acc = float((pred == true).mean())
    se = np.sqrt(acc * (1 - acc) / len(true))
    print("\nТест\n")
    print(f"macro-F1 test = {test_f1:.4f}")
    print(f"macro-F1 validation вибраного запуску = {f[(regime, seed)]:.4f}")
    print(f"accuracy test = {acc:.4f}, стандартна похибка = {se:.4f}")

    cm = confusion_matrix(true, pred, labels=range(6))
    print("\nМатриця плутанини (рядки - справжній клас, стовпці - передбачений):\n")
    print("| | " + " | ".join(CLASSES) + " |")
    print("|---|" + "---|" * 6)
    for i, c in enumerate(CLASSES):
        print(f"| {c} | " + " | ".join(str(v) for v in cm[i]) + " |")

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(6))
    ax.set_yticks(range(6))
    ax.set_xticklabels(CLASSES, rotation=45, ha="right")
    ax.set_yticklabels(CLASSES)
    ax.set_xlabel("Передбачений клас")
    ax.set_ylabel("Справжній клас")
    for i in range(6):
        for j in range(6):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig("figures/confusion.png", dpi=120)
    plt.close(fig)

    pairs = [(i, j, int(cm[i, j])) for i in range(6) for j in range(6) if i != j and cm[i, j] > 0]
    pairs.sort(key=lambda t: (-t[2], t[0], t[1]))
    files = {}
    for k, (name, _) in enumerate(parts["test"]):
        files.setdefault((true[k], pred[k]), []).append(k)
    for key in files:
        files[key].sort(key=lambda k: parts["test"][k][0])
    picks = []
    for rank in range(max(p[2] for p in pairs)):
        for i, j, n in pairs:
            if len(picks) < 5 and len(files[(i, j)]) > rank:
                picks.append((files[(i, j)][rank], i, j, n))

    print("\nП'ять помилок\n")
    print("| Файл | Справжній клас | Передбачений клас | Імовірність передбаченого класу | Кількість таких помилок у test |")
    print("|---|---|---|---|---|")
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.5))
    for ax, (k, i, j, n) in zip(axes, picks):
        name = parts["test"][k][0]
        p = probs[k, j]
        print(f"| {name} | {CLASSES[i]} | {CLASSES[j]} | {p:.4f} | {n} |")
        img = Image.open(Path(args.data) / "seg_test" / "seg_test" / CLASSES[i] / name).convert("RGB")
        ax.imshow(img)
        ax.set_title(f"{name}\n{CLASSES[i]} -> {CLASSES[j]} ({p:.2f})", fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig("figures/errors.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
