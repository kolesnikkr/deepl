import argparse
import csv
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torchvision
from onnx import numpy_helper
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod,
                                      QuantFormat, QuantType, quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image
from sklearn.metrics import f1_score
from torchvision import transforms

CLASSES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
FP32 = "lab4_fp32.onnx"
PREP = "lab4_prep.onnx"
INT8 = "lab4_int8.onnx"
INT8_PT = "lab4_int8_per_tensor.onnx"


def read_split(path):
    parts = {"train": [], "validation": [], "test": []}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            parts[r["part"]].append((r["file"], r["label"]))
    return parts


def split_sum(rows):
    return len(rows), sum(int(Path(f).stem) for f, _ in rows)


def load_image(root, part, row, tf):
    f, c = row
    folder = "seg_train" if part == "train" else "seg_test"
    img = Image.open(Path(root) / folder / folder / c / f).convert("RGB")
    return tf(img).numpy()


def session(path):
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def onnx_logits(sess, x):
    out = []
    for i in range(0, len(x), 64):
        out.append(sess.run(None, {"input": x[i:i + 64]})[0])
    return np.concatenate(out)


def torch_logits(model, x):
    out = []
    with torch.no_grad():
        for i in range(0, len(x), 64):
            out.append(model(torch.from_numpy(x[i:i + 64])).numpy())
    return np.concatenate(out)


def metrics(logits, y, ref_pred):
    pred = logits.argmax(1)
    return {
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "accuracy": float((pred == y).mean()),
        "agreement": float((pred == ref_pred).mean()),
    }


def paired(pred_a, pred_b, y):
    ok_a, ok_b = pred_a == y, pred_b == y
    b = int((ok_a & ~ok_b).sum())
    c = int((~ok_a & ok_b).sum())
    n = len(y)
    d = (b - c) / n
    se = np.sqrt(b + c) / n
    noise = abs(b - c) <= 2 * np.sqrt(b + c)
    return {"b": b, "c": c, "delta_acc": float(d), "se": float(se), "within_noise": bool(noise)}


class Reader(CalibrationDataReader):
    def __init__(self, images):
        self.data = iter([{"input": im[None]} for im in images])

    def get_next(self):
        return next(self.data, None)


def quantize(images, out, per_channel):
    start = time.time()
    quantize_static(PREP, out, Reader(images),
                    quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8,
                    weight_type=QuantType.QInt8,
                    per_channel=per_channel,
                    calibrate_method=CalibrationMethod.MinMax)
    return time.time() - start


def channel_ranges():
    graph = onnx.load(FP32).graph
    inits = {i.name: numpy_helper.to_array(i) for i in graph.initializer}
    rows = []
    for node in graph.node:
        if node.op_type == "Conv":
            w = inits[node.input[1]]
            alpha = np.abs(w).max(axis=(1, 2, 3))
            rows.append((node.name, float(alpha.max() / np.median(alpha))))
    return rows


def print_ranges(rows):
    top = sorted(rows, key=lambda t: -t[1])[:3]
    med = float(np.median([r for _, r in rows]))
    print("| Згортка | r | log2 r |")
    print("|---|---|---|")
    for name, r in top:
        print(f"| {name} | {r:.2f} | {np.log2(r):.2f} |")
    print(f"| медіана за {len(rows)} згортками | {med:.2f} | {np.log2(med):.2f} |")
    return top, med


def cpu_name():
    try:
        if platform.system() == "Darwin":
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        if platform.system() == "Linux":
            for line in open("/proc/cpuinfo"):
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor()


def latency(x1):
    sess = {"FP32": session(FP32), "INT8": session(INT8)}
    feed = {"input": x1}
    times = {"FP32": [[], [], []], "INT8": [[], [], []]}
    for r in range(3):
        for name in ("FP32", "INT8"):
            for _ in range(20):
                sess[name].run(None, feed)
            for _ in range(100):
                t0 = time.perf_counter()
                sess[name].run(None, feed)
                t1 = time.perf_counter()
                times[name][r].append((t1 - t0) * 1000)
    res = {}
    for name, path in (("FP32", FP32), ("INT8", INT8)):
        allt = np.array(times[name]).ravel()
        res[name] = {
            "file_mb": os.path.getsize(path) / 1e6,
            "p50": float(np.percentile(allt, 50)),
            "p95": float(np.percentile(allt, 95)),
            "p50_rounds": [float(np.percentile(t, 50)) for t in times[name]],
            "times_ms": [[float(v) for v in t] for t in times[name]],
        }
    a, b = res["FP32"]["p50_rounds"], res["INT8"]["p50_rounds"]
    res["speedup"] = res["FP32"]["p50"] / res["INT8"]["p50"]
    res["size_ratio"] = res["FP32"]["file_mb"] / res["INT8"]["file_mb"]
    res["p95_ratio"] = res["FP32"]["p95"] / res["INT8"]["p95"]
    res["measured"] = bool(max(b) < min(a) or max(a) < min(b))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--ranges-only", action="store_true")
    args = ap.parse_args()

    ckpt = torch.load(args.model, map_location="cpu", weights_only=True)
    assert list(ckpt["classes"]) == CLASSES
    size = ckpt["img_size"]
    model = torchvision.models.resnet18(weights=None)
    model.fc = torch.nn.Linear(512, 6)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    tf = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    parts = read_split(args.split)
    n_train, s_train = split_sum(parts["train"])
    n_test, s_test = split_sum(parts["test"])
    print(f"train: {n_train} / {s_train}, test: {n_test} / {s_test}")
    assert (n_train, s_train) == (1200, 11993084)
    assert (n_test, s_test) == (1502, 33351444)

    results = {"split": {"train": [n_train, s_train], "test": [n_test, s_test]}}

    print("\n## 1. Експорт\n")
    start = time.time()
    dummy = torch.zeros(1, 3, size, size)
    torch.onnx.export(model, dummy, FP32, dynamo=False, opset_version=17,
                      input_names=["input"], output_names=["logits"],
                      dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}})
    export_time = time.time() - start
    print(f"час експорту: {export_time:.2f} с")
    results["export_time_s"] = export_time

    print("\n## 4. Діапазони каналів\n")
    rows = channel_ranges()
    top, med = print_ranges(rows)
    results["ranges"] = {"top3": top, "median_r": med, "median_log2_r": float(np.log2(med)),
                         "all": rows}
    if args.ranges_only:
        return

    y = np.array([CLASSES.index(c) for _, c in parts["test"]])
    x = np.stack([load_image(args.data, "test", r, tf) for r in parts["test"]]).astype(np.float32)

    sess_fp32 = session(FP32)
    z_torch = torch_logits(model, x)
    z_onnx = onnx_logits(sess_fp32, x)
    graph = onnx.load(FP32).graph
    n_bn = sum(n.op_type == "BatchNormalization" for n in graph.node)
    n_conv = sum(n.op_type == "Conv" for n in graph.node)
    pred_t, pred_o = z_torch.argmax(1), z_onnx.argmax(1)
    check = {
        "max_abs_diff": float(np.abs(z_onnx - z_torch).max()),
        "class_match": float((pred_t == pred_o).mean()),
        "f1_torch": float(f1_score(y, pred_t, average="macro")),
        "f1_onnx": float(f1_score(y, pred_o, average="macro")),
        "bn_nodes": n_bn,
        "conv_nodes": n_conv,
    }
    results["export_check"] = check
    print("\n## 1. Відповідність PyTorch / ONNX\n")
    print("| Величина | Значення |")
    print("|---|---|")
    print(f"| max abs різниця логітів | {check['max_abs_diff']:.3e} |")
    print(f"| збіг класів | {check['class_match']:.4f} |")
    print(f"| macro-F1 PyTorch | {check['f1_torch']:.4f} |")
    print(f"| macro-F1 ONNX FP32 | {check['f1_onnx']:.4f} |")
    print(f"| вузлів BatchNormalization | {n_bn} |")
    print(f"| вузлів Conv | {n_conv} |")

    print("\n## 2. Калібрування\n")
    train_rows = sorted(parts["train"], key=lambda r: r[0])
    idx = np.random.default_rng(0).permutation(1200)[:200]
    calib = [train_rows[i] for i in idx]
    n_cal, s_cal = split_sum(calib)
    per_class = {c: sum(1 for _, l in calib if l == c) for c in CLASSES}
    print(f"калібрувальна вибірка: {n_cal} / {s_cal}, {per_class}")
    assert n_cal == 200 and s_cal == 1921470
    assert per_class == {"buildings": 40, "forest": 35, "glacier": 36,
                         "mountain": 33, "sea": 29, "street": 27}
    results["calibration"] = {"n": n_cal, "sum": s_cal, "per_class": per_class}
    calib_images = [load_image(args.data, "train", r, tf) for r in calib]

    prep_start = time.time()
    quant_pre_process(FP32, PREP, skip_symbolic_shape=True)
    prep_time = time.time() - prep_start
    q_time = quantize(calib_images, INT8, True)
    print(f"час quant_pre_process: {prep_time:.2f} с, квантизації: {q_time:.2f} с")
    results["prep_time_s"] = prep_time
    results["quantize_time_s"] = q_time

    z_int8 = onnx_logits(session(INT8), x)
    quality = {
        "FP32": metrics(z_onnx, y, pred_o),
        "INT8": metrics(z_int8, y, pred_o),
    }
    quality["INT8"].update(paired(z_int8.argmax(1), pred_o, y))
    acc = quality["FP32"]["accuracy"]
    quality["single_model_se"] = float(np.sqrt(acc * (1 - acc) / len(y)))
    results["quality"] = quality

    print("\n## 3. Якість\n")
    print("| Варіант | macro-F1 | accuracy | Згода з FP32 |")
    print("|---|---|---|---|")
    for name in ("FP32", "INT8"):
        q = quality[name]
        print(f"| {name} | {q['macro_f1']:.4f} | {q['accuracy']:.4f} | {q['agreement']:.4f} |")
    q = quality["INT8"]
    print(f"b = {q['b']}, c = {q['c']}, Δacc = {q['delta_acc']:+.4f} ± {q['se']:.4f}")
    print("в межах шуму" if q["within_noise"] else "відрізняється від шуму")
    print(f"SE однієї моделі = {quality['single_model_se']:.4f}")

    print("\n## 4. Per-tensor\n")
    qt_time = quantize(calib_images, INT8_PT, False)
    z_pt = onnx_logits(session(INT8_PT), x)
    pt = metrics(z_pt, y, pred_o)
    pt.update(paired(z_pt.argmax(1), pred_o, y))
    pt["quantize_time_s"] = qt_time
    results["per_tensor"] = pt
    print("| Варіант | macro-F1 | accuracy | Згода з FP32 |")
    print("|---|---|---|---|")
    print(f"| INT8 per-channel | {q['macro_f1']:.4f} | {q['accuracy']:.4f} | {q['agreement']:.4f} |")
    print(f"| INT8 per-tensor | {pt['macro_f1']:.4f} | {pt['accuracy']:.4f} | {pt['agreement']:.4f} |")
    print(f"b = {pt['b']}, c = {pt['c']}, Δacc = {pt['delta_acc']:+.4f} ± {pt['se']:.4f}")
    print("в межах шуму" if pt["within_noise"] else "відрізняється від шуму")

    print("\n## 5. Затримка\n")
    lat = latency(x[:1].copy())
    results["latency"] = lat
    results["environment"] = {
        "cpu": cpu_name(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "onnx": onnx.__version__,
        "onnxruntime": ort.__version__,
        "threads": 1,
        "batch": 1,
    }
    print("| Варіант | Файл, МБ | p50, мс | p95, мс | p50 за раундами, мс |")
    print("|---|---|---|---|---|")
    for name in ("FP32", "INT8"):
        r = lat[name]
        rounds = ", ".join(f"{v:.2f}" for v in r["p50_rounds"])
        print(f"| {name} | {r['file_mb']:.2f} | {r['p50']:.2f} | {r['p95']:.2f} | {rounds} |")
    print(f"прискорення p50 = {lat['speedup']:.2f}, p95 = {lat['p95_ratio']:.2f}, "
          f"розмір = {lat['size_ratio']:.2f}")
    print("зміну затримки виміряно" if lat["measured"] else "зміну затримки не виміряно (відрізки перетинаються)")
    for k, v in results["environment"].items():
        print(f"{k}: {v}")

    with open("lab4_results.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
