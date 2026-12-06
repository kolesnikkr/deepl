import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve

COLS = ["threshold", "TP", "FP", "FN", "TN", "C"]


def confusion(y, s, t):
    pred = s >= t
    pos = y == 1
    tp = int(np.sum(pred & pos))
    fp = int(np.sum(pred & ~pos))
    fn = int(np.sum(~pred & pos))
    tn = int(np.sum(~pred & ~pos))
    return tp, fp, fn, tn


def cost(fn, fp):
    return 10 * fn + fp


def candidates(y, s):
    order = np.argsort(-s, kind="stable")
    s_sorted = s[order]
    y_sorted = y[order]
    cum_tp = np.cumsum(y_sorted == 1)
    cum_fp = np.cumsum(y_sorted == 0)
    last = np.append(s_sorted[1:] != s_sorted[:-1], True)
    P = int(cum_tp[-1])
    N = int(cum_fp[-1])
    t = np.concatenate(([np.inf], s_sorted[last]))
    tp = np.concatenate(([0], cum_tp[last]))
    fp = np.concatenate(([0], cum_fp[last]))
    fn = P - tp
    tn = N - fp
    return pd.DataFrame({"threshold": t, "TP": tp, "FP": fp, "FN": fn, "TN": tn, "C": cost(fn, fp)})


def best_row(table):
    return table.iloc[int(np.argmin(table["C"].to_numpy()))]


def brute_force(y, s):
    rows = []
    for t in [np.inf] + sorted(set(s.tolist()), reverse=True):
        tp, fp, fn, tn = confusion(y, s, t)
        rows.append((t, tp, fp, fn, tn, cost(fn, fp)))
    table = pd.DataFrame(rows, columns=COLS)
    t_best = max(table.loc[table["C"] == table["C"].min(), "threshold"])
    return table, t_best


SETS = {
    "A": ([0.9, 0.7, 0.7, 0.4, 0.2, 0.1], [0, 1, 0, 1, 0, 0]),
    "B": ([0.9, 0.6, 0.3], [0, 0, 0]),
    "C": ([0.8] + [0.5] * 11 + [0.2], [1, 1] + [0] * 10 + [0]),
}


def check_search():
    ok = True
    for name, (s, y) in SETS.items():
        s = np.array(s)
        y = np.array(y)
        fast = candidates(y, s)
        slow, t_slow = brute_force(y, s)
        t_fast = best_row(fast)["threshold"]
        same = fast.equals(slow) and t_fast == t_slow
        ok = ok and same
        print(f"\nНабір {name}:")
        print(slow.to_string(index=False))
        print(f"t* швидкий = {t_fast}, перебір = {t_slow}, збіг: {same}")
    return ok


def rule(name, y, s, t):
    tp, fp, fn, tn = confusion(y, s, t)
    return {"Правило": name, "Поріг": t, "TP": tp, "FP": fp, "FN": fn, "TN": tn, "C": cost(fn, fp)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--saved", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("analysis"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True)

    with np.load(args.saved / "predictions.npz", allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}

    print("Перевірка пошуку порога")
    if not check_search():
        raise SystemExit("Перевірка не пройдена")

    yv = d["validation_y"]
    sv = d["validation_scores"]
    table = candidates(yv, sv)
    table.to_csv(args.out / "validation_candidates.csv", index=False, float_format="%.17g")
    t_star = float(best_row(table)["threshold"])

    auc = roc_auc_score(yv, sv)
    fpr, tpr, _ = roc_curve(yv, sv)
    prec, rec, _ = precision_recall_curve(yv, sv)

    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr)
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title(f"ROC, validation (AUC={auc:.4f})")
    plt.tight_layout()
    plt.savefig(args.out / "roc_validation.png", dpi=150)
    plt.close()

    plt.figure(figsize=(5, 4))
    plt.plot(rec, prec)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("PR, validation")
    plt.tight_layout()
    plt.savefig(args.out / "pr_validation.png", dpi=150)
    plt.close()

    rules = [("Стандартний поріг", 0.5), ("Мінімум вартості (t*)", t_star), ("Усі негативні", np.inf)]
    print(f"\nROC-AUC (validation) = {auc:.6f}")
    print(f"t* = {t_star!r}, кандидатів: {len(table)}")
    print(pd.DataFrame([rule(n, yv, sv, t) for n, t in rules]).to_string(index=False))

    info = {"t_star": t_star, "validation_C": int(best_row(table)["C"]), "roc_auc_validation": auc}
    (args.out / "threshold.json").write_text(json.dumps(info, indent=2) + "\n")

    yt = d["test_y"]
    st = d["test_scores"]
    rows = []
    for n, t in rules:
        r = rule(n, yt, st, t)
        r["Precision"] = r["TP"] / (r["TP"] + r["FP"]) if r["TP"] + r["FP"] > 0 else None
        r["Recall"] = r["TP"] / (r["TP"] + r["FN"]) if r["TP"] + r["FN"] > 0 else None
        rows.append(r)
    print("\nTEST")
    print(pd.DataFrame(rows).to_string(index=False))

    pred = st >= t_star
    order = np.argsort(d["test_row_ids"], kind="stable")
    errors = []
    for kind, mask in (("FP", pred & (yt == 0)), ("FN", ~pred & (yt == 1))):
        idx = [i for i in order if mask[i]][:5]
        for i in idx:
            errors.append({
                "Рядок CSV": int(d["test_row_ids"][i]),
                "Тип помилки": kind,
                "Мітка": int(yt[i]),
                "Оцінка": float(st[i]),
                "Amount": float(d["test_amount"][i]),
                "s - t*": float(st[i] - t_star),
            })
    errors = pd.DataFrame(errors)
    errors.to_csv(args.out / "test_errors.csv", index=False, float_format="%.17g")
    print("\nПерші 5 FP і 5 FN:")
    print(errors.to_string(index=False))


if __name__ == "__main__":
    main()
