import hashlib
import json
from pathlib import Path

import numpy as np

RUNS = [("scratch", 1), ("frozen", 1), ("frozen", 2), ("frozen", 3),
        ("unfreeze", 1), ("unfreeze", 2), ("unfreeze", 3)]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_dir(regime, seed):
    return Path("runs") / f"{regime}_seed{seed}"


def load_runs():
    return [json.loads((run_dir(r, s) / "run.json").read_text()) for r, s in RUNS]


def choose(runs):
    by = {}
    for r in runs:
        by.setdefault(r["regime"], []).append(r)
    best = max(by, key=lambda k: np.mean([r["val_f1"][-1] for r in by[k]]))
    run = max(by[best], key=lambda r: r["val_f1"][-1])
    return run["regime"], run["seed"]
