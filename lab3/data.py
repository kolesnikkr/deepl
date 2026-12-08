import csv
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

CLASSES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
TRAIN_PER_CLASS = 200

EXPECTED = {
    ("buildings", "train"): (200, 1996761),
    ("buildings", "validation"): (218, 4837323),
    ("buildings", "test"): (219, 4837559),
    ("forest", "train"): (200, 2032625),
    ("forest", "validation"): (237, 5276962),
    ("forest", "test"): (237, 5291326),
    ("glacier", "train"): (200, 2183923),
    ("glacier", "validation"): (276, 6135652),
    ("glacier", "test"): (277, 6157250),
    ("mountain", "train"): (200, 1950345),
    ("mountain", "validation"): (262, 5789535),
    ("mountain", "test"): (263, 5849765),
    ("sea", "train"): (200, 1987613),
    ("sea", "validation"): (255, 5655068),
    ("sea", "test"): (255, 5668011),
    ("street", "train"): (200, 1841817),
    ("street", "validation"): (250, 5541845),
    ("street", "test"): (251, 5547533),
}

train_tf = transforms.Compose([
    transforms.RandomResizedCrop(160, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

eval_tf = transforms.Compose([
    transforms.Resize((160, 160)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def list_files(folder):
    return sorted(f for f in os.listdir(folder) if f.endswith(".jpg"))


def build_split(root, path="split.csv"):
    root = Path(root)
    rows = []
    rng = np.random.default_rng(0)
    for c in CLASSES:
        files = list_files(root / "seg_train" / "seg_train" / c)
        idx = np.arange(len(files))
        rng.shuffle(idx)
        for i in idx[:TRAIN_PER_CLASS]:
            rows.append((files[i], c, "train"))
    rng = np.random.default_rng(0)
    for c in CLASSES:
        files = list_files(root / "seg_test" / "seg_test" / c)
        idx = np.arange(len(files))
        rng.shuffle(idx)
        cut = len(files) // 2
        for i in idx[:cut]:
            rows.append((files[i], c, "validation"))
        for i in idx[cut:]:
            rows.append((files[i], c, "test"))
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "label", "part"])
        w.writerows(rows)
    return rows


def read_split(path="split.csv"):
    parts = {"train": [], "validation": [], "test": []}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            parts[r["part"]].append((r["file"], r["label"]))
    return parts


def check_split(parts):
    stats = {}
    for part, rows in parts.items():
        for f, c in rows:
            n, s = stats.get((c, part), (0, 0))
            stats[(c, part)] = (n + 1, s + int(Path(f).stem))
    print("| Клас | train | validation | test |")
    print("|---|---|---|---|")
    for c in CLASSES:
        cells = [f"{stats[(c, p)][0]} / {stats[(c, p)][1]}" for p in ("train", "validation", "test")]
        print(f"| {c} | " + " | ".join(cells) + " |")
    totals = []
    for p in ("train", "validation", "test"):
        n = sum(stats[(c, p)][0] for c in CLASSES)
        s = sum(stats[(c, p)][1] for c in CLASSES)
        totals.append(f"{n} / {s}")
    print("| Разом | " + " | ".join(totals) + " |")
    print("Збігається з контрольною таблицею:", stats == EXPECTED)
    sets = {p: {f for f, _ in rows} for p, rows in parts.items()}
    disjoint = not (sets["train"] & sets["validation"] or sets["train"] & sets["test"] or sets["validation"] & sets["test"])
    print("Файли не перетинаються:", disjoint)
    return stats == EXPECTED and disjoint


class Images(torch.utils.data.Dataset):
    def __init__(self, root, rows, part, tf):
        self.root = Path(root)
        self.rows = rows
        self.folder = "seg_train" if part == "train" else "seg_test"
        self.tf = tf

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        f, c = self.rows[i]
        img = Image.open(self.root / self.folder / self.folder / c / f).convert("RGB")
        return self.tf(img), CLASSES.index(c)


def train_loader(root, parts):
    ds = Images(root, parts["train"], "train", train_tf)
    return torch.utils.data.DataLoader(ds, batch_size=32, shuffle=True, drop_last=False, num_workers=0)


def eval_loader(root, parts, part):
    ds = Images(root, parts[part], part, eval_tf)
    return torch.utils.data.DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)
