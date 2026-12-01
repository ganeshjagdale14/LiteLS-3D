"""The fixed patient-level split. The file shipped in splits/ is the one used in the paper."""
import json
import os
import random


def list_cases(root):
    cases = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    if not cases:
        raise RuntimeError(f"no case folders found under {root}")
    return cases


def make_split(root, seed=42, ratios=None):
    """Shuffles the sorted case list with random.Random(seed) and cuts it at the given ratios (70/15/15)."""
    ratios = ratios or {"train": 0.70, "val": 0.15, "test": 0.15}
    cases = list_cases(root)
    random.Random(seed).shuffle(cases)
    n_train = int(round(len(cases) * ratios["train"]))
    n_val = int(round(len(cases) * ratios["val"]))
    return {"train": cases[:n_train], "val": cases[n_train:n_train + n_val], "test": cases[n_train + n_val:]}


def load_split(cfg):
    path = cfg.data.split_file
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Use the file from the repository, or run scripts/make_split.py.")
    with open(path) as f:
        return json.load(f)


def save_split(split, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(split, f, indent=2)
