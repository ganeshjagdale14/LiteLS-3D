"""Writes a 64^3 copy (volume, whole-tumor mask, box) of every case, used to train the localizer.

    python scripts/build_localizer_cache.py --set data.root=/data/BraTS2023-GLI

Safe to stop and restart: existing files are skipped. About 3 GB for the 1,251 cases.
"""
import argparse
import time
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from litels3d.config import add_config_args, from_args
from litels3d.data import build_cache_entry
from litels3d.splits import load_split


def main():
    cfg = from_args(add_config_args(argparse.ArgumentParser(description=__doc__)).parse_args())
    split = load_split(cfg)
    cases = split["train"] + split["val"] + split["test"]
    os.makedirs(cfg.cache_dir, exist_ok=True)
    t0, done = time.time(), 0
    for i, cid in enumerate(cases):
        out = os.path.join(cfg.cache_dir, f"{cid}.npz")
        if os.path.exists(out):
            continue
        entry = build_cache_entry(os.path.join(cfg.data.root, cid), cfg)
        with open(out + ".tmp", "wb") as f:
            np.savez(f, **entry)
        os.replace(out + ".tmp", out)
        done += 1
        if done % 25 == 0:
            print(f"[cache] {i + 1}/{len(cases)} | {(time.time() - t0) / done:.1f} s per case")
    print(f"[cache] done: {done} written to {cfg.cache_dir}")


if __name__ == "__main__":
    main()
