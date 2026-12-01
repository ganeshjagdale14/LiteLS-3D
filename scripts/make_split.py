"""Creates the 70/15/15 patient-level split, or checks that the shipped split matches your data folder.

    python scripts/make_split.py --set data.root=/data/BraTS2023-GLI           # check the shipped file
    python scripts/make_split.py --set data.root=/data/BraTS2023-GLI --write   # (re)create it

The shipped splits/brats2023_gli_split.json is the split used in the paper; use it as it is.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from litels3d.config import add_config_args, from_args
from litels3d.splits import list_cases, make_split, save_split


def main():
    p = add_config_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    p.add_argument("--write", action="store_true", help="write the split file (overwrites it)")
    args = p.parse_args()
    cfg = from_args(args)
    cases = set(list_cases(cfg.data.root))
    if args.write or not os.path.exists(cfg.data.split_file):
        split = make_split(cfg.data.root, cfg.data.split_seed, dict(cfg.data.split_ratios))
        save_split(split, cfg.data.split_file)
        print(f"wrote {cfg.data.split_file}: " + ", ".join(f"{k} {len(v)}" for k, v in split.items()))
        return
    import json
    split = json.load(open(cfg.data.split_file))
    listed = set(sum(split.values(), []))
    print(", ".join(f"{k} {len(v)}" for k, v in split.items()))
    print(f"cases in the split file: {len(listed)}, found in {cfg.data.root}: {len(cases)}, "
          f"missing from your folder: {len(listed - cases)}")
    if listed - cases:
        print("example missing:", sorted(listed - cases)[:5])


if __name__ == "__main__":
    main()
