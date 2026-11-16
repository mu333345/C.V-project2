#!/usr/bin/env python3
"""Build a VisA_pytorch/1cls tree from the read-only shared VisA release.

The shared copy at /data/disk1/shared/aiaa3201/project2_anomaly is read-only and
must not be copied wholesale into a home directory.  We therefore build the
VisA_pytorch layout with *symlinks* (default) so that both constraints hold:
the official directory structure is reproduced exactly, while the disk cost is
a few hundred KB instead of ~0.9 GB.

Output layout (same as spot-diff's prepare_data.py):
    <out-root>/<category>/train/good/<img>
    <out-root>/<category>/test/good/<img>
    <out-root>/<category>/test/bad/<img>
    <out-root>/<category>/ground_truth/bad/<stem>.png

Example
-------
python prepare_visa.py \
    --visa-root /data/disk1/shared/aiaa3201/project2_anomaly/VisA \
    --out-root  ~/aiaa3201/data/VisA_pytorch/1cls
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys
from collections import defaultdict
from pathlib import Path

# The six categories required by the course.
CATEGORIES = ["candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"]

# (split, label) -> sub-directory inside a category
SPLIT_SUBDIR = {
    ("train", "normal"): "train/good",
    ("test", "normal"): "test/good",
    ("test", "anomaly"): "test/bad",
}


def place(dst: Path, src: Path, mode: str) -> None:
    """Create dst as a symlink to src, or copy it."""
    if dst.exists() or dst.is_symlink():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if mode == "symlink":
        os.symlink(src, dst)
    else:
        shutil.copy2(src, dst)


def build(visa_root: Path, out_root: Path, categories: list[str], mode: str) -> dict:
    csv_path = visa_root / "split_csv" / "1cls.csv"
    if not csv_path.is_file():
        sys.exit(f"split file not found: {csv_path}")

    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    with open(csv_path, newline="") as fh:
        for row in csv.DictReader(fh):
            cat = row["object"]
            if cat not in categories:
                continue
            sub = SPLIT_SUBDIR.get((row["split"], row["label"]))
            if sub is None:
                continue

            src = visa_root / row["image"]
            if not src.is_file():
                sys.exit(f"missing image: {src}")
            place(out_root / cat / sub / src.name, src, mode)
            counts[cat][sub] += 1

            if row["mask"]:
                mask_src = visa_root / row["mask"]
                if not mask_src.is_file():
                    sys.exit(f"missing mask: {mask_src}")
                # VisA_pytorch stores the mask as <image-stem>.png
                mask_dst = out_root / cat / "ground_truth" / "bad" / f"{src.stem}.png"
                place(mask_dst, mask_src, mode)
                counts[cat]["ground_truth/bad"] += 1

    return counts


def verify(out_root: Path, categories: list[str]) -> bool:
    ok = True
    print(f"\n{'category':<14}{'train/good':>12}{'test/good':>11}{'test/bad':>10}{'gt/bad':>8}")
    print("-" * 55)
    for cat in categories:
        row = {}
        for sub in ("train/good", "test/good", "test/bad", "ground_truth/bad"):
            d = out_root / cat / sub
            row[sub] = len(list(d.iterdir())) if d.is_dir() else 0
        print(f"{cat:<14}{row['train/good']:>12}{row['test/good']:>11}"
              f"{row['test/bad']:>10}{row['ground_truth/bad']:>8}")

        if row["test/bad"] != row["ground_truth/bad"]:
            print(f"  !! {cat}: {row['test/bad']} bad images but {row['ground_truth/bad']} masks")
            ok = False
        if row["train/good"] < 28:
            print(f"  !! {cat}: only {row['train/good']} normal training images "
                  f"(need >= 20 calibration + 8 references)")
            ok = False

    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--visa-root", required=True, type=Path,
                    help="source VisA directory (contains split_csv/ and <cat>/Data/...)")
    ap.add_argument("--out-root", required=True, type=Path,
                    help="destination, e.g. ~/aiaa3201/data/VisA_pytorch/1cls")
    ap.add_argument("--categories", nargs="+", default=CATEGORIES)
    ap.add_argument("--mode", choices=["symlink", "copy"], default="symlink",
                    help="symlink (tiny, default) or copy (~0.9 GB)")
    args = ap.parse_args()

    visa_root = args.visa_root.expanduser().resolve()
    out_root = args.out_root.expanduser().resolve()

    counts = build(visa_root, out_root, args.categories, args.mode)
    if not counts:
        sys.exit("nothing was written -- check --categories and the split file")

    print(f"mode={args.mode}  source={visa_root}\n        output={out_root}")
    for cat in args.categories:
        got = dict(counts[cat])
        print(f"  {cat:<14} " + "  ".join(f"{k}={v}" for k, v in sorted(got.items())))

    ok = verify(out_root, args.categories)
    print("\n" + ("OK: dataset tree looks consistent" if ok else "FAILED: see warnings above"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
