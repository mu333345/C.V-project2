"""Reorganise the raw VisA archive into the official 1-class split used by AnomalyDINO.

This is a thin derivative of the official script
`vendor/spot-diff-main/utils/prepare_data.py` (ECCV 2022 SPot-the-Difference, Apache-2.0),
restricted to the six categories required by the term project so that only ~1 GB is copied.

    python scripts/prepare_visa.py --visa-root data/VisA_20220922 \
        --split-file vendor/spot-diff-main/split_csv/1cls.csv \
        --save-folder data/VisA_pytorch
"""
import argparse
import csv
import os
import shutil

import numpy as np
from PIL import Image
from tqdm import tqdm

CATEGORIES = ["candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--visa-root", default="data/VisA_20220922")
    ap.add_argument("--split-file", default="vendor/spot-diff-main/split_csv/1cls.csv")
    ap.add_argument("--save-folder", default="data/VisA_pytorch")
    ap.add_argument("--split-type", default="1cls")
    ap.add_argument("--categories", default=",".join(CATEGORIES))
    args = ap.parse_args()

    cats = [c for c in args.categories.split(",") if c]
    out = os.path.join(args.save_folder, args.split_type)

    for c in cats:
        for sub in [("train", "good"), ("test", "good"), ("test", "bad"),
                    ("ground_truth", "bad")]:
            os.makedirs(os.path.join(out, c, *sub), exist_ok=True)

    rows = []
    with open(args.split_file, newline="") as f:
        reader = csv.reader(f)
        next(reader)
        rows = [r for r in reader if r and r[0] in cats]

    print(f"copying {len(rows)} files for {len(cats)} categories -> {out}")
    for obj, split, label, img_path, mask_path in tqdm(rows):
        label = "good" if label == "normal" else "bad"
        img_name = os.path.basename(img_path)
        dst = os.path.join(out, obj, split, label, img_name)
        if not os.path.exists(dst):
            shutil.copyfile(os.path.join(args.visa_root, img_path), dst)
        if split == "test" and label == "bad":
            m = Image.open(os.path.join(args.visa_root, mask_path))
            arr = np.array(m)
            arr[arr != 0] = 255
            Image.fromarray(arr).save(os.path.join(out, obj, "ground_truth", label,
                                                   os.path.basename(mask_path)))

    # quick sanity report
    for c in cats:
        n_train = len(os.listdir(os.path.join(out, c, "train", "good")))
        n_test_good = len(os.listdir(os.path.join(out, c, "test", "good")))
        n_test_bad = len(os.listdir(os.path.join(out, c, "test", "bad")))
        n_mask = len(os.listdir(os.path.join(out, c, "ground_truth", "bad")))
        print(f"{c:12s} train={n_train:4d} test_good={n_test_good:4d} "
              f"test_bad={n_test_bad:4d} masks={n_mask:4d}")


if __name__ == "__main__":
    main()
