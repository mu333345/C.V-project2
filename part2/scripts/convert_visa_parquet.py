"""Convert the HF parquet mirror of VisA into the official 1-class VisA_pytorch layout.

Layout written (identical to `spot-diff/utils/prepare_data.py --split-type 1cls`):

    <out>/1cls/<category>/train/good/<name>.JPG
    <out>/1cls/<category>/test/good/<name>.JPG
    <out>/1cls/<category>/test/bad/<name>.JPG
    <out>/1cls/<category>/ground_truth/bad/<name>.png      (binary 0/255 masks)

    python scripts/convert_visa_parquet.py --src data/visa_parquet --out data/VisA_pytorch
"""
import argparse
import io
import os

import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from tqdm import tqdm

CATEGORIES = ["candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"]


def save_split(table, dst_good, dst_bad, dst_mask, split):
    rows = table.to_pylist()
    for row in tqdm(rows, desc=f"{split}", leave=False):
        img = row["image"]
        name = os.path.basename(img["path"])
        if not name.lower().endswith((".jpg", ".jpeg", ".png")):
            name += ".JPG"
        label = int(row["label"])  # 0 = normal, 1 = anomalous
        if label == 0:
            with open(os.path.join(dst_good, name), "wb") as f:
                f.write(img["bytes"])
        else:
            with open(os.path.join(dst_bad, name), "wb") as f:
                f.write(img["bytes"])
            m = row.get("mask")
            stem = os.path.splitext(name)[0]
            if m and m.get("bytes"):
                arr = np.array(Image.open(io.BytesIO(m["bytes"])))
                arr[arr != 0] = 255
                Image.fromarray(arr).save(os.path.join(dst_mask, stem + ".png"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/visa_parquet")
    ap.add_argument("--out", default="data/VisA_pytorch")
    ap.add_argument("--categories", default=",".join(CATEGORIES))
    args = ap.parse_args()

    for cat in [c for c in args.categories.split(",") if c]:
        root = os.path.join(args.out, "1cls", cat)
        train_good = os.path.join(root, "train", "good")
        test_good = os.path.join(root, "test", "good")
        test_bad = os.path.join(root, "test", "bad")
        masks = os.path.join(root, "ground_truth", "bad")
        for d in (train_good, test_good, test_bad, masks):
            os.makedirs(d, exist_ok=True)

        tr = pq.read_table(os.path.join(args.src, f"{cat}.train-00000-of-00001.parquet"))
        te = pq.read_table(os.path.join(args.src, f"{cat}.test-00000-of-00001.parquet"))
        save_split(tr, train_good, train_good, masks, f"{cat} train")
        save_split(te, test_good, test_bad, masks, f"{cat} test")

        print(f"{cat:12s} train={len(os.listdir(train_good)):4d} "
              f"test_good={len(os.listdir(test_good)):4d} test_bad={len(os.listdir(test_bad)):4d} "
              f"masks={len(os.listdir(masks)):4d}", flush=True)


if __name__ == "__main__":
    main()
