"""Download the VisA mirror hosted as per-class parquet files on the Hugging Face hub.

The official S3 archive throttles this machine to ~0.15 MB/s, while the HF CDN is ~6 MB/s
with parallel ranges. Files: https://huggingface.co/datasets/BrachioLab/visa

    python -u scripts/fetch_visa_hf.py --out data/visa_parquet --threads 8
"""
import argparse
import os
import subprocess
import sys

BASE = "https://huggingface.co/datasets/BrachioLab/visa/resolve/main/data/"
CATEGORIES = ["candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/visa_parquet")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--categories", default=",".join(CATEGORIES))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    for cat in [c for c in args.categories.split(",") if c]:
        for split in ["train", "test"]:
            name = f"{cat}.{split}-00000-of-00001.parquet"
            dst = os.path.join(args.out, name)
            if os.path.exists(dst) and os.path.getsize(dst) > 0:
                print(f"skip {name}", flush=True)
                continue
            print(f"==> {name}", flush=True)
            for attempt in range(4):
                r = subprocess.run([sys.executable, "-u", os.path.join("scripts", "fetch.py"),
                                    BASE + name, dst, "--threads", str(args.threads),
                                    "--chunk-mb", "4"])
                if r.returncode == 0 and os.path.exists(dst):
                    break
                print(f"retry {attempt + 1} for {name}", flush=True)
                time.sleep(5)
            else:
                raise SystemExit(f"failed to download {name}")


if __name__ == "__main__":
    main()
