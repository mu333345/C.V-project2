#!/usr/bin/env python3
"""Freeze the few-shot reference sets and the calibration set.

Protocol (course PDF, Section 5.1):
  * per category, sort the normal *training* filenames
  * the first 20 sorted files are the calibration set -- they are never used
    as references and never enter a memory bank
  * the remaining pool is used for reference sampling
  * for shot n and seed k, the references are pool[k*n : (k+1)*n]

The produced JSON files are the single source of truth for Part 1, Part 2 and
Part 3: every method must read them instead of sampling its own references.

    splits/refs_shot{1,2,4,8}_seed{0,1,2}.json   {"candle": ["0836.JPG", ...], ...}
    splits/calib_indices.json                    {"candle": [20 filenames], ...}

Example
-------
python make_splits.py --data-root ~/aiaa3201/data/VisA_pytorch/1cls \
                      --out-dir   ~/aiaa3201/p2repo/splits
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

CATEGORIES = ["candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"]
SHOTS = [1, 2, 4, 8]
SEEDS = [0, 1, 2]
N_CALIB = 20
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".JPG"}


def list_images(folder: Path) -> list[str]:
    """Sorted filenames of the images inside `folder`."""
    return sorted(p.name for p in folder.iterdir()
                  if p.is_file() and p.suffix.lower() in {e.lower() for e in IMG_EXTS})


def build(data_root: Path, categories: list[str], n_calib: int):
    calib: dict[str, list[str]] = {}
    pool: dict[str, list[str]] = {}
    for cat in categories:
        files = list_images(data_root / cat / "train" / "good")
        if len(files) < n_calib + max(SHOTS):
            sys.exit(f"{cat}: only {len(files)} normal training images, "
                     f"need >= {n_calib + max(SHOTS)}")
        calib[cat] = files[:n_calib]
        pool[cat] = files[n_calib:]
    return calib, pool


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--categories", nargs="+", default=CATEGORIES)
    ap.add_argument("--n-calib", type=int, default=N_CALIB)
    ap.add_argument("--shots", nargs="+", type=int, default=SHOTS)
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = ap.parse_args()

    data_root = args.data_root.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    calib, pool = build(data_root, args.categories, args.n_calib)

    (out_dir / "calib_indices.json").write_text(json.dumps(calib, indent=2))

    written = 0
    for shot in args.shots:
        for seed in args.seeds:
            refs = {}
            for cat in args.categories:
                chunk = pool[cat][seed * shot:(seed + 1) * shot]
                if len(chunk) < shot:
                    sys.exit(f"{cat}: not enough images for shot={shot} seed={seed}")
                refs[cat] = chunk
            path = out_dir / f"refs_shot{shot}_seed{seed}.json"
            path.write_text(json.dumps(refs, indent=2))
            written += 1

    # ---- validation -------------------------------------------------------
    problems = []
    for shot in args.shots:
        for seed in args.seeds:
            refs = json.loads((out_dir / f"refs_shot{shot}_seed{seed}.json").read_text())
            for cat in args.categories:
                r = refs[cat]
                if len(r) != shot:
                    problems.append(f"{cat} shot={shot} seed={seed}: {len(r)} refs")
                if len(set(r)) != len(r):
                    problems.append(f"{cat} shot={shot} seed={seed}: duplicate refs")
                if set(r) & set(calib[cat]):
                    problems.append(f"{cat} shot={shot} seed={seed}: calibration image used as reference")
    for cat in args.categories:
        print(f"{cat:<14} total={len(calib[cat]) + len(pool[cat]):>5}  "
              f"calib={len(calib[cat])}  pool={len(pool[cat])}")

    print(f"\nwrote {written} reference files + calib_indices.json to {out_dir}")
    if problems:
        print("VALIDATION FAILED:")
        for p in problems:
            print("  -", p)
        sys.exit(1)
    print("validation OK (refs unique, disjoint from calibration set, correct shot counts)")


if __name__ == "__main__":
    main()
