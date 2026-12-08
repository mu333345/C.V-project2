#!/usr/bin/env python3
"""Direction C: a lightweight patch discriminator trained on synthetic defects.

Part 3 improvement (plan section 2). One change only: the nearest-neighbour
distance is replaced by a probability from a small MLP trained on synthetic
defect variants of the *same* reference images. References, preprocessing,
resolution, aggregation (mean of the top 1 % of the map) and the evaluation code
are untouched, so the comparison with the official method is like for like.

    for each (category, shot, seed):
        refs      = ref_pool[seed*shot : (seed+1)*shot]        # identical to the official run
        synthetic = M variants per reference (colour blob / texture / scratch),
                    placed on the foreground given by the same PCA mask
        head      = 384 -> 256 -> 1 MLP, trained on patch features of
                    (synthetic defect patches = 1, clean reference patches = 0)
        score     = mean of the top 1 % of the per-patch logits on the test map

    python scripts/synth_head.py --shots 1 2 4 8 --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zlib
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scipy.ndimage import binary_dilation  # noqa: E402
from synth_probe import (CATS, pick_center, probe_blob,  # noqa: E402
                         probe_scratch, topk_mean, load_dino)

M_PER_REF = 20
TRAIN_FAMILIES = ("blob", "blob", "texture", "scratch")   # half the variants are blobs


def list_images(folder: Path):
    exts = (".jpg", ".jpeg", ".png")
    return sorted(f for f in os.listdir(folder) if os.path.splitext(f)[1].lower() in exts)


def feats(model, rgb):
    with torch.inference_mode():
        t, grid = model.prepare_image(rgb)
        tok = model.extract_features(t)
        mask = model.compute_background_mask(tok, grid, threshold=10, masking_type=True)
    return np.asarray(tok, dtype=np.float32), np.asarray(mask).reshape(grid)


def make_variant(bgr, rng, mask, kind, pool):
    h, w = bgr.shape[:2]
    cx, cy, cell = pick_center(rng, mask, h, w)
    if kind == "blob":
        o, m = probe_blob(bgr, rng, cx, cy, cell)
    elif kind == "texture":
        half = int(rng.uniform(1.0, 1.5) * cell)
        canvas = np.zeros_like(bgr)
        x0, y0 = int(max(0, cx - half)), int(max(0, cy - half))
        x1, y1 = int(min(w, cx + half)), int(min(h, cy + half))
        canvas[y0:y1, x0:x1] = cv2.resize(pool[int(rng.integers(len(pool)))], (x1 - x0, y1 - y0))
        alpha = np.zeros((h, w), np.float32)
        alpha[y0:y1, x0:x1] = 1.0
        alpha = cv2.GaussianBlur(alpha, (0, 0), max(1.0, 0.5 * cell))
        out = bgr.astype(np.float32) * (1 - alpha[..., None]) + canvas * alpha[..., None]
        o, m = np.clip(out, 0, 255).astype(np.uint8), ((alpha > 0.5) * 255).astype(np.uint8)
    else:
        o, m = probe_scratch(bgr, rng, cx, cy, cell)
    return cv2.cvtColor(o, cv2.COLOR_BGR2RGB), m


def mask_to_grid(mask_img, grid):
    gh, gw = int(grid[0]), int(grid[1])
    g = cv2.resize((mask_img > 0).astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA)
    return g >= 0.2


class Head(torch.nn.Module):
    def __init__(self, d_in=384, hidden=256):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(d_in, hidden), torch.nn.GELU(), torch.nn.Dropout(0.1),
            torch.nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_head(pos, neg, epochs=200, seed=0, device="cuda"):
    torch.manual_seed(seed)
    x = torch.from_numpy(np.concatenate([pos, neg])).to(device)
    y = torch.cat([torch.ones(len(pos)), torch.zeros(len(neg))]).to(device)
    w = torch.cat([torch.ones(len(pos)) / len(pos),
                   torch.ones(len(neg)) / len(neg)]).to(device)
    head = Head().to(device)
    opt = torch.optim.Adam(head.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = torch.nn.BCEWithLogitsLoss(weight=w)
    for _ in range(epochs):
        opt.zero_grad()
        loss = lossf(head(x), y)
        loss.backward()
        opt.step()
    head.eval()
    return head



def score_items(head, items):
    out = []
    with torch.inference_mode():
        for r in items:
            x = torch.from_numpy(r["tok"]).to("cuda")
            lg = head(x).cpu().numpy()
            m = np.full_like(lg, -np.inf)       # background = minimum
            fg = r["mask"]
            m[fg] = lg[fg]
            out.append(topk_mean(m.reshape(r["grid"])))
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path,
                    default=Path(os.path.expanduser("~/aiaa3201/data/VisA_pytorch/1cls")))
    ap.add_argument("--shots", nargs="+", type=int, default=[1, 2, 4, 8])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--categories", default=",".join(CATS))
    ap.add_argument("--n-calib", type=int, default=20)
    ap.add_argument("--probe-only", action="store_true",
                    help="evaluate only on the probe set; the VisA test set is not touched")
    ap.add_argument("--probe-shadow", type=Path, default=None,
                    help="also score the probe dataset (mechanism check)")
    ap.add_argument("--dump-scores", type=Path, default=None,
                    help="also write per-image scores, for a paired bootstrap")
    ap.add_argument("--out", type=Path, default=Path("results/part2_summary/synth_head.json"))
    # Post-hoc control for section 5: the default labels are dilated, which puts up to
    # 13-24 % of clean cells on the anomalous side. "exact" keeps only the injected
    # cells, holding everything else (references, shot, seed, budget, head) fixed.
    ap.add_argument("--label-mode", choices=["dilated", "exact"], default="dilated")
    # Exact labels yield fewer positive cells per variant (~47 vs ~158), so changing
    # the label mode alone also cuts the positive budget ~3.4x. --m-per-ref raises
    # the variant count to restore it, which is the only way to attribute a change
    # to label precision rather than to supervision volume.
    ap.add_argument("--m-per-ref", type=int, default=M_PER_REF)
    args = ap.parse_args()
    cats = [c for c in args.categories.split(",") if c]

    model = load_dino()
    results = {}
    dumped = {}
    eff = {"train_s": [], "infer_ms": [], "params": 0, "peak_gpu_mb": 0.0}
    for cat in cats:
        train_dir = args.data_root / cat / "train" / "good"
        all_train = list_images(train_dir)
        ref_pool = all_train[args.n_calib:]

        # ---- test features, extracted once per category -------------------
        t0 = time.time()
        test = []
        for split, label in ([] if args.probe_only else (("good", 0), ("bad", 1))):
            d = args.data_root / cat / "test" / split
            for name in list_images(d):
                rgb = cv2.cvtColor(cv2.imread(str(d / name), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                tok, mask = feats(model, rgb)
                test.append({"tok": tok, "mask": mask.ravel(), "grid": mask.shape,
                             "y": label, "name": name})
        print(f"{cat}: {len(test)} test images in {time.time() - t0:.0f}s", flush=True)
        y_test = np.array([r["y"] for r in test]) if test else None

        probe_items = []
        if args.probe_shadow:
            pd = args.probe_shadow / "1cls" / cat / "test"
            for split, lab in (("good", 0), ("bad", 1)):
                for name in list_images(pd / split):
                    rgb = cv2.cvtColor(cv2.imread(str(pd / split / name)), cv2.COLOR_BGR2RGB)
                    tok, mask = feats(model, rgb)
                    fam = "normal" if split == "good" else "_".join(name.split("_")[:2])
                    probe_items.append({"tok": tok, "mask": mask.ravel(), "grid": mask.shape,
                                        "y": lab, "fam": fam, "name": name})
            print(f"  {cat}: {len(probe_items)} probe images", flush=True)

        for shot in args.shots:
            for seed in args.seeds:
                rng = np.random.default_rng(zlib.crc32(f"{cat}|{shot}|{seed}".encode()))
                refs = ref_pool[seed * shot:(seed + 1) * shot]
                pos, neg = [], []
                others = [n for n in ref_pool if n not in refs][:3]
                pool_imgs = [cv2.imread(str(train_dir / n)) for n in others]
                for name in refs:
                    bgr = cv2.imread(str(train_dir / name), cv2.IMREAD_COLOR)
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    tok, grid_mask = feats(model, rgb)
                    fg = grid_mask.ravel()
                    neg.append(tok[fg])
                    m0 = grid_mask
                    for j in range(args.m_per_ref):
                        kind = TRAIN_FAMILIES[j % len(TRAIN_FAMILIES)]
                        rgb_v, m_v = make_variant(bgr, rng, m0, kind, pool_imgs)
                        tok_v, grid_v = feats(model, rgb_v)
                        cells = mask_to_grid(m_v, grid_v.shape)
                        if args.label_mode == "dilated":
                            cells = binary_dilation(cells, np.ones((3, 3), bool))
                        sel = cells.ravel() & grid_v.ravel()
                        if sel.sum() > 0:
                            pos.append(tok_v[sel])
                if not pos:
                    continue
                pos = np.concatenate(pos)
                neg = np.concatenate(neg)
                t_train = time.time()
                head = train_head(pos, neg, seed=seed)
                eff["train_s"].append(time.time() - t_train)
                eff["params"] = int(sum(q.numel() for q in head.parameters()))
                n_scored = 0
                t_inf = time.time()

                scores = []
                with torch.inference_mode():
                    for r in ([] if args.probe_only else test):
                        n_scored += 1
                        x = torch.from_numpy(r["tok"]).to("cuda")
                        logit = head(x).cpu().numpy()
                        m = np.full_like(logit, -np.inf)   # background = minimum, as 0 is for the official distance
                        fg = r["mask"]
                        m[fg] = logit[fg]
                        scores.append(topk_mean(m.reshape(r["grid"])))
                if n_scored:
                    eff["infer_ms"].append(1000.0 * (time.time() - t_inf) / n_scored)
                if args.dump_scores and not args.probe_only:
                    dumped[f"{cat}|{shot}|{seed}"] = {
                        "names": [r["name"] for r in test], "labels": y_test.tolist(),
                        "scores": [float(v) for v in scores]}
                from sklearn.metrics import roc_auc_score
                if not args.probe_only:
                    auc = float(roc_auc_score(y_test, scores))
                    results[f"{cat}|{shot}|{seed}"] = auc
                if probe_items:
                    from sklearn.metrics import roc_auc_score as _auc
                    ps = score_items(head, probe_items)
                    fam = np.array([r["fam"] for r in probe_items])
                    pnorm = ps[fam == "normal"]
                    pf = {}
                    for f in sorted(set(fam) - {"normal"}):
                        yy = np.concatenate([np.ones((fam == f).sum()), np.zeros(len(pnorm))])
                        ss = np.concatenate([ps[fam == f], pnorm])
                        pf[f] = float(_auc(yy, ss))
                    results[f"{cat}|{shot}|{seed}|probe"] = pf
                    if args.dump_scores:
                        dumped[f"probe|{cat}|{shot}|{seed}"] = {
                            "names": [r["name"] for r in probe_items],
                            "fam": [r["fam"] for r in probe_items],
                            "scores": [float(v) for v in ps]}
                    print("    probe: " + "  ".join(f"{k}={v:.3f}" for k, v in pf.items()))
                if not args.probe_only:
                    print(f"  {cat} shot={shot} seed={seed}: AUROC {auc:.4f} "
                          f"({len(pos)} pos, {len(neg)} neg)", flush=True)
                else:
                    print(f"  {cat} shot={shot} seed={seed}: probe only "
                          f"({len(pos)} pos, {len(neg)} neg)", flush=True)

    # ---- summary -------------------------------------------------------
    macro = {}
    for shot in args.shots:
        vals = [results[f"{c}|{shot}|{s}"] for c in cats for s in args.seeds
                if f"{c}|{shot}|{s}" in results]
        if vals:
            macro[shot] = float(np.mean(vals))
    print("\nMACRO image AUROC by shot: " +
          "  ".join(f"{k}-shot={v:.4f}" for k, v in macro.items()))
    eff["peak_gpu_mb"] = float(torch.cuda.max_memory_allocated() / 2 ** 20)
    efficiency = {"params": eff["params"],
                  "train_s_mean": float(np.mean(eff["train_s"])) if eff["train_s"] else None,
                  "infer_ms_per_image": float(np.mean(eff["infer_ms"])) if eff["infer_ms"] else None,
                  "peak_gpu_mb": eff["peak_gpu_mb"]}
    print(f"efficiency: {efficiency}")
    out = {"results": results, "macro_by_shot": macro, "m_per_ref": args.m_per_ref,
       "label_mode": args.label_mode,
           "efficiency": efficiency,
           "families": list(TRAIN_FAMILIES)}
    if args.dump_scores and dumped:
        args.dump_scores.parent.mkdir(parents=True, exist_ok=True)
        args.dump_scores.write_text(json.dumps(dumped))
        print(f"scores -> {args.dump_scores}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
