#!/usr/bin/env python3
"""Self-test for the guided AE.  Run this after every edit.

    python -m src.guided_ae.selftest --numpy-only    # works anywhere (numpy+scipy)
    python -m src.guided_ae.selftest                 # needs torch (+cv2); run on GPU box

It prints the TODO checklist at the end, so you can see which design decisions
have been filled in and which ones are still at their default.
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.guided_ae import pipeline  # noqa: E402
from src.guided_ae.config import TODO_CHECKLIST, GuidedConfig  # noqa: E402


def _check(name: str, cond: bool, detail: str = "") -> bool:
    print(f"  [{'ok ' if cond else 'FAIL'}] {name}" + (f"  — {detail}" if detail else ""))
    return cond


# ---------------------------------------------------------------------------
# tests that need only numpy / scipy
# ---------------------------------------------------------------------------
def test_config() -> bool:
    print("config")
    ok = True
    cfg = GuidedConfig()
    ok &= _check("default config validates", bool(cfg.validate()))
    try:
        GuidedConfig(feature_level=9).validate()
        ok &= _check("invalid feature_level must raise", False)
    except ValueError:
        ok &= _check("invalid feature_level raises", True)
    try:
        GuidedConfig(bank_norm="l2", similarity="l2").validate()
        ok &= _check("mismatched norm/metric must raise", False)
    except ValueError:
        ok &= _check("mismatched norm/metric raises", True)
    return ok


def test_candidates() -> bool:
    print("stage-1 candidate selection")
    # Background stays low, one 4x4 block is clearly higher: with pct=1 only the
    # block should be selected, and it should merge into a single box.
    rng = np.random.default_rng(0)
    score = (rng.random((32, 32)) * 0.01).astype(np.float32)
    score[10:14, 10:14] += 1.0

    # -- threshold mode: only the 16 hot patches are above 0.5 ----------------
    cfg_thr = GuidedConfig(candidate_mode="threshold", candidate_threshold=0.5)
    mask, boxes, thr = pipeline.select_candidates(score, cfg_thr)
    ok = True
    ok &= _check("threshold mode finds exactly the hot block",
                 int(mask.sum()) == 16, f"{int(mask.sum())} patches, thr={thr:.2f}")
    ok &= _check("hot block fully covered", bool(mask[10:14, 10:14].all()))
    ok &= _check("merged into one box", len(boxes) == 1, f"{len(boxes)} boxes: {boxes[:3]}")
    if boxes:
        y0, x0, y1, x1 = boxes[0]
        ok &= _check("box contains the hot block",
                     y0 <= 10 and x0 <= 10 and y1 >= 14 and x1 >= 14, f"box={boxes[0]}")

    # -- percentile mode: keeps roughly p% of the patches ---------------------
    cfg_pct = GuidedConfig(candidate_mode="pct", candidate_pct=5.0)
    mask_pct, _, _ = pipeline.select_candidates(score, cfg_pct)
    frac = 100.0 * mask_pct.mean()
    ok &= _check("pct mode keeps about p% of patches", abs(frac - 5.0) < 0.5,
                 f"{frac:.2f}% kept")

    # -- scattered noise must not collapse into a single box ------------------
    _, noisy_boxes, _ = pipeline.select_candidates(
        rng.random((32, 32)).astype(np.float32), GuidedConfig(candidate_pct=10.0))
    ok &= _check("scattered noise -> several boxes", len(noisy_boxes) > 1,
                 f"{len(noisy_boxes)} boxes")
    return ok


def test_windows() -> bool:
    print("stage-1b context windows")
    cfg = GuidedConfig(window_margin=1.0, min_window=64, res=256)
    boxes_px = pipeline.boxes_to_pixels([(10, 10, 12, 12)], grid_h=32, cfg=cfg)
    ok = True
    ok &= _check("one window produced", len(boxes_px) == 1, str(boxes_px))
    if boxes_px:
        y0, x0, y1, x1 = boxes_px[0]
        side = y1 - y0
        ok &= _check("window >= min_window", side >= cfg.min_window - 2, f"side={side}")
        ok &= _check("window inside the image", 0 <= y0 < y1 <= cfg.res and 0 <= x0 < x1 <= cfg.res)
        ok &= _check("window larger than the candidate (context added)", side > 2 * (cfg.res / 32),
                     "16px 的 patch 被放大了")
    # 贴边的候选不应越界
    edge = pipeline.boxes_to_pixels([(0, 0, 2, 2)], grid_h=32, cfg=cfg)
    ok &= _check("edge candidate does not overflow", all(0 <= v <= cfg.res for b in edge for v in b), str(edge))
    return ok


def test_residual_and_merge() -> bool:
    print("stage-2 residual + window merge")
    rng = np.random.default_rng(0)
    target = rng.integers(0, 255, (32, 32, 3), dtype=np.uint8)
    recon = target.copy()
    recon[8:12, 8:12] = 255 - recon[8:12, 8:12]          # one clearly different block

    res = pipeline.residual_from_recon(recon, target)
    ok = True
    ok &= _check("residual shape is (H, W)", res.shape == (32, 32), str(res.shape))
    ok &= _check("residual within [0,1]", 0.0 <= res.min() and res.max() <= 1.0,
                 f"range=[{res.min():.3f}, {res.max():.3f}]")
    ok &= _check("changed block >> unchanged block",
                 res[8:12, 8:12].mean() > 5 * res[0:4, 0:4].mean() + 1e-6,
                 f"{res[8:12, 8:12].mean():.3f} vs {res[0:4, 0:4].mean():.3f}")

    canvas = np.zeros((64, 64), np.float32)
    box = (10, 10, 26, 26)
    out = pipeline.merge_windows(canvas, np.full((16, 16), 0.3, np.float32), box, mode="max")
    ok &= _check("canvas keeps its shape", out.shape == (64, 64))
    ok &= _check("window written into the canvas", abs(out[12, 12] - 0.3) < 1e-6,
                 f"{out[12, 12]:.3f}")
    out_max = pipeline.merge_windows(out, np.full((16, 16), 0.1, np.float32), box, mode="max")
    ok &= _check("max merge keeps the larger value", abs(out_max[12, 12] - 0.3) < 1e-6)
    out_ow = pipeline.merge_windows(out, np.full((16, 16), 0.1, np.float32), box,
                                    mode="overwrite")
    ok &= _check("overwrite replaces the value", abs(out_ow[12, 12] - 0.1) < 1e-6)
    return ok


def test_fusion() -> bool:
    print("fusion + scoring")
    cfg = GuidedConfig(fuse_alpha=0.5)
    s1 = np.zeros((16, 16), np.float32); s1[4:6, 4:6] = 1.0
    s2 = np.zeros((16, 16), np.float32); s2[10:12, 10:12] = 4.0     # 量纲不同
    fused = pipeline.fuse_maps(s1, s2, cfg)
    ok = True
    ok &= _check("fused map within [0,1]", 0.0 <= fused.min() and fused.max() <= 1.0,
                 f"range=[{fused.min():.2f}, {fused.max():.2f}]")
    ok &= _check("both peaks survive the fusion",
                 fused[4:6, 4:6].max() > 0.4 and fused[10:12, 10:12].max() > 0.4)
    a1 = pipeline.fuse_maps(s1, s2, GuidedConfig(fuse_alpha=1.0))
    ok &= _check("alpha=1 degenerates to stage 1 only (ablation)", np.allclose(a1, pipeline.normalize_map(s1, cfg)))

    cfg2 = GuidedConfig(image_score="max")
    ok &= _check("max score equals the map maximum", abs(pipeline.image_score_from_map(fused, cfg2) - fused.max()) < 1e-6)
    return ok


# ---------------------------------------------------------------------------
# tests that need torch (+cv2)
# ---------------------------------------------------------------------------
def test_full_pipeline() -> bool:
    print("full pipeline (random weights, synthetic image)")
    import torch
    from src.baseline_ae.model import ConvAE

    cfg = GuidedConfig(device="cuda" if torch.cuda.is_available() else "cpu",
                       feature_level=2, bank_ratio=0.2, candidate_pct=2.0, res=256)
    model = ConvAE().to(cfg.device).eval()

    rng = np.random.default_rng(0)
    bank_imgs = [rng.integers(0, 255, (256, 256, 3), dtype=np.uint8) for _ in range(3)]

    x = pipeline._to_tensor(np.stack(bank_imgs), cfg.device)
    with torch.inference_mode():
        f = pipeline.features_at(model, x, cfg.feature_level)
    ok = _check("feature map shape as expected", tuple(f.shape[1:]) == (128, 32, 32),
                str(tuple(f.shape)))

    # 直接用内存里的特征构造记忆库（避免依赖真实数据集）
    flat = f.permute(0, 2, 3, 1).reshape(-1, f.shape[1]).cpu().numpy()
    flat = flat / np.linalg.norm(flat, axis=1, keepdims=True).clip(1e-8)
    bank = flat[:2000]

    img = rng.integers(0, 255, (256, 256, 3), dtype=np.uint8)
    out = pipeline.predict_one(model, img, bank, cfg)
    ok &= _check("output has map/score/s1/s2",
                 all(k in out for k in ("map", "score", "s1", "s2")))
    ok &= _check("map shape is (256, 256)", out["map"].shape == (256, 256), str(out["map"].shape))
    ok &= _check("map within [0,1]", 0.0 <= out["map"].min() and out["map"].max() <= 1.0)
    ok &= _check("candidate ratio is sane", 0.0 <= out["candidate_ratio"] <= 1.0,
                 f"{out['candidate_ratio'] * 100:.2f}%")
    return ok


def print_todo_checklist() -> None:
    cfg = GuidedConfig()
    current = {
        "TODO(1)": f"feature_level = {cfg.feature_level}",
        "TODO(2)": f"bank_norm = {cfg.bank_norm}",
        "TODO(3)": f"similarity = {cfg.similarity}",
        "TODO(4)": f"bank_ratio = {cfg.bank_ratio}",
        "TODO(5)": f"candidate_mode = {cfg.candidate_mode}, pct = {cfg.candidate_pct}",
        "TODO(6)": f"window_margin = {cfg.window_margin}, min_window = {cfg.min_window}",
        "TODO(7)": f"mask_outside_candidate = {cfg.mask_outside_candidate}",
        "TODO(8)": f"fuse_alpha = {cfg.fuse_alpha}, fuse_norm = {cfg.fuse_norm}",
        "TODO(9)": f"image_score = {cfg.image_score}, topk_pct = {cfg.image_topk_pct}",
        "TODO(10)": f"use_crop_ae = {cfg.use_crop_ae}",
    }
    print("\nTODO checklist (current values)")
    for line in TODO_CHECKLIST:
        key = line.split()[0]
        print(f"  {line:<58} -> {current.get(key, '?')}")

    print("\nCODE TODO checklist (edit these functions in pipeline.py)")
    for line in pipeline.CODE_TODO_CHECKLIST:
        print("  " + line)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--numpy-only", action="store_true",
                    help="skip the torch/cv2 test (works without a GPU)")
    args = ap.parse_args()

    results = []
    for fn in (test_config, test_candidates, test_windows, test_residual_and_merge,
               test_fusion):
        try:
            results.append(fn())
        except Exception:                                   # noqa: BLE001
            traceback.print_exc()
            results.append(False)

    if not args.numpy_only:
        try:
            results.append(test_full_pipeline())
        except Exception:                                   # noqa: BLE001
            traceback.print_exc()
            results.append(False)
    else:
        print("\n(skipped: full pipeline test needs torch + cv2)")

    print_todo_checklist()
    print("\n" + ("ALL CHECKS PASSED" if all(results) else "SOME CHECKS FAILED"))
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
