#!/usr/bin/env python3
"""Self-test for the SSM package.

    python -m src.ssm.selftest --numpy-only    # 任意机器（只要 numpy）
    python -m src.ssm.selftest                 # 需要 torch，在 GPU 机器上跑

先跑这个，再跑训练/推理。
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.ssm import ops  # noqa: E402


def _check(name: str, cond: bool, detail: str = "") -> bool:
    print(f"  [{'ok ' if cond else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))
    return cond


# ---------------------------------------------------------------------------
# numpy-only
# ---------------------------------------------------------------------------
def test_grid_mask() -> bool:
    print("training masks")
    rng = np.random.default_rng(0)
    ok = True

    m = ops.grid_mask((256, 256), 16, rng, p_mask=0.5)
    ok &= _check("shape", m.shape == (256, 256), str(m.shape))
    ok &= _check("binary", set(np.unique(m)) <= {0, 1}, str(np.unique(m)))
    ratio = m.mean()
    ok &= _check("masked ratio ~ p", abs(ratio - 0.5) < 0.06, f"{ratio:.3f}")

    m4 = ops.grid_mask((256, 256), 4, rng, p_mask=0.5)
    ok &= _check("k=4 gives finer cells", m4.mean() > 0.3 and m4.mean() < 0.7,
                 f"{m4.mean():.3f}")

    try:
        ops.grid_mask((250, 256), 16, rng)
        ok &= _check("non-divisible shape must raise", False)
    except ValueError:
        ok &= _check("non-divisible shape raises", True)

    sizes = set()
    for _ in range(30):
        _, k = ops.random_multiscale_mask((256, 256), rng)
        sizes.add(k)
    ok &= _check("multi-scale sampling covers K", sizes <= set(ops.GRID_SIZES) and len(sizes) > 1,
                 str(sorted(sizes)))
    return ok


def test_checkerboard() -> bool:
    print("inference init masks")
    ok = True
    a, b = ops.checkerboard_pair((256, 256), 16)
    ok &= _check("complementary (a + b == 1 everywhere)", bool(np.all(a + b == 1)))
    ok &= _check("both binary", set(np.unique(a)) <= {0, 1} and set(np.unique(b)) <= {0, 1})
    ok &= _check("each covers about half", abs(a.mean() - 0.5) < 1e-6, f"{a.mean():.3f}")

    masks = ops.init_masks((256, 256))
    ok &= _check("8 initial masks (4 scales x 2)", len(masks) == 8, str(len(masks)))
    ok &= _check("every pixel is covered by every complementary pair",
                 all(np.all(m1 + m2 == 1) for (m1, _), (m2, _) in
                     [(masks[i], masks[i + 1]) for i in range(0, 8, 2)]))
    return ok


def test_refinement() -> bool:
    print("progressive mask refinement")
    ok = True
    k = 8
    score = np.zeros((64, 64), np.float32)
    score[8:16, 24:32] = 0.9          # one hot patch at grid cell (1,3)
    score[40:48, 48:56] = 0.6         # another at (5,6)

    pe = ops.patch_errors(score, k)
    ok &= _check("patch_errors shape", pe.shape == (8, 8), str(pe.shape))
    ok &= _check("hot patch detected", pe[1, 3] > 0.8, f"{pe[1, 3]:.2f}")

    mask = ops.refine_mask(score, k, theta=0.5)
    ok &= _check("mask keeps only patches above theta",
                 int(mask.sum()) == 2 * k * k, f"{int(mask.sum())} px")
    ok &= _check("mask is block-constant", bool(np.all(mask[8:16, 24:32] == 1)))

    # 迭代只会让掩码变小
    m1 = np.ones((64, 64), np.uint8)
    m2 = ops.refine_mask(score, k, theta=0.5)
    ok &= _check("refinement only shrinks the mask", m2.sum() < m1.sum())

    # 用越来越高的 theta，掩码应越来越小
    sizes = [int(ops.refine_mask(score, k, t).sum()) for t in (0.1, 0.5, 0.8)]
    ok &= _check("higher theta -> smaller mask", sizes[0] >= sizes[1] >= sizes[2], str(sizes))

    ok &= _check("convergence check works", ops.has_converged(m2, m2.copy()))
    ok &= _check("non-changed detection", not ops.has_converged(m1, m2))
    return ok


def test_composite_and_score() -> bool:
    print("composite + scoring")
    rng = np.random.default_rng(0)
    img = rng.random((8, 8, 3)).astype(np.float32)
    rec = rng.random((8, 8, 3)).astype(np.float32)
    mask = np.zeros((8, 8), np.uint8)
    mask[2:5, 2:5] = 1

    out = ops.composite(img, rec, mask)
    ok = _check("visible pixels copied from the input", np.allclose(out[0, 0], img[0, 0]))
    ok &= _check("masked pixels taken from the reconstruction", np.allclose(out[3, 3], rec[3, 3]))

    score = np.zeros((8, 8), np.float32)
    score[2:5, 2:5] = 2.0
    score[0, 0] = 9.0
    ok &= _check("score averages over masked pixels only",
                 abs(ops.score_masked(score, mask) - 2.0) < 1e-6,
                 f"{ops.score_masked(score, mask):.3f}")
    ok &= _check("empty mask falls back to max",
                 abs(ops.score_masked(score, np.zeros_like(mask)) - 9.0) < 1e-6)
    return ok


# ---------------------------------------------------------------------------
# torch
# ---------------------------------------------------------------------------
def test_model_and_error_map() -> bool:
    print("conditional AE + error map (torch)")
    import torch

    from src.ssm.model import CondAE, ssm_loss

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CondAE(width=16).to(device).eval()

    img = torch.rand(2, 3, 64, 64, device=device)
    mask = (torch.rand(2, 1, 64, 64, device=device) > 0.5).float()

    with torch.inference_mode():
        pred = model(img * (1 - mask), mask)

    ok = _check("image head shape", pred["image"].shape == (2, 3, 64, 64), str(pred["image"].shape))
    ok &= _check("mask head shape", pred["mask"].shape == (2, 1, 64, 64))
    ok &= _check("outputs in [0,1]", bool(pred["image"].min() >= 0) and bool(pred["image"].max() <= 1))

    losses = ssm_loss(pred, img, mask)
    ok &= _check("losses finite", all(bool(torch.isfinite(v)) for k, v in losses.items()
                                      if k != "total"))
    ok &= _check("total = mse + gms + ssim + mask",
                 abs(float(losses["total"]) - float(losses["mse"] + losses["gms"]
                                                    + losses["ssim"] + losses["mask"])) < 1e-5)

    # ---- MAM ----
    mam = CondAE(width=16, use_mam=True).to(device).eval()
    with torch.inference_mode():
        pred_m = mam(img * (1 - mask), mask)
    ok &= _check("MAM model image head shape", pred_m["image"].shape == (2, 3, 64, 64))
    ok &= _check("MAM outputs in [0,1]",
                 bool(pred_m["image"].min() >= 0) and bool(pred_m["image"].max() <= 1))
    with torch.inference_mode():                      # mask=0 -> attention adds nothing
        f = torch.rand(1, 32, 16, 16, device=device)
        a = mam.mam2(f, torch.zeros(1, 1, 64, 64, device=device))
    ok &= _check("MAM is identity when the mask is empty", torch.allclose(a, f))

    e = ops.error_map(img[0].cpu(), pred["image"][0].cpu())
    ok &= _check("error map shape", e.shape == (64, 64), str(e.shape))
    ok &= _check("error map finite & non-negative", bool(np.isfinite(e).all()) and e.min() >= 0,
                 f"[{e.min():.3f}, {e.max():.3f}]")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--numpy-only", action="store_true")
    args = ap.parse_args()

    results = []
    for fn in (test_grid_mask, test_checkerboard, test_refinement, test_composite_and_score):
        try:
            results.append(fn())
        except Exception:                                   # noqa: BLE001
            traceback.print_exc()
            results.append(False)

    if not args.numpy_only:
        try:
            results.append(test_model_and_error_map())
        except Exception:                                   # noqa: BLE001
            traceback.print_exc()
            results.append(False)
    else:
        print("\n(skipped: the torch tests need torch)")

    print("\n" + ("ALL CHECKS PASSED" if all(results) else "SOME CHECKS FAILED"))
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
