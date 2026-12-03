#!/usr/bin/env python3
"""Train the SSM conditional autoencoder (paper Sec. III-A / III-C).

Each epoch, every image gets a *fresh* random grid mask at a random scale
k ∈ {4, 8, 16, 32}; the network only has to inpaint the masked cells, while the
visible cells are copied from the input (Eq. 3).

    python -m src.ssm.train --categories candle cashew --epochs 100
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.ssm.model import CondAE, ssm_loss  # noqa: E402
from src.ssm.ops import random_multiscale_mask  # noqa: E402

HOME = Path.home() / "aiaa3201"
DEFAULT_DATA = HOME / "data" / "VisA_pytorch" / "1cls"
DEFAULT_SPLITS = HOME / "p2repo" / "splits"
DEFAULT_OUT = HOME / "weights" / "ssm"
RES = 256


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--categories", nargs="+", default=["candle", "cashew"])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-5)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--p-mask", type=float, default=0.5, help="TODO-S1: masking probability")
    ap.add_argument("--mam", action="store_true", help="use the Mask Attention Module (paper Eq. 2)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args()


def load_images(paths: list[Path]) -> np.ndarray:
    from src.baseline_ae.run import load_resized

    return load_resized(paths, RES)          # (N, 256, 256, 3) uint8


def to_tensor(batch_u8: np.ndarray, device: str) -> torch.Tensor:
    x = torch.from_numpy(batch_u8.astype(np.float32) / 255.0)
    return x.permute(0, 3, 1, 2).contiguous().to(device)


def train_one(cat: str, args) -> dict:
    from src.baseline_ae.run import train_paths

    calib = json.loads((args.splits / "calib_indices.json").read_text())[cat]
    paths = train_paths(cat, args.data_root, calib)
    imgs = load_images(paths)                       # uint8, 校准集已排除
    n = len(imgs)
    print(f"  [{cat}] {n} training images (calibration excluded)", flush=True)

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = CondAE(width=args.width, use_mam=args.mam).to(args.device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr,
                           weight_decay=args.weight_decay)

    t0 = time.time()
    hist = []
    for epoch in range(1, args.epochs + 1):
        # 论文：每 50 epoch 学习率减半
        for g in opt.param_groups:
            g["lr"] = args.lr * (0.5 ** (epoch // 50))

        model.train()
        perm = rng.permutation(n)
        sums = {"total": 0.0, "mse": 0.0, "gms": 0.0, "ssim": 0.0}
        nb = 0

        for start in range(0, n, args.batch):
            idx = perm[start:start + args.batch]
            batch = imgs[idx]
            if len(idx) < 2:            # BatchNorm 需要多于一个样本
                continue

            # 每张图独立抽一个尺度 + 随机网格掩码
            masks = np.stack([random_multiscale_mask((RES, RES), rng,
                                                     p_mask=args.p_mask)[0] for _ in idx])

            img_t = to_tensor(batch, args.device)
            # 注意：掩码是 0/1，不能走 to_tensor（那个会把 uint8 除以 255）
            mask_t = torch.from_numpy(masks[:, None].astype(np.float32)).to(args.device)
            visible = img_t * (1.0 - mask_t)

            if epoch == 1 and start == 0:       # 一次性自检：确认真的遮住了
                inside = float(visible[(mask_t > 0.5).expand_as(visible)].abs().mean())
                print(f"  [{cat}] sanity: mask mean={float(mask_t.mean()):.3f} "
                      f"(expect ~0.5), |visible| inside mask={inside:.4f} (expect 0)", flush=True)

            pred = model(visible, mask_t)
            # Eq. 3：可见区复制原图，遮蔽区用预测
            comp = img_t * (1.0 - mask_t) + pred["image"] * mask_t
            pred_loss = {"image": comp}
            if "mask" in pred:
                pred_loss["mask"] = pred["mask"]

            losses = ssm_loss(pred_loss, img_t, mask_t)
            opt.zero_grad(set_to_none=True)
            losses["total"].backward()
            opt.step()

            for k in sums:
                sums[k] += float(losses[k])
            nb += 1

        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(f"  [{cat}] epoch {epoch:>3}/{args.epochs}  "
                  f"total={sums['total'] / max(nb, 1):.4f}  "
                  f"mse={sums['mse'] / max(nb, 1):.5f}  "
                  f"({time.time() - t0:.0f}s)", flush=True)
            hist.append({"epoch": epoch, "total": sums["total"] / max(nb, 1)})

    args.out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.out / f"{cat}.pth")
    return {"category": cat, "train_images": n, "epochs": args.epochs,
            "width": args.width, "p_mask": args.p_mask,
            "seconds": round(time.time() - t0, 1), "history": hist}


def main() -> None:
    args = parse_args()
    print(f"device={args.device}  epochs={args.epochs}  width={args.width}  "
          f"p_mask={args.p_mask}  mam={args.mam}", flush=True)

    info = [train_one(cat, args) for cat in args.categories]

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "train_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps([{k: v for k, v in r.items() if k != "history"} for r in info], indent=2))


if __name__ == "__main__":
    main()
