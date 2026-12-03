"""Conditional autoencoder for Self-Supervised Masking (SSM).

Reference: Huang et al., "Self-Supervised Masking for Unsupervised Anomaly
Detection and Localization", arXiv:2205.06568, Sec. III-B / III-C.

Differences from the paper (v1, deliberately simplified):
  * Mask Attention Module (MAM) is optional via `use_mam=True` (paper Eq. 2)
  * the mask is fed as an extra input channel instead of via MAM
  * skip connections are kept (the paper says they matter a lot)

Convention used everywhere in this package:
    M = 1  ->  MASKED pixel   (to be inpainted, and later *scored*)
    M = 0  ->  visible pixel  (copied from the input, never predicted)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# blocks
# ---------------------------------------------------------------------------
class ConvBlock(nn.Module):
    """(Conv-BN-ReLU) x2, optionally stride-2 for downsampling."""

    def __init__(self, cin: int, cout: int, stride: int = 1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, stride, 1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, 1, 1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):  # noqa: D102
        return self.net(x)


class UpBlock(nn.Module):
    """Transposed conv + concat(skip) + ConvBlock."""

    def __init__(self, cin: int, cskip: int, cout: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(cin, cout, 2, 2)
        self.conv = ConvBlock(cout + cskip, cout)

    def forward(self, x, skip):  # noqa: D102
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="nearest")
        return self.conv(torch.cat([x, skip], dim=1))


class MaskAttention(nn.Module):
    """Mask Attention Module (paper Eq. 2).

        f_i = f_{i-1} + Conv([f_{i-1}, M_i]) * M_i

    M_i is the input mask nearest-neighbour downsampled to the feature scale, so
    the network is told *where* the holes are at every decoder level.
    """

    def __init__(self, ch: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(ch + 1, ch, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch, ch, 3, 1, 1),
        )

    def forward(self, f, mask):  # noqa: D102
        m = F.interpolate(mask, size=f.shape[-2:], mode="nearest")
        return f + self.conv(torch.cat([f, m], dim=1)) * m


# ---------------------------------------------------------------------------
# the conditional autoencoder
# ---------------------------------------------------------------------------
class CondAE(nn.Module):
    """4-level U-Net. Input: [masked image (3ch), mask (1ch)] = 4 channels.

    Outputs a dict with:
        image : (B, 3, H, W) in [0, 1]   reconstructed *image* (whole frame)
        mask  : (B, 1, H, W) in [0, 1]   reconstructed *mask* (auxiliary branch)
    """

    def __init__(self, width: int = 32, predict_mask: bool = True,
                 use_mam: bool = False) -> None:
        super().__init__()
        w = width
        self.predict_mask = predict_mask
        self.use_mam = use_mam

        self.enc1 = ConvBlock(4, w)                   # H
        self.enc2 = ConvBlock(w, w * 2, stride=2)     # H/2
        self.enc3 = ConvBlock(w * 2, w * 4, stride=2)  # H/4
        self.enc4 = ConvBlock(w * 4, w * 8, stride=2)  # H/8
        self.bott = ConvBlock(w * 8, w * 8, stride=2)  # H/16

        self.dec4 = UpBlock(w * 8, w * 8, w * 8)
        self.dec3 = UpBlock(w * 8, w * 4, w * 4)
        self.dec2 = UpBlock(w * 4, w * 2, w * 2)
        self.dec1 = UpBlock(w * 2, w, w)

        self.out_img = nn.Conv2d(w, 3, 1)
        self.out_mask = nn.Conv2d(w, 1, 1)

        if use_mam:                       # 论文 Eq.2：解码器每层前插一个 MAM
            self.mam_b = MaskAttention(w * 8)
            self.mam4 = MaskAttention(w * 8)
            self.mam3 = MaskAttention(w * 4)
            self.mam2 = MaskAttention(w * 2)

    def forward(self, img, mask):  # noqa: D102
        x = torch.cat([img, mask], dim=1)

        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        b = self.bott(e4)

        if self.use_mam:
            b = self.mam_b(b, mask)

        d4 = self.dec4(b, e4)
        if self.use_mam:
            d4 = self.mam4(d4, mask)
        d3 = self.dec3(d4, e3)
        if self.use_mam:
            d3 = self.mam3(d3, mask)
        d2 = self.dec2(d3, e2)
        if self.use_mam:
            d2 = self.mam2(d2, mask)
        d1 = self.dec1(d2, e1)

        out = {"image": torch.sigmoid(self.out_img(d1))}
        if self.predict_mask:
            out["mask"] = torch.sigmoid(self.out_mask(d1))
        return out


# ---------------------------------------------------------------------------
# losses (Eq. 4-11 of the paper)
# ---------------------------------------------------------------------------
_PREWITT_X = torch.tensor([[-1.0, 0, 1], [-1.0, 0, 1], [-1.0, 0, 1]]).view(1, 1, 3, 3)
_PREWITT_Y = _PREWITT_X.transpose(2, 3)


def _grad_mag(x: torch.Tensor) -> torch.Tensor:
    """Prewitt gradient magnitude per channel (Eq. 8)."""
    b, c, h, w = x.shape
    kx = _PREWITT_X.to(x.device, x.dtype).repeat(c, 1, 1, 1)
    ky = _PREWITT_Y.to(x.device, x.dtype).repeat(c, 1, 1, 1)
    gx = F.conv2d(x, kx, padding=1, groups=c)
    gy = F.conv2d(x, ky, padding=1, groups=c)
    return torch.sqrt(gx * gx + gy * gy + 1e-8)


def gms_map(a: torch.Tensor, b: torch.Tensor, c1: float = 0.0026,
            c2: float = 0.0026) -> torch.Tensor:
    """Gradient-magnitude similarity map in [0, 1] (Eq. 7), averaged over channels."""
    ga, gb = _grad_mag(a), _grad_mag(b)
    sim = (2 * ga * gb + c1) / (ga ** 2 + gb ** 2 + c2)
    return sim.mean(dim=1, keepdim=True)


def _gaussian_window(size: int = 11, sigma: float = 1.5, device=None, dtype=None):
    coords = torch.arange(size, device=device, dtype=dtype) - size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return g.view(1, 1, size, 1) * g.view(1, 1, 1, size)


def ssim_map(a: torch.Tensor, b: torch.Tensor, size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    """Structural similarity map in [0, 1] (Eq. 9), averaged over channels."""
    c = a.shape[1]
    win = _gaussian_window(size, sigma, a.device, a.dtype).repeat(c, 1, 1, 1)
    pad = size // 2

    mu_a = F.conv2d(a, win, padding=pad, groups=c)
    mu_b = F.conv2d(b, win, padding=pad, groups=c)
    mu_a2, mu_b2, mu_ab = mu_a ** 2, mu_b ** 2, mu_a * mu_b

    sa = F.conv2d(a * a, win, padding=pad, groups=c) - mu_a2
    sb = F.conv2d(b * b, win, padding=pad, groups=c) - mu_b2
    sab = F.conv2d(a * b, win, padding=pad, groups=c) - mu_ab

    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim = ((2 * mu_ab + c1) * (2 * sab + c2)) / ((mu_a2 + mu_b2 + c1) * (sa + sb + c2))
    return ssim.mean(dim=1, keepdim=True).clamp(-1, 1) * 0.5 + 0.5   # -> [0,1]


def ssm_loss(pred: dict, target: torch.Tensor, mask: torch.Tensor,
             w_mask: float = 1.0) -> dict:
    """Total loss of Eq. 11: L2 + GMS + SSIM (+ optional mask L2).

    All four terms are averaged over the *whole* frame, exactly like the paper:
    outside the mask the composite equals the input, so those pixels contribute 0.
    """
    recon = pred["image"]
    l_mse = F.mse_loss(recon, target)
    l_gms = (1.0 - gms_map(recon, target)).mean()
    l_ssim = (1.0 - ssim_map(recon, target)).mean()

    total = l_mse + l_gms + l_ssim
    out = {"mse": l_mse.detach(), "gms": l_gms.detach(), "ssim": l_ssim.detach()}
    if "mask" in pred:
        l_mask = F.mse_loss(pred["mask"], mask)
        total = total + w_mask * l_mask
        out["mask"] = l_mask.detach()
    out["total"] = total
    return out


# ---------------------------------------------------------------------------
# 与论文的差异，留给你决定要不要补齐
# ---------------------------------------------------------------------------
# TODO-M1  掩码重建分支现在只是辅助监督（loss 里加权 1）。
#          论文里 M̂ 还参与推理吗？回去看 Algorithm 1 —— 它没用 M̂，
#          所以这一支纯粹是训练时的正则项。你可以试试：
#            a) 去掉它（predict_mask=False），看是否掉点
#            b) 把它当成额外的一致性损失（M̂ 与 M 越一致越好）
#
# TODO-M2  Mask Attention Module (论文 Fig.4, 式 2) 没实现。
#          要做的话，在 dec4/dec3/dec2 之前各插一个：
#            f_i = f_{i-1} + Conv(concat(f_{i-1}, M_i_down)) * M_i_down
#          M_i_down 是把输入掩码最近邻下采样到该层分辨率。
#          预期收益：重建质量提升，主要在边界处。
#
# TODO-M3  width=32 是沿用我们原来的 ConvAE。论文没给具体通道数，
#          加大到 64 可能明显提升重建质量，代价是训练时间 ×4。
