"""A compact convolutional autoencoder for the optional Part 1 extension."""

from __future__ import annotations

import torch.nn as nn


class ConvAE(nn.Module):
    """4x down / 4x up convolutional autoencoder (256x256x3 in, 256x256x3 out)."""

    def __init__(self, width: int = 32) -> None:
        super().__init__()
        w = width

        def down(cin: int, cout: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(cin, cout, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(cout),
                nn.LeakyReLU(0.2, inplace=True),
            )

        def up(cin: int, cout: int) -> nn.Sequential:
            return nn.Sequential(
                nn.ConvTranspose2d(cin, cout, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
            )

        self.encoder = nn.Sequential(down(3, w), down(w, w * 2), down(w * 2, w * 4),
                                     down(w * 4, w * 8))
        self.decoder = nn.Sequential(up(w * 8, w * 4), up(w * 4, w * 2), up(w * 2, w),
                                     nn.ConvTranspose2d(w, 3, kernel_size=4, stride=2, padding=1),
                                     nn.Sigmoid())

    def forward(self, x):  # noqa: D102
        return self.decoder(self.encoder(x))
