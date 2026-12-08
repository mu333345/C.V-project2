#!/usr/bin/env python3
"""Pixel AUROC of the discriminator at 1, 2 and 4 shots (8-shot already stored).

The report reported pixel AUROC at 8-shot only; section 6.2 asks for the same
breakdown per shot as the image-level metric gets. The maps are rebuilt per shot
because the head is trained per (category, shot, seed), so nothing is reused.

    python scripts/head_pixel_shots.py
"""
from __future__ import annotations

import os
from pathlib import Path

import head_maps

head_maps.DATA = Path(os.path.expanduser("~/aiaa3201/data/VisA_pytorch/1cls"))

for shot in (1, 2, 4):
    head_maps.SHOT = shot
    head_maps.OUT = Path(f"results_VisA/head_maps_shot{shot}")
    print(f"########## shot {shot}: building maps ##########", flush=True)
    head_maps.build_and_save(head_maps.CATS)
    print(f"########## shot {shot}: pixel AUROC ##########", flush=True)
    head_maps.pixel_auroc(head_maps.CATS)
print("ALL_SHOTS_DONE", flush=True)
