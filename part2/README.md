# Part 2 — AnomalyDINO reproduction (VisA, six categories)

Reproduction of **AnomalyDINO** (Damm et al., WACV 2025) under the protocol required by the
AIAA 3201 term project: six VisA categories, 1/2/4/8 normal references, seeds 0/1/2,
`dinov2_vits14` at 448 px, agnostic preprocessing, image- and pixel-level AUROC.

## What is here

```
third_party/AnomalyDINO/   official code (dammsi/AnomalyDINO, main@2026-12-02) + 3 minimal patches
patches/MODIFICATIONS.md   exact description of the patches (diff-able, .orig files kept)
data/                      VisA images (downloaded, not committed)
scripts/                   data acquisition / conversion / evaluation helpers
part2/launch.py            process launcher (peak-memory hook + env wiring)
results_VisA/              metrics_seed=*.json, measurements, anomaly maps (generated)
results/part2_summary/     aggregated tables (generated)
```

## Why three patches were needed

The official repository is used unchanged except for three points that the assignment and this
machine force (see `patches/MODIFICATIONS.md` for the diff):

1. **Six categories only** — `VISAVIEW_OBJECTS` env var filters the VisA object list.
2. **Calibration reserve** — the first 20 sorted training images of each category are held out
   from reference selection (`PART2_N_CALIB=20`), and the selected files are logged to
   `references.jsonl` so every method can reuse exactly the same references.
3. **Local DINOv2 hub** — `git clone` fails through this machine's TLS stack, so the backbone is
   loaded from a local checkout (`PART2_DINOV2_HUB`), with weights still fetched from the
   official `dl.fbaipublicfiles.com` URL.

## Setup

```bash
# 1. python env (torch cu128 + deps). pip is unreliable here, hence the wheel helper:
python scripts/install_wheels.py numpy pillow tqdm pandas scikit-learn opencv-python-headless \
    faiss-cpu scikit-image matplotlib pyyaml threadpoolctl tifffile imageio pytest

# 2. data: official S3 throttles single connections to ~0.15 MB/s, so the HF parquet mirror is used
python -u scripts/fetch_visa_hf.py --out data/visa_parquet          # 676 MB, resumable
python -u scripts/convert_visa_parquet.py --src data/visa_parquet --out data/VisA_pytorch

# 3. backbone: DINOv2 source checkout (weights download lazily)
python -c "import urllib.request,zipfile,io; zipfile.ZipFile(io.BytesIO(urllib.request.urlopen('https://github.com/facebookresearch/dinov2/archive/refs/heads/main.zip').read())).extractall('vendor')"
```

## Reproduce

```bash
# full protocol: 6 categories x {1,2,4,8} shots x {0,1,2} seeds, image + pixel metrics
python -u scripts/run_part2.py --shots 1 2 4 8 --seeds 0 1 2

# one configuration, to check the pipeline
python -u scripts/run_part2.py --shots 1 --seeds 0
```

Each (shot, seed) runs in its own process; finished configurations are skipped on restart.

## Results

Full write-up with tables, efficiency numbers, analysis and failure cases:
[`PART2_RESULTS.md`](PART2_RESULTS.md).

Headline numbers (six VisA categories, mean ± std over seeds 0/1/2):

| shots | image AUROC (%) | pixel AUROC (%) | inference (s/img) |
|---|---|---|---|
| 1 | 94.6 ± 0.8 | 97.8 ± 0.1 | 0.098 |
| 2 | 95.3 ± 0.5 | 97.9 ± 0.1 | 0.160 |
| 4 | 96.1 ± 0.4 | 98.1 ± 0.0 | 0.212 |
| 8 | 96.6 ± 0.6 | 98.2 ± 0.0 | 0.333 |

The ± here is the population std (ddof = 0) over the three seeds; the root README and the CVPR
paper use the sample std (ddof = 1), which is √(3/2) larger (8-shot: ±0.0069 vs ±0.0056). The
means are the same.

`python scripts/aggregate_part2.py` rebuilds `results/part2_summary/tables.md`,
`summary.json` and `efficiency.json` (mean inference time per image, peak GPU memory).
`python scripts/verify_part2.py` audits the whole deliverable against the assignment checklist
(references, 12 configurations, metrics, tables, efficiency, figures) — 25/25 checks pass.

![AUROC vs shots](results/part2_summary/fig_auroc_vs_shots.png)

![Qualitative](results/part2_summary/fig_qualitative.png)
