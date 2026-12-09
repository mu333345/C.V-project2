# Interactive demo

One product image in; image-level score, OK/NG decision and a pixel-level heatmap out.

```bash
python demo.py --image /path/to/094.JPG --category candle
python demo.py --image ... --category candle --gt .../000.png --out outputs/
```

```
category    : candle
image score : 0.2351
threshold   : 0.1514   (95th pct of 20 calibration images)
decision    : NG
heatmap     : outputs/candle_094_NG.png
```

`--category` is required: the memory bank is built per category from the frozen
8-shot/seed-0 references in `splits/refs_shot8_seed0.json`.

## Where the threshold comes from

`calib_scores.py` scores the 20 images listed in `splits/calib_indices.json` — the
first 20 sorted normal training images of each category, which are excluded from
every reference selection — and takes the 95th percentile. **No test image is used
to set it.** `thresholds.json` is that file, one entry per category, with the
underlying scores kept for inspection.

```bash
python calib_scores.py --data-root ~/aiaa3201/data/VisA_pytorch/1cls
```

## What the panels show

`outputs/` holds the four frames used in `demo.mp4`. Each still is annotated with the
image score, the threshold and the OK/NG decision in its header (regenerate with
`python make_stills.py --data-root ...`). They were not picked to look good: the
selection rule is "one of each outcome", and two of the four are failures.

| file | outcome | what it shows |
|---|---|---|
| `chewinggum_053_NG.png` | true positive | a defect found and localised; the heatmap sits on the mask |
| `cashew_075_OK.png` | **missed detection** | a small defect scored 0.109 against a 0.167 threshold — the method says OK |
| `cashew_012_OK.png` | true negative | a normal image cleared, score 0.085 |
| `pipe_fryum_400_NG.png` | **false alarm** | a normal image scored 0.294: the bright crease dominates, the same highlight/edge response the report documents for Part 1 |

Two of the four are errors, which is the point. A demo that only showed the first
panel would misrepresent a method whose weakest categories (candle, pipe_fryum at
1-shot) are already named in the report.

## Video

`demo.mp4` is rendered by `make_demo_video.py` with OpenCV, not screen-captured, so
it is reproducible and free of terminal-font surprises. It ends with a segment that
scores one image with all three methods and puts the heatmaps side by side:

```bash
python make_demo_video.py --three-methods
# or just the still:
python three_methods.py --image .../pipe_fryum/test/bad/045.JPG --category pipe_fryum \
    --gt .../pipe_fryum/ground_truth/bad/045.png --out triptych.png

| panel | what it shows on `pipe_fryum/045` |
|---|---|
| Part 1, template difference | almost nothing: the difference map is near-flat on this texture |
| Part 2, official AnomalyDINO | response concentrated on the object, over the defect |
| Part 3, discriminator | the response is elevated across the whole object rather than concentrated on the defect |

pipe_fryum is the category where the discriminator loses most of its localisation
(0.992 -> 0.659 pixel AUROC, -33.3 points), so it is the honest place to show that
gap; on chewinggum the same head nearly matches the baseline (0.996 -> 0.968). Each
map is normalised to its own range, so the comparison is of *where* each method puts
its response, not how large it is. Nothing here scores the background: every map is
computed on the foreground mask and set to its minimum outside it, so the faint halo
around the object is the sigma = 4 upsampling, not a background response.

## Fidelity

The scoring in `demo_lib.py` reproduces the pipeline used for every number in the
report: frozen DINOv2 ViT-S/14 at 448 px, eight rotations of each reference, 1-NN
in L2-normalised feature space with the distance halved (cosine distance), PCA
background mask on the query, score = mean of the top 1 % of the masked map, and
`dists2map` (sigma = 4) for the heatmap. `demo_lib.verify()` re-scores stored test
images and compares against the scores Part 2 recorded; the largest difference is
3.5e-6, i.e. the rounding of the 5-decimal CSV.

## Requirements

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124  # or cu128
pip install faiss-cpu opencv-python-headless numpy
```

DINOv2 weights (~85 MB) download on first use. `--device` defaults to `cuda` when a GPU
is available and falls back to `cpu` otherwise; on CPU one image takes a few seconds.

## Regenerating the stills

```bash
python make_stills.py --data-root ~/aiaa3201/data/VisA_pytorch/1cls
```

Rewrites the four annotated PNGs in `outputs/` (input | heatmap | ground truth, with
score, threshold and decision in the header). `thresholds.json` is calibrated with the
8-shot/seed-0 bank; `--shot` other than 8 still runs but prints a warning that the OK/NG
comparison is no longer calibrated.
