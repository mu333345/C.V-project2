"""Launcher for the official AnomalyDINO runner.

Why a launcher and not a direct call:
  * it registers an `atexit` hook that records the peak CUDA memory of the run;
  * it sets the environment variables used by the (minimally patched) official code:
      VISAVIEW_OBJECTS  - restrict VisA to the six project categories
      PART2_N_CALIB     - number of normal training images reserved for calibration
      PART2_REF_MANIFEST- JSONL file recording the exact reference files per (object, shot, seed)
      PART2_DINOV2_HUB  - local DINOv2 hub checkout (no GitHub access needed)

Example:
    python part2/launch.py --shot 4 --seed 0 --memfile results/mem.json -- \
        --dataset VisA --data_root data/VisA_pytorch/1cls --shots 4 --num_seeds 1 --just_seed 0
"""
import atexit
import json
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def main():
    argv = sys.argv[1:]
    if "--" not in argv:
        raise SystemExit(__doc__)
    cut = argv.index("--")
    own, official = argv[:cut], argv[cut + 1:]

    memfile = None
    if "--memfile" in own:
        memfile = own[own.index("--memfile") + 1]

    sys.path.insert(0, os.path.join(ROOT, "third_party", "AnomalyDINO"))

    import torch

    if memfile:
        def dump():
            stats = {
                "peak_allocated_mb": torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else 0.0,
                "peak_reserved_mb": torch.cuda.max_memory_reserved() / 2**20 if torch.cuda.is_available() else 0.0,
                "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                "torch": torch.__version__,
            }
            os.makedirs(os.path.dirname(os.path.abspath(memfile)), exist_ok=True)
            with open(memfile, "w") as f:
                json.dump(stats, f, indent=2)
            print(f"[mem] wrote {memfile}: {stats}", flush=True)

        atexit.register(dump)

    sys.argv = ["run_anomalydino.py"] + official
    runpy.run_path(os.path.join(ROOT, "third_party", "AnomalyDINO", "run_anomalydino.py"),
                   run_name="__main__")


if __name__ == "__main__":
    main()
