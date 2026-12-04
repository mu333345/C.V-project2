"""Part 2 experiment driver: official AnomalyDINO reproduction on six VisA categories.

Runs the *official* implementation (third_party/AnomalyDINO, minimally patched, see
patches/MODIFICATIONS.md) for every (shot, seed) pair in a separate process so that
inference time and peak GPU memory are measured per configuration.

Protocol:
  * categories: candle, capsules, cashew, chewinggum, fryum, pipe_fryum
  * shots: 1, 2, 4, 8
  * seeds: 0, 1, 2  (non-overlapping reference selections)
  * preprocessing: agnostic (rotation augmentation + PCA background masking)
  * backbone: dinov2_vits14, smaller edge 448
  * the first 20 sorted training images per category are reserved for calibration

    python -u scripts/run_part2.py --shots 1 2 4 8 --seeds 0 1 2
"""
import argparse
import os
import subprocess
import sys
import time

CATEGORIES = ["candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"]
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data/VisA_pytorch/1cls")
    ap.add_argument("--shots", nargs="+", type=int, default=[1, 2, 4, 8])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--objects", default=",".join(CATEGORIES))
    ap.add_argument("--resolution", type=int, default=448)
    ap.add_argument("--model", default="dinov2_vits14")
    ap.add_argument("--n-calib", type=int, default=20)
    ap.add_argument("--results", default="results_VisA")
    ap.add_argument("--no-segm", action="store_true", help="skip pixel-level evaluation")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    env = dict(os.environ)
    env["VISAVIEW_OBJECTS"] = args.objects
    env["PART2_N_CALIB"] = str(args.n_calib)
    env["PART2_DINOV2_HUB"] = os.path.join(ROOT, "vendor", "dinov2-main")
    env["PYTHONPATH"] = ROOT + os.pathsep + env.get("PYTHONPATH", "")
    # keep all caches inside the workspace (the user profile cache is not writable here)
    env["TORCH_HOME"] = os.path.join(ROOT, "cache", "torch")
    env["HF_HOME"] = os.path.join(ROOT, "cache", "hf")

    model_dir = f"{args.model}_{args.resolution}"
    ref_manifest = os.path.join(args.results, model_dir, "references.jsonl")
    os.makedirs(os.path.dirname(ref_manifest), exist_ok=True)
    env["PART2_REF_MANIFEST"] = ref_manifest

    for shot in args.shots:
        for seed in args.seeds:
            out_dir = os.path.join(args.results, model_dir, f"{shot}-shot_preprocess=agnostic")
            metrics = os.path.join(out_dir, f"metrics_seed={seed}.json")
            if os.path.exists(metrics):
                print(f"[skip] shot={shot} seed={seed} (metrics exist)", flush=True)
                continue
            memfile = os.path.join(out_dir, f"memory_seed={seed}.json")
            cmd = [sys.executable, "-u", os.path.join("part2", "launch.py"),
                   "--shot", str(shot), "--seed", str(seed), "--memfile", memfile, "--",
                   "--dataset", "VisA",
                   "--data_root", args.data_root,
                   "--model_name", args.model,
                   "--resolution", str(args.resolution),
                   "--preprocess", "agnostic",
                   "--shots", str(shot),
                   "--num_seeds", "1",
                   "--just_seed", str(seed),
                   "--faiss_on_cpu",
                   "--eval_segm" if not args.no_segm else "--no-eval_segm",
                   "--eval_clf",
                   "--save_examples",
                   "--warmup_iters", "5",
                   "--num_threads", "8",
                   "--device", "cuda:0"]
            print(f"[run] shot={shot} seed={seed}: {os.path.join(out_dir, f'metrics_seed={seed}.json')}",
                  flush=True)
            if args.dry_run:
                continue
            t0 = time.time()
            r = subprocess.run(cmd, cwd=ROOT, env=env)
            if r.returncode != 0:
                print(f"[FAIL] shot={shot} seed={seed} rc={r.returncode} "
                      f"({time.time() - t0:.1f}s)", flush=True)
                continue
            print(f"[done] shot={shot} seed={seed} in {time.time() - t0:.1f}s", flush=True)

    subprocess.run([sys.executable, os.path.join("scripts", "aggregate_part2.py"),
                    "--results", os.path.join(args.results, model_dir),
                    "--out", os.path.join("results", "part2_summary"),
                    "--shots"] + [str(s) for s in args.shots], check=True)


if __name__ == "__main__":
    main()
