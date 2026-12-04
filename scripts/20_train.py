"""Step 20. Train one run of the experiment matrix.

The run continues from its last finished epoch when it was stopped before.

    python scripts/22_run_queue.py --list                     # names of the runs
    python scripts/20_train.py --run loyo-unet-y2023-d123-b100-full-s0
    python scripts/20_train.py --run <run_id> --max-hours 3   # stop cleanly after three hours
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hlseval import config  # noqa: E402
from cropmap import queue, runs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--max-hours", type=float, default=0)
    ap.add_argument("--device", help="cuda, cuda:1 or cpu (default: the GPU when there is one)")
    ap.add_argument("--config")
    ap.add_argument("--experiments")
    a = ap.parse_args()
    cfg = config.load(a.config)
    exp = runs.load_experiments(a.experiments)
    run = runs.find(runs.expand(exp, cfg["years"], include_optional=True, tiers=list(exp["tiers"])), a.run)
    state = queue.train_one(cfg, run, max_hours=a.max_hours, device=a.device)
    print(a.run, "->", state)


if __name__ == "__main__":
    main()
