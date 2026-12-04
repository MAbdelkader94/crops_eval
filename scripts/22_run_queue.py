"""Step 22. Train and map the runs of the experiment matrix (experiments.yaml), one after the other.

What exists is not done again, so the same command can be repeated until nothing is left.

    python scripts/22_run_queue.py --list                         # every run with its state
    python scripts/22_run_queue.py --products                     # every product with its maps
    python scripts/22_run_queue.py --tier pilot                   # small runs that check the whole chain
    python scripts/22_run_queue.py --tier t0 t1 t2 --max-hours 8  # stop cleanly after eight hours
    python scripts/22_run_queue.py --tier t2 --only unet          # runs whose name contains 'unet'
    python scripts/22_run_queue.py --tier t2 --dry-run            # what would be done

Without --tier, all tiers that are not marked optional are taken, in the order of experiments.yaml.
With --tier, the tiers are done in the order they are given.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hlseval import config  # noqa: E402
from cropmap import queue, runs  # noqa: E402
from cropmap.common import parse_years  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", nargs="+")
    ap.add_argument("--only", help="keep the runs whose name contains this text")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--products", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-train", action="store_true")
    ap.add_argument("--no-predict", action="store_true")
    ap.add_argument("--max-hours", type=float, default=0)
    ap.add_argument("--drop-weights", action="store_true",
                    help="delete the weights of a network once all its maps are written (saves more than 1 GB per run)")
    ap.add_argument("--years", help="map these years only")
    ap.add_argument("--device")
    ap.add_argument("--config")
    ap.add_argument("--experiments")
    a = ap.parse_args()
    cfg = config.load(a.config)
    exp = runs.load_experiments(a.experiments)
    unknown = [t for t in (a.tier or []) if t not in exp["tiers"]]
    if unknown:
        sys.exit(f"unknown tier {unknown}. Tiers: {list(exp['tiers'])}")
    listing = (a.list or a.products) and not a.tier
    selected = runs.expand(exp, cfg["years"], tiers=list(exp["tiers"]) if listing else a.tier)
    if a.tier:
        selected.sort(key=lambda r: a.tier.index(r["tier"]))      # tiers in the order they were given
    if a.only:
        selected = [r for r in selected if a.only in r["run_id"]]
    prods = runs.products(runs.expand(exp, cfg["years"], tiers=list(exp["tiers"])), cfg["years"])
    pd.set_option("display.width", 250, "display.max_rows", None, "display.max_colwidth", 80)
    if a.products:
        keep = {r["product_id"] for r in selected}
        print(queue.product_table(cfg, {k: v for k, v in prods.items() if k in keep}).to_string(index=False))
        return
    if a.list or a.dry_run:
        t = queue.status_table(cfg, selected, prods)
        print(t.to_string(index=False))
        print(f"{len(t)} runs, {int((t['train'] == 'done').sum())} trained, "
              f"{int((t['train'] == 'n/a').sum())} without training")
        return
    left = queue.run_queue(cfg, exp, selected, prods, max_hours=a.max_hours, device=a.device,
                           do_train=not a.no_train, do_predict=not a.no_predict,
                           years=parse_years(a.years) if a.years else None, drop=a.drop_weights)
    print(f"{len(selected) - left} of {len(selected)} runs finished" + (f", {left} left" if left else ""))
    sys.exit(1 if left else 0)


if __name__ == "__main__":
    main()
