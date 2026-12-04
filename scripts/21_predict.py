"""Step 21. Wall-to-wall maps of one run or of one product.

A product is the set of annual maps that is evaluated. In the leave-one-year-out regime its maps come
from several runs: the map of year Y from the run that held out Y.

    python scripts/21_predict.py --run loyo-unet-y2023-d123-b100-full-s0      # the maps this run is in charge of
    python scripts/21_predict.py --product loyo-unet-d123-b100-full-s0        # all maps of the product
    python scripts/21_predict.py --product released-released_v1 --years 2023
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hlseval import config  # noqa: E402
from cropmap import queue, runs  # noqa: E402
from cropmap.common import parse_years  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run")
    g.add_argument("--product")
    ap.add_argument("--years")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--device")
    ap.add_argument("--config")
    ap.add_argument("--experiments")
    a = ap.parse_args()
    cfg = config.load(a.config)
    exp = runs.load_experiments(a.experiments)
    all_runs = runs.expand(exp, cfg["years"], tiers=list(exp["tiers"]))
    prods = runs.products(all_runs, cfg["years"])
    years = parse_years(a.years) if a.years else None
    if a.run:
        todo = [runs.find(all_runs, a.run)]
    else:
        if a.product not in prods:
            sys.exit(f"product {a.product} is not in the experiment matrix. See scripts/22_run_queue.py --products")
        todo = [r for r in all_runs if r["product_id"] == a.product]
    for run in todo:
        if runs.train_status(cfg, run) not in ("done", "n/a"):
            print(f"{run['run_id']}: not trained yet, skipped")
            continue
        queue.predict_one(cfg, run, prods[run["product_id"]], exp, years, a.device, overwrite=a.overwrite)


if __name__ == "__main__":
    main()
