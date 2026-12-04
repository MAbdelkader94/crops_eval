"""Step 30. Evaluate map products with steps 3 to 9.

Each product is evaluated exactly like the released model: the same benchmark, units, metrics, tables
and figures. The results go to <work>/products/<product>/tables and figures.

    python scripts/30_evaluate_product.py --product loyo-unet-d123-b100-full-s0
    python scripts/30_evaluate_product.py --all                   # every product that has maps and no tables yet
    python scripts/30_evaluate_product.py --all --steps 03,04     # confusion tables and metrics only
    python scripts/30_evaluate_product.py --all --redo
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hlseval import config  # noqa: E402

STEPS = {"03": "03_confusion.py", "04": "04_metrics.py", "05": "05_scales.py", "06": "06_temporal.py",
         "07": "07_county_acreage.py", "08": "08_drivers.py", "09": "09_figures.py"}


def evaluate(product, steps, cfg_path=None):
    """Run the steps for one product. Returns {step: 'ok' | 'failed' | 'skipped'}."""
    env = dict(os.environ, HLSEVAL_PRODUCT=product)
    here = Path(__file__).resolve().parent
    out = {}
    for s in steps:
        if out.get("03") == "failed":
            out[s] = "skipped"
            continue
        cmd = [sys.executable, str(here / STEPS[s])] + (["--config", str(cfg_path)] if cfg_path else [])
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        out[s] = "ok" if r.returncode == 0 else "failed"
        if r.returncode != 0:
            print(f"   {product} step {s} failed:\n{(r.stderr or r.stdout)[-1500:]}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--product", nargs="+")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--steps", default=",".join(STEPS))
    ap.add_argument("--redo", action="store_true", help="with --all: also the products that have tables")
    ap.add_argument("--config")
    a = ap.parse_args()
    cfg = config.load(a.config)
    steps = [s.strip() for s in a.steps.split(",") if s.strip()]
    bad = [s for s in steps if s not in STEPS]
    if bad:
        sys.exit(f"unknown step {bad}. Steps: {list(STEPS)}")
    root = Path(cfg["paths"]["work"]) / "products"
    if a.all:
        products = sorted(p.name for p in root.glob("*") if any((p / "pred").glob("map13_*.tif")))
        if not a.redo:
            products = [p for p in products if not (root / p / "tables" / "confusion_huc12.parquet").exists()]
    else:
        products = a.product or []
    if not products:
        print("nothing to evaluate")
        return
    failed = 0
    for p in products:
        if not any((root / p / "pred").glob("map13_*.tif")):
            print(f"{p}: no map, skipped")
            failed += 1
            continue
        res = evaluate(p, steps, a.config)
        print(f"{p}: " + ", ".join(f"{k} {v}" for k, v in res.items()))
        failed += any(v != "ok" for v in res.values())
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
