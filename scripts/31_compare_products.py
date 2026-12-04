"""Step 31. Put the products side by side and test their differences.

Needs step 30 (at least step 03) for every product that is compared. Outputs in <work>/comparisons:
  summary_products.csv        F1 of corn and soybean, overall agreement, mean IoU and RMSE of the row crop
                              fraction of the HUC12 units, for every product, year and region
  compare__<reference>.csv    difference of every product to the reference with a paired block bootstrap
                              interval, and whether it is different from zero and inside the equivalence margin

Regions: all = whole domain, in = subbasins used for training, out = subbasins held out in that year.
Years: each year, 'all', and 'unseen' = the years that are not the fine-tuning year of a compared product.

    python scripts/31_compare_products.py --ref released-released_v1
    python scripts/31_compare_products.py --ref loyo-unet-d123-b100-full-s0 --products loyo-prithvi_v2_300-d123-b100-full-s0
    python scripts/31_compare_products.py --ref loyo-unet-d123-b100-full-s0 --regions all,out
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hlseval import config  # noqa: E402
from cropmap import compare  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", help="reference product (product a of every comparison)")
    ap.add_argument("--products", nargs="+", help="products to compare with the reference (default: all evaluated)")
    ap.add_argument("--regions", default="all,in,out")
    ap.add_argument("--subset", default="R1")
    ap.add_argument("--config")
    a = ap.parse_args()
    cfg = config.load(a.config)
    root = Path(cfg["paths"]["work"]) / "products"
    evaluated = sorted(p.name for p in root.glob("*") if (p / "tables" / "confusion_huc12.parquet").exists())
    if not evaluated:
        sys.exit("no product has been evaluated yet. Run scripts/30_evaluate_product.py")
    out = Path(cfg["paths"]["work"]) / "comparisons"
    out.mkdir(parents=True, exist_ok=True)
    regions = [r.strip() for r in a.regions.split(",")]
    s = compare.summary(cfg, evaluated, a.subset, regions)
    s.to_csv(out / "summary_products.csv", index=False, float_format="%.3f")
    pd.set_option("display.width", 250, "display.max_rows", None, "display.max_colwidth", 60)
    print("years that no product has seen in training, pooled:")
    print(s[s["year"] == "unseen"].drop(columns=["label", "year"]).to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print("wrote", out / "summary_products.csv")
    if not a.ref:
        return
    if a.ref not in evaluated:
        sys.exit(f"the reference {a.ref} has no confusion table. Evaluated products: {evaluated}")
    others = a.products or [p for p in evaluated if p != a.ref]
    tables = []
    for p in others:
        for region in regions:
            try:
                tables.append(compare.compare(cfg, a.ref, p, region=region, subset=a.subset))
            except (ValueError, RuntimeError, FileNotFoundError) as e:
                print(f"   {p}, region {region}: not compared ({e})")
    if not tables:
        sys.exit("no comparison could be made")
    t = pd.concat(tables, ignore_index=True)
    f = out / f"compare__{a.ref}.csv"
    t.to_csv(f, index=False, float_format="%.3f")
    show = t[(t["year"] == "unseen") & t["metric"].isin(["F1_corn", "F1_soybean", "rmse_rowcrop"])]
    print(show[["product_b", "region", "metric", "value_a", "value_b", "b_better_by", "lo", "hi", "verdict"]]
          .to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print("wrote", f)


if __name__ == "__main__":
    main()
