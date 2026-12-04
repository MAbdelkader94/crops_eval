"""Step 5. Crop fractions across spatial scales.

Fractions of corn, soybean and row crops in the Prithvi maps and in the CDL are compared
  - for hydrologic units and counties, from the confusion table (no raster reading)
  - for square blocks of increasing size, from the rasters
Outputs in <work>/tables/:
  fractions_units.csv    level, unit, year, class, f_map, f_ref, n            (unseen years and the fine-tuning year)
  fractions_blocks.parquet  block size, year, class, f_map, f_ref
  table5_scales.csv      bias, RMSE, R2 and slope by scale and class, unseen years, with the area of the units
  fitness.csv            smallest scale that meets the fitness criterion of the config

    python scripts/05_scales.py              # units and blocks
    python scripts/05_scales.py --no-blocks  # skip the raster part
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hlseval import config, grid, metrics  # noqa: E402

CLASSES = {"Corn": [3], "Soybean": [4], "Row crop": [3, 4]}


def unit_fractions(cfg):
    tables = cfg.path("tables")
    rows = []
    for unit_name, levels in (("huc12", {"huc12": 12, "huc10": 10, "huc8": 8}), ("county", {"county": None})):
        f = tables / f"confusion_{unit_name}.parquet"
        if not f.exists():
            continue
        df = pd.read_parquet(f)
        df = df[df.subset == "R1"]
        for level, n in levels.items():
            d = df.assign(u=df["unit"].astype(str).str[:n] if n else df["unit"].astype(str))
            tot = d.groupby(["year", "u"])["n"].sum()
            for cname, codes in CLASSES.items():
                m = d[d.pred.isin(codes)].groupby(["year", "u"])["n"].sum()
                r = d[d.ref.isin(codes)].groupby(["year", "u"])["n"].sum()
                t = pd.DataFrame({"n": tot, "f_map": m, "f_ref": r}).fillna({"f_map": 0, "f_ref": 0}).reset_index()
                t["f_map"] /= t["n"]
                t["f_ref"] /= t["n"]
                t["class"] = cname
                t["level"] = level
                rows.append(t.rename(columns={"u": "unit"}))
    out = pd.concat(rows, ignore_index=True)
    out["area_km2"] = out["n"] * (cfg["grid"]["res"] ** 2) / 1e6
    out.to_csv(tables / "fractions_units.csv", index=False, float_format="%.6f")
    return out


def block_fractions(cfg):
    tables = cfg.path("tables")
    rows = []
    ks = cfg["scales"]["blocks_px"]
    big = max(ks)
    min_share = cfg["scales"]["min_valid_share"]
    for y in cfg["years"]:
        pp, rp = cfg.path("pred", f"map13_{y}.tif"), cfg.path("ref", f"cdl13_{y}.tif")
        if not pp.exists() or not rp.exists():
            continue
        with rasterio.open(pp) as P, rasterio.open(rp) as R:
            # read in tiles whose size is a multiple of every block size, so that blocks never straddle tiles
            tile = big * max(1, cfg["grid"]["block"] // big)
            for win in grid.windows(P.width, P.height, tile):
                p, r = P.read(1, window=win), R.read(1, window=win)
                both = (p > 0) & (r > 0)
                if not both.any():
                    continue
                p = np.where(both, p, 0)
                r = np.where(both, r, 0)
                for k in ks:
                    cp, vp = grid.block_counts(p, CLASSES, k)
                    cr, _ = grid.block_counts(r, CLASSES, k)
                    ok = vp >= min_share * k * k
                    if not ok.any():
                        continue
                    for cname in CLASSES:
                        rows.append(pd.DataFrame({"k": k, "year": y, "class": cname,
                                                  "f_map": (cp[cname][ok] / vp[ok]).astype("float32"),
                                                  "f_ref": (cr[cname][ok] / vp[ok]).astype("float32")}))
        print("   blocks", y, "done")
    if not rows:
        return None
    out = pd.concat(rows, ignore_index=True)
    out.to_parquet(tables / "fractions_blocks.parquet", index=False)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-blocks", action="store_true")
    ap.add_argument("--config")
    a = ap.parse_args()
    cfg = config.load(a.config)
    tables = cfg.path("tables")
    res = cfg["grid"]["res"]
    U = unit_fractions(cfg)
    B = None if a.no_blocks else block_fractions(cfg)
    unseen = [y for y in cfg["years"] if y != cfg["train_year"]]
    rows = []
    if B is not None:
        for (k, cname), g in B[B.year.isin(unseen)].groupby(["k", "class"]):
            rows.append(dict(scale=f"block {k * res} m", kind="block", area_km2=(k * res) ** 2 / 1e6, **{"class": cname},
                             **metrics.fraction_errors(g.f_map, g.f_ref)))
    for (level, cname), g in U[U.year.isin(unseen)].groupby(["level", "class"]):
        rows.append(dict(scale=level, kind="unit", area_km2=float(g.area_km2.median()), **{"class": cname},
                         **metrics.fraction_errors(g.f_map, g.f_ref)))
    T = pd.DataFrame(rows).sort_values(["class", "area_km2"])
    T.to_csv(tables / "table5_scales.csv", index=False, float_format="%.4f")
    th = cfg["thresholds"]
    fit = T[(T["class"] == "Row crop") & (T.rmse <= th["fitness_rmse"]) & (T.bias.abs() <= th["fitness_bias"])]
    msg = fit.sort_values("area_km2").head(1)
    msg.to_csv(tables / "fitness.csv", index=False)
    print(T.to_string(index=False))
    print("smallest scale that meets the fitness criterion for row crops:",
          msg["scale"].iloc[0] if len(msg) else "none")


if __name__ == "__main__":
    main()
