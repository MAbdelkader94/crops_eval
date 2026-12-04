"""Step 3. Wall-to-wall confusion matrices by unit, year, reference subset and independence stratum.

For every year the map and the benchmark are read window by window, and every valid pixel is
counted in the confusion matrix of its HUC12 unit and of its county. The result is one long table,
<work>/tables/confusion_<unit>.parquet, with columns
    year, unit, subset, stratum, region, pred, ref, n
subset   R1 all pixels, R2 CDL confidence >= threshold, R3 interior of fields (when the layers exist)
stratum  S1 inside a training chip in the fine-tuning year, S2 rest of the domain in the fine-tuning year,
         S3 all other years, V validation chips in the fine-tuning year
region   'all', or, when the product declares held-out subbasins (product.yaml, key regions),
         'in' for the subbasins used for training and 'out' for the subbasins held out in that year
All later steps work from this table, so the rasters are read only once. Steps 4 to 9 sum over
region, so they are not affected by it. Step 31 uses it to separate unseen places.

    python scripts/03_confusion.py --years 2018-2025
    HLSEVAL_PRODUCT=<product> python scripts/03_confusion.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hlseval import config, grid  # noqa: E402


def parse_years(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def region_lut(cfg, y):
    """Lookup table HUC12 index -> region code (1 = in, 2 = out) for one year, or None.

    The product declares the subbasins (HUC8) that were held out from training in each year:
        regions: {2019: ["07080205", "07080206"], ...}
    """
    regions = (cfg.get("product_meta") or {}).get("regions")
    if not regions:
        return None
    held = regions.get(y, regions.get(str(y), []))
    held = {str(h).zfill(8) for h in (held or [])}
    meta = pd.read_csv(cfg.path("units", "huc12.csv"), dtype=str)
    lut = np.zeros(int(meta["index"].astype(int).max()) + 1, dtype=np.uint8)
    idx = meta["index"].astype(int).to_numpy()
    lut[idx] = np.where(meta["huc8"].str.zfill(8).isin(held).to_numpy(), 2, 1)
    return lut


def run_year(cfg, y, unit_name, codes):
    pred_p = cfg.path("pred", f"map13_{y}.tif")
    ref_p = cfg.path("ref", f"cdl13_{y}.tif")
    if not pred_p.exists() or not ref_p.exists():
        print(f"   {y}: missing {pred_p.name if not pred_p.exists() else ref_p.name}, skipped")
        return None
    conf_p = cfg.path("ref", f"cdlconf_{y}.tif")
    fld_p = cfg.path("units", "field_interior.tif")
    chips_p = cfg.path("units", "chips.tif")
    n_units = len(codes) - 1
    thr = cfg["thresholds"]["cdl_confidence"]
    train = cfg.get("train_year") is not None and (y == cfg["train_year"])
    rlut = region_lut(cfg, y)
    acc = {}
    with rasterio.open(pred_p) as P, rasterio.open(ref_p) as R, rasterio.open(cfg.path("units", f"{unit_name}.tif")) as U:
        C = rasterio.open(conf_p) if conf_p.exists() else None
        F = rasterio.open(fld_p) if fld_p.exists() else None
        H = rasterio.open(chips_p) if (train and chips_p.exists()) else None
        G = rasterio.open(cfg.path("units", "huc12.tif")) if (rlut is not None and unit_name != "huc12") else None
        for win in grid.windows(P.width, P.height, cfg["grid"]["block"]):
            u = U.read(1, window=win)
            if not u.any():
                continue
            p, r = P.read(1, window=win), R.read(1, window=win)
            subsets = {"R1": None}
            if C is not None:
                subsets["R2"] = C.read(1, window=win) >= thr
            if F is not None:
                subsets["R3"] = F.read(1, window=win) > 0
            if train:
                chip = H.read(1, window=win) if H is not None else np.zeros_like(p)
                strata = {"S1": chip == 1, "V": chip == 2, "S2": chip == 0}
            else:
                strata = {"S3": None}
            if rlut is None:
                regions = {"all": None}
            else:
                reg = rlut[u if G is None else G.read(1, window=win)]
                regions = {"in": reg == 1, "out": reg == 2}
            for sname, smask in subsets.items():
                for tname, tmask in strata.items():
                    for rname, rmask in regions.items():
                        m = None
                        for part in (smask, tmask, rmask):
                            if part is not None:
                                m = part if m is None else (m & part)
                        key = (sname, tname, rname)
                        acc[key] = grid.accumulate(p, r, u, n_units, acc.get(key), m)
        for h in (C, F, H, G):
            if h is not None:
                h.close()
    parts = [grid.to_long(cm, codes, year=y, subset=k[0], stratum=k[1], region=k[2]) for k, cm in acc.items()]
    df = pd.concat(parts, ignore_index=True)
    print(f"   {y} {unit_name}: {int(df['n'].sum() / max(1, len(set(df['subset'])))):,} pixels per subset on average, "
          f"subsets {sorted(set(df['subset']))}, regions {sorted(set(df['region']))}")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years")
    ap.add_argument("--units", default="huc12,county")
    ap.add_argument("--config")
    a = ap.parse_args()
    cfg = config.load(a.config)
    years = parse_years(a.years) if a.years else cfg["years"]
    tables = cfg.path("tables", mkdir=True)
    tables.mkdir(parents=True, exist_ok=True)
    for unit_name in a.units.split(","):
        meta_p = cfg.path("units", f"{unit_name}.csv")
        if not meta_p.exists():
            print(f"   {unit_name}: {meta_p} not found, skipped")
            continue
        meta = pd.read_csv(meta_p, dtype=str)
        col = "huc12" if unit_name == "huc12" else "GEOID"
        codes = [""] + meta.sort_values("index", key=lambda s: s.astype(int))[col].tolist()
        out = tables / f"confusion_{unit_name}.parquet"
        old = pd.read_parquet(out) if out.exists() else None
        new = [d for d in (run_year(cfg, y, unit_name, codes) for y in years) if d is not None]
        if not new:
            continue
        new = pd.concat(new, ignore_index=True)
        if old is not None:
            if "region" not in old.columns:
                old["region"] = "all"
            old = old[~old["year"].isin(new["year"].unique())]
            new = pd.concat([old, new], ignore_index=True)
        new.to_parquet(out, index=False)
        print("wrote", out, len(new), "rows")


if __name__ == "__main__":
    main()
