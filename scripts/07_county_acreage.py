"""Step 7. Mapped area against reported county acreage.

Mapped area by county comes from <work>/tables/confusion_county.parquet (pixel counting, for the Prithvi
maps and for the CDL). Reported area comes from
  NASS   county estimates of planted area, downloaded from Quick Stats. A free API key is needed:
         https://quickstats.nass.usda.gov/api  ->  set the environment variable NASS_API_KEY
  FSA    crop acreage reported to the Farm Service Agency. The yearly Excel files of FSA differ in layout,
         so prepare one tidy file <work>/tables/fsa_county_acreage.csv with the columns
         year, GEOID, crop (CORN or SOYBEANS), planted_acres, prevented_acres
Outputs in <work>/tables/: nass_county_acreage.csv, county_acreage.csv, county_acreage_summary.csv

    python scripts/07_county_acreage.py
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hlseval import config, metrics  # noqa: E402

API = "https://quickstats.nass.usda.gov/api/api_GET/"
STATES = ["IA", "MN", "WI", "IL", "MO", "KS", "NE", "SD"]
ITEMS = {"CORN": "CORN - ACRES PLANTED", "SOYBEANS": "SOYBEANS - ACRES PLANTED"}
CLASS = {"CORN": 3, "SOYBEANS": 4}
ACRE_HA = 0.404686


def nass(cfg, out):
    if out.exists():
        return pd.read_csv(out, dtype={"GEOID": str})
    key = os.environ.get("NASS_API_KEY")
    if not key:
        print("   NASS_API_KEY is not set, NASS comparison skipped")
        return None
    rows = []
    for crop, item in ITEMS.items():
        for st in STATES:
            r = requests.get(API, params=dict(key=key, source_desc="SURVEY", short_desc=item, agg_level_desc="COUNTY",
                                              state_alpha=st, year__GE=min(cfg["years"]), year__LE=max(cfg["years"]),
                                              format="JSON"), timeout=120)
            if r.status_code != 200:
                print("   Quick Stats returned", r.status_code, "for", crop, st)
                continue
            for d in r.json().get("data", []):
                if d.get("county_code") in ("998", "999", ""):
                    continue
                try:
                    v = float(d["Value"].replace(",", ""))
                except ValueError:
                    continue
                rows.append(dict(year=int(d["year"]), GEOID=d["state_fips_code"] + d["county_code"], crop=crop, planted_acres=v))
            time.sleep(0.5)
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print("   wrote", out.name, len(df), "rows")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--min-share", type=float, default=0.99, help="share of the county that must lie inside the domain")
    a = ap.parse_args()
    cfg = config.load(a.config)
    tables = cfg.path("tables")
    px_ha = cfg["grid"]["res"] ** 2 / 1e4
    C = pd.read_parquet(tables / "confusion_county.parquet")
    C = C[C.subset == "R1"]
    meta = pd.read_csv(cfg.path("units", "county.csv"), dtype={"GEOID": str})
    inside = set(meta[meta.share_in_domain >= a.min_share]["GEOID"])
    rows = []
    for crop, k in CLASS.items():
        m = C[C.pred == k].groupby(["year", "unit"])["n"].sum() * px_ha
        r = C[C.ref == k].groupby(["year", "unit"])["n"].sum() * px_ha
        t = pd.DataFrame({"prithvi_ha": m, "cdl_ha": r}).fillna(0).reset_index().rename(columns={"unit": "GEOID"})
        t["crop"] = crop
        rows.append(t)
    M = pd.concat(rows, ignore_index=True)
    M = M[M.GEOID.isin(inside)]
    sources = {}
    inputs = cfg.path("inputs")          # shared by all map products
    inputs.mkdir(parents=True, exist_ok=True)
    n = nass(cfg, inputs / "nass_county_acreage.csv")
    if n is not None and len(n):
        sources["nass"] = n.assign(reported_ha=n.planted_acres * ACRE_HA)[["year", "GEOID", "crop", "reported_ha"]]
    fsa = inputs / "fsa_county_acreage.csv"
    if fsa.exists():
        f = pd.read_csv(fsa, dtype={"GEOID": str})
        sources["fsa"] = f.assign(reported_ha=f.planted_acres * ACRE_HA)[["year", "GEOID", "crop", "reported_ha"]]
    if not sources:
        M.to_csv(tables / "county_acreage.csv", index=False)
        print("no reported acreage available yet. Mapped areas written to county_acreage.csv")
        return
    out, summ = [], []
    for sname, s in sources.items():
        j = M.merge(s, on=["year", "GEOID", "crop"], how="inner").assign(source=sname)
        out.append(j)
        for (crop,), g in j.groupby(["crop"]):
            for prod in ("prithvi_ha", "cdl_ha"):
                e = (g[prod] - g.reported_ha) / 1000.0
                rel = (g[prod].sum() - g.reported_ha.sum()) / g.reported_ha.sum() * 100
                r2 = np.corrcoef(g[prod], g.reported_ha)[0, 1] ** 2 if len(g) > 2 else np.nan
                summ.append(dict(source=sname, crop=crop, product=prod.replace("_ha", ""), n=len(g), bias_kha=e.mean(),
                                 rmse_kha=np.sqrt((e ** 2).mean()), total_relative_error_pct=rel, r2=r2))
    pd.concat(out, ignore_index=True).to_csv(tables / "county_acreage.csv", index=False, float_format="%.1f")
    S = pd.DataFrame(summ)
    S.to_csv(tables / "county_acreage_summary.csv", index=False, float_format="%.3f")
    print(S.to_string(index=False))


if __name__ == "__main__":
    main()
