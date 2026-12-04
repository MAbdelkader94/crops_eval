"""Step 6. Interannual change and crop sequences.

  change_skill.csv          correlation and signal-to-noise ratio of the year-to-year change by level and class
  transitions.parquet       9 x 9 table of two-year transitions (map against CDL) by HUC8 and pair of years
  transition_summary.csv    transition agreement and rotation probabilities, map and CDL, by pair of years
  rotation.parquet          6 x 6 table of eight-year rotation classes (map against CDL) by HUC8
  rotation_summary.csv      area share of each rotation class in the map and in the CDL, and their agreement

    python scripts/06_temporal.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hlseval import config, grid, metrics  # noqa: E402

L3 = np.zeros(14, dtype=np.uint8)
L3[1:] = 3
L3[3], L3[4] = 1, 2          # 1 corn, 2 soybean, 3 other
NAMES3 = ["corn", "soybean", "other"]


def change(cfg):
    tables = cfg.path("tables")
    U = pd.read_csv(tables / "fractions_units.csv", dtype={"unit": str})
    rows = []
    for (level, cname), g in U.groupby(["level", "class"]):
        w = g.pivot_table(index="unit", columns="year", values=["f_map", "f_ref"])
        years = sorted(w["f_map"].columns)
        dm = np.concatenate([(w["f_map"][b] - w["f_map"][a]).to_numpy() for a, b in zip(years[:-1], years[1:])])
        dr = np.concatenate([(w["f_ref"][b] - w["f_ref"][a]).to_numpy() for a, b in zip(years[:-1], years[1:])])
        rows.append(dict(level=level, **{"class": cname}, **metrics.change_skill(dm, dr)))
    T = pd.DataFrame(rows)
    T.to_csv(tables / "change_skill.csv", index=False, float_format="%.4f")
    print(T.to_string(index=False))


def sequences(cfg):
    tables = cfg.path("tables")
    years = [y for y in cfg["years"] if cfg.path("pred", f"map13_{y}.tif").exists() and cfg.path("ref", f"cdl13_{y}.tif").exists()]
    if len(years) < 2:
        print("   fewer than two years on the grid, sequences skipped")
        return
    meta = pd.read_csv(cfg.path("units", "huc12.csv"), dtype=str)
    meta["index"] = meta["index"].astype(int)
    h8 = sorted(meta["huc8"].unique())
    lut8 = np.zeros(meta["index"].max() + 1, dtype=np.int32)
    lut8[meta["index"].to_numpy()] = meta["huc8"].map({h: i + 1 for i, h in enumerate(h8)}).to_numpy()
    n8 = len(h8)
    tr = {(a, b): np.zeros((n8 + 1, 9, 9), dtype=np.int64) for a, b in zip(years[:-1], years[1:])}
    rot = np.zeros((n8 + 1, 6, 6), dtype=np.int64)
    P = [rasterio.open(cfg.path("pred", f"map13_{y}.tif")) for y in years]
    R = [rasterio.open(cfg.path("ref", f"cdl13_{y}.tif")) for y in years]
    with rasterio.open(cfg.path("units", "huc12.tif")) as U:
        for win in grid.windows(U.width, U.height, cfg["grid"]["block"]):
            u = lut8[U.read(1, window=win)]
            if not u.any():
                continue
            p = np.stack([s.read(1, window=win) for s in P])
            r = np.stack([s.read(1, window=win) for s in R])
            p3, r3 = L3[p], L3[r]
            # two-year transitions
            for i, (a, b) in enumerate(zip(years[:-1], years[1:])):
                ok = (p3[i] > 0) & (p3[i + 1] > 0) & (r3[i] > 0) & (r3[i + 1] > 0) & (u > 0)
                if ok.any():
                    tp = (p3[i][ok] - 1) * 3 + (p3[i + 1][ok] - 1)
                    trr = (r3[i][ok] - 1) * 3 + (r3[i + 1][ok] - 1)
                    idx = u[ok].astype(np.int64) * 81 + tp.astype(np.int64) * 9 + trr
                    tr[(a, b)] += np.bincount(idx, minlength=tr[(a, b)].size).reshape(tr[(a, b)].shape)
            # rotation classes over all years
            ok = (p3 > 0).all(0) & (r3 > 0).all(0) & (u > 0)
            if ok.any():
                cp = metrics.rotation_class((p3 == 1).sum(0), (p3 == 2).sum(0), len(years))
                cr = metrics.rotation_class((r3 == 1).sum(0), (r3 == 2).sum(0), len(years))
                idx = u[ok].astype(np.int64) * 36 + (cp[ok].astype(np.int64) - 1) * 6 + (cr[ok] - 1)
                rot += np.bincount(idx, minlength=rot.size).reshape(rot.shape)
    for s in P + R:
        s.close()
    # long tables
    codes = [""] + h8
    parts = []
    for (a, b), cm in tr.items():
        uu, i, j = np.nonzero(cm)
        parts.append(pd.DataFrame({"huc8": np.array(codes, dtype=object)[uu], "year0": a, "year1": b,
                                   "t_map": i, "t_ref": j, "n": cm[uu, i, j]}))
    T = pd.concat(parts, ignore_index=True)
    T.to_parquet(tables / "transitions.parquet", index=False)
    uu, i, j = np.nonzero(rot)
    Rr = pd.DataFrame({"huc8": np.array(codes, dtype=object)[uu], "c_map": i + 1, "c_ref": j + 1, "n": rot[uu, i, j]})
    Rr.to_parquet(tables / "rotation.parquet", index=False)

    # summaries
    rows = []
    for (a, b), cm in tr.items():
        m = cm.sum(0).astype(float)
        n = m.sum()
        if n == 0:
            continue
        row = dict(year0=a, year1=b, transition_agreement=np.trace(m) / n)
        for src, vec in (("map", m.sum(1)), ("cdl", m.sum(0))):
            v = vec.reshape(3, 3)          # rows = crop in year0, columns = crop in year1
            row[f"P_corn_after_soybean_{src}"] = v[1, 0] / v[1].sum() if v[1].sum() else np.nan
            row[f"P_soybean_after_corn_{src}"] = v[0, 1] / v[0].sum() if v[0].sum() else np.nan
            row[f"P_corn_after_corn_{src}"] = v[0, 0] / v[0].sum() if v[0].sum() else np.nan
        rows.append(row)
    pd.DataFrame(rows).to_csv(tables / "transition_summary.csv", index=False, float_format="%.4f")
    m = rot.sum(0).astype(float)
    if m.sum() > 0:
        S = pd.DataFrame({"rotation_class": metrics.ROTATION_CLASSES, "share_map": m.sum(1) / m.sum(),
                          "share_cdl": m.sum(0) / m.sum(),
                          "agreement_given_cdl": np.divide(np.diag(m), m.sum(0), out=np.full(6, np.nan), where=m.sum(0) > 0)})
        S.to_csv(tables / "rotation_summary.csv", index=False, float_format="%.4f")
        # observed sequence agreement against the value expected for independent annual errors
        O = pd.read_csv(tables / "metrics_overall.csv")
        oa = O[(O.level == "domain") & (O.subset == "R1") & (O.legend == "L3") & (O.year.isin(years))].groupby("year")["OA"].mean()
        print(f"   rotation class agreement {np.trace(m) / m.sum():.3f}; product of annual L3 agreements {float(np.prod(oa.to_numpy())):.3f}")
        print(S.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    a = ap.parse_args()
    cfg = config.load(a.config)
    change(cfg)
    sequences(cfg)
