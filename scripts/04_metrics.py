"""Step 4. Agreement metrics from the confusion table.

Reads <work>/tables/confusion_huc12.parquet and writes:
  metrics_overall.csv     level, unit, year, subset, stratum, legend, n, OA, Q, A, kappa
  metrics_class.csv       same keys + class, UA, PA, F1, IoU, p_map, p_ref
  table3_domain_by_year.csv, table4_confusion_L6.csv      tables of the paper
  bootstrap_domain.csv    95% intervals of the domain-level F1 of corn and soybean and of OA
Levels: huc12, huc10, huc8, domain, and 'pooled' (all unseen years together).

    python scripts/04_metrics.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hlseval import config, grid, metrics  # noqa: E402

KEYS = ["year", "subset", "stratum"]


def add_levels(df):
    df = df.copy()
    df["huc12"] = df["unit"].astype(str)
    df["huc10"] = df["huc12"].str[:10]
    df["huc8"] = df["huc12"].str[:8]
    df["domain"] = "domain"
    return df


def matrices(df, level):
    """Yield (keys, unit, 13 x 13 matrix) for one aggregation level."""
    g = df.groupby(KEYS + [level, "pred", "ref"], observed=True)["n"].sum().reset_index()
    for keys, part in g.groupby(KEYS + [level], observed=True):
        yield keys[:-1], keys[-1], grid.matrix_from_long(part)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    a = ap.parse_args()
    cfg = config.load(a.config)
    tables = cfg.path("tables")
    df = add_levels(pd.read_parquet(tables / "confusion_huc12.parquet"))
    legends = cfg["legends"]
    o_all, c_all = [], []
    for level in ("huc12", "huc10", "huc8", "domain"):
        for keys, unit, cm in matrices(df, level):
            o, c = metrics.summarize(cm, legends)
            for t in (o, c):
                t.insert(0, "unit", unit)
                t.insert(0, "level", level)
                for k, v in zip(KEYS, keys):
                    t[k] = v
            o_all.append(o)
            c_all.append(c)
        print("level", level, "done")
    # all unseen years pooled, by subset
    pooled = df[df["stratum"] == "S3"].assign(year=0)
    for keys, unit, cm in matrices(pooled, "domain"):
        o, c = metrics.summarize(cm, legends)
        for t in (o, c):
            t.insert(0, "unit", unit)
            t.insert(0, "level", "pooled")
            for k, v in zip(KEYS, keys):
                t[k] = v
        o_all.append(o)
        c_all.append(c)
    O = pd.concat(o_all, ignore_index=True)
    C = pd.concat(c_all, ignore_index=True)
    O.to_csv(tables / "metrics_overall.csv", index=False)
    C.to_csv(tables / "metrics_class.csv", index=False)

    # Table 3: domain by year and stratum, subset R1
    d = O[(O.level == "domain") & (O.subset == "R1")]
    t3 = d.pivot_table(index=["year", "stratum"], columns="legend", values="OA").add_prefix("OA_")
    qa = d[d.legend == "L13"].set_index(["year", "stratum"])[["Q", "A"]]
    cl = C[(C.level == "domain") & (C.subset == "R1") & (C.legend == "L3") & (C["class"].isin(["Corn", "Soybean"]))]
    f = cl.pivot_table(index=["year", "stratum"], columns="class", values=["UA", "PA", "F1", "IoU"])
    f.columns = [f"{m}_{c}" for m, c in f.columns]
    t3 = t3.join(f).join(qa).reset_index()
    t3.to_csv(tables / "table3_domain_by_year.csv", index=False, float_format="%.4f")

    # Table 4: pooled confusion matrix, legend L6, percent of area
    part = df[(df.stratum == "S3") & (df.subset == "R1")]
    cm, names = metrics.merge_matrix(grid.matrix_from_long(part.groupby(["pred", "ref"])["n"].sum().reset_index()), legends["L6"])
    pct = cm / cm.sum() * 100
    t4 = pd.DataFrame(pct, index=names, columns=names)
    t4["Total"] = t4.sum(1)
    t4["UA"] = np.diag(cm) / cm.sum(1) * 100
    t4.loc["Total"] = list(pct.sum(0)) + [100.0, np.nan]
    t4.loc["PA"] = list(np.diag(cm) / cm.sum(0) * 100) + [np.nan, np.nan]
    t4.to_csv(tables / "table4_confusion_L6.csv", float_format="%.2f")

    # bootstrap intervals for the domain, resampling HUC10 blocks
    bs = []
    b = cfg["bootstrap"]
    l3 = legends["L3"]

    def f1(k):
        def fn(cm13):
            m, _ = metrics.merge_matrix(cm13, l3)
            return 2 * m[k, k] / (m[k].sum() + m[:, k].sum()) if (m[k].sum() + m[:, k].sum()) > 0 else np.nan
        return fn

    def oa(cm13):
        return np.trace(cm13) / cm13.sum() if cm13.sum() > 0 else np.nan

    for keys, part in df[df.subset == "R1"].groupby(["year", "stratum"], observed=True):
        by_unit = {u: grid.matrix_from_long(g) for u, g in part.groupby("huc12", observed=True)}
        units = sorted(by_unit)
        cms = np.stack([by_unit[u] for u in units])
        groups = [u[:10] for u in units] if b["block_level"] == "huc10" else [u[:8] for u in units]
        for name, fn in (("F1_corn", f1(0)), ("F1_soybean", f1(1)), ("OA_L13", oa)):
            r = metrics.block_bootstrap(cms, groups, fn, n=b["n"], seed=b["seed"])
            bs.append(dict(year=keys[0], stratum=keys[1], metric=name, **r))
    pd.DataFrame(bs).to_csv(tables / "bootstrap_domain.csv", index=False, float_format="%.4f")
    print("wrote metrics tables in", tables)


if __name__ == "__main__":
    main()
