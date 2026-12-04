"""Paired comparison of map products.

Two products are compared on the same watersheds and years. The uncertainty of the difference comes
from a block bootstrap: HUC10 watersheds are drawn with replacement, the same draw for both products,
so that what the two maps share (the landscape, the benchmark, the scenes) cancels in the difference.

For each metric the table gives the difference b - a with its interval and two statements:
    different    the interval excludes zero
    equivalent   the interval lies inside the margin (config.yaml, compare.margin, in points)
A difference can be both, real and too small to matter. "Higher is better" holds for every column of
the difference: for the RMSE of the row crop fraction the sign is turned, so that a positive value
always means that product b is better.

Both products are scored on the same pixels: all pixels of the units, without the separation into
strata that step 3 makes for the year of the fine-tuning labels. Rows are given for every year and for
two sets of years: 'all', and 'unseen', the years that are not the fine-tuning year of either product
(2022 for the released model and for the models trained on the public chips). Use 'unseen' for the
conclusions: in the fine-tuning year a product has seen a part of the benchmark.

Works from the tables of step 3 (<work>/products/<product>/tables/confusion_huc12.parquet).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .common import CORN, N_CLASSES, SOY

METRICS = ("F1_corn", "F1_soybean", "OA", "mIoU", "rmse_rowcrop")


# ------------------------------------------------------------------ reading
def product_meta(cfg, product):
    p = Path(cfg["paths"]["work"]) / "products" / product / "product.yaml"
    return (yaml.safe_load(open(p, encoding="utf-8")) or {}) if p.exists() else {}


def load_confusion(cfg, product, subset="R1"):
    """Confusion counts by year and HUC12 unit, summed over the strata and regions of step 3."""
    p = Path(cfg["paths"]["work"]) / "products" / product / "tables" / "confusion_huc12.parquet"
    if not p.exists():
        raise FileNotFoundError(f"{p} not found. Run scripts/30_evaluate_product.py --product {product}")
    df = pd.read_parquet(p)
    df = df[df["subset"] == subset]
    return df.groupby(["year", "unit", "pred", "ref"], observed=True)["n"].sum().reset_index()


def unseen_years(years, *metas):
    """Years that are not the fine-tuning year of any of the products."""
    seen = {int(m["train_year"]) for m in metas if m.get("train_year") is not None}
    return [y for y in years if int(y) not in seen]


def region_filter(df, regions, region):
    """Rows of the units inside ('in') or outside ('out') the training region of each year."""
    if region == "all":
        return df
    if not regions:
        raise ValueError("region 'in' or 'out' needs a product with held-out subbasins (product.yaml, key regions)")
    h8 = df["unit"].astype(str).str[:8]
    held = pd.Series(False, index=df.index)
    for y, units in regions.items():
        held |= (df["year"] == int(y)) & h8.isin([str(u).zfill(8) for u in units])
    return df[held] if region == "out" else df[~held]


def to_array(df, units, years):
    """Confusion matrices as an array (years, units, 13, 13)."""
    ui = {u: i for i, u in enumerate(units)}
    yi = {y: i for i, y in enumerate(years)}
    a = np.zeros((len(years), len(units), N_CLASSES, N_CLASSES))
    d = df[df["year"].isin(years) & df["unit"].isin(units)]
    np.add.at(a, (d["year"].map(yi).to_numpy(), d["unit"].map(ui).to_numpy(), d["pred"].to_numpy() - 1,
                  d["ref"].to_numpy() - 1), d["n"].to_numpy())
    return a


# ------------------------------------------------------------------ metrics
def matrix_metrics(cm):
    """Metrics of a 13 x 13 matrix (rows = map, columns = benchmark), in percent."""
    diag, row, col = np.diag(cm), cm.sum(1), cm.sum(0)
    n = cm.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = 2 * diag / (row + col)
        iou = diag / (row + col - diag)
    present = col > 0
    return dict(F1_corn=100 * f1[CORN - 1], F1_soybean=100 * f1[SOY - 1], OA=100 * diag.sum() / n if n else np.nan,
                mIoU=100 * np.nanmean(iou[present]) if present.any() else np.nan)


def unit_fractions(a, min_pixels=1000):
    """Row crop fraction of each unit and year in the map and in the benchmark, in percent. (years, units) arrays."""
    n = a.sum((2, 3))
    rc = [CORN - 1, SOY - 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        f_map = 100 * a[:, :, rc, :].sum((2, 3)) / n
        f_ref = 100 * a[:, :, :, rc].sum((2, 3)) / n
    small = n < min_pixels
    f_map[small], f_ref[small] = np.nan, np.nan
    return f_map, f_ref


def _rmse(err2, weight):
    """Root of the weighted mean of squared errors (years, units), ignoring units without data."""
    ok = np.isfinite(err2)
    w = np.where(ok, weight, 0.0)
    return float(np.sqrt((np.where(ok, err2, 0.0) * w).sum() / w.sum())) if w.sum() > 0 else np.nan


def all_metrics(a, weight=None):
    """Metrics of a set of matrices (years, units, 13, 13). weight (units,) repeats units, for the bootstrap."""
    w = np.ones(a.shape[1]) if weight is None else weight
    out = matrix_metrics(np.tensordot(w, a.sum(0), axes=1))
    f_map, f_ref = unit_fractions(a)
    out["rmse_rowcrop"] = _rmse((f_map - f_ref) ** 2, np.broadcast_to(w, f_map.shape))
    return out


# ------------------------------------------------------------------ comparison
def paired(a, b, groups, n_boot=1000, seed=0, level=0.90, margin=3.0):
    """Difference b - a of every metric with a paired block bootstrap interval.

    a, b    arrays (years, units, 13, 13) of the two products on the same units
    groups  block label of each unit (its HUC10)
    """
    labels, inv = np.unique(np.asarray(groups), return_inverse=True)
    est_a, est_b = all_metrics(a), all_metrics(b)
    rng = np.random.default_rng(seed)
    draws = {m: np.empty(n_boot) for m in METRICS}
    for k in range(n_boot):
        w = np.bincount(rng.integers(0, labels.size, labels.size), minlength=labels.size)[inv].astype(float)
        ma, mb = all_metrics(a, w), all_metrics(b, w)
        for m in METRICS:
            draws[m][k] = mb[m] - ma[m]
    q = (1 - level) / 2 * 100
    rows = []
    for m in METRICS:
        sign = -1.0 if m.startswith("rmse") else 1.0        # positive = b better, for every metric
        d = sign * (est_b[m] - est_a[m])
        lo, hi = np.nanpercentile(sign * draws[m], [q, 100 - q])
        lo, hi = float(min(lo, hi)), float(max(lo, hi))
        different = bool(lo > 0 or hi < 0)
        equivalent = bool(lo > -margin and hi < margin)
        if different and not equivalent:
            verdict = "b better" if lo > 0 else "a better"
        elif different:
            verdict = ("b better" if lo > 0 else "a better") + ", within margin"
        else:
            verdict = "equivalent" if equivalent else "inconclusive"
        rows.append(dict(metric=m, a=est_a[m], b=est_b[m], b_better_by=d, lo=lo, hi=hi, different=different,
                         equivalent=equivalent, verdict=verdict, n_blocks=int(labels.size)))
    return pd.DataFrame(rows)


def compare(cfg, product_a, product_b, region="all", subset="R1", years=None, by_year=True):
    """Compare product b with product a. Returns a table with one row per year (and 'all') and metric."""
    meta_a, meta_b = product_meta(cfg, product_a), product_meta(cfg, product_b)
    regions = meta_b.get("regions") or meta_a.get("regions")
    da = region_filter(load_confusion(cfg, product_a, subset), regions, region)
    db = region_filter(load_confusion(cfg, product_b, subset), regions, region)
    common = sorted(set(da["year"]) & set(db["year"]))
    if years is not None:
        common = [y for y in common if y in set(years)]
    if not common:
        raise RuntimeError(f"{product_a} and {product_b} have no year in common")
    units = sorted(set(da["unit"]) | set(db["unit"]))
    a, b = to_array(da, units, common), to_array(db, units, common)
    groups = [str(u)[:10] for u in units]
    c, bs = cfg["compare"], cfg["bootstrap"]
    kw = dict(n_boot=int(bs["n"]), seed=int(bs["seed"]), level=float(c["level"]), margin=float(c["margin"]))
    out = [paired(a, b, groups, **kw).assign(year="all")]
    unseen = [i for i, y in enumerate(common) if y in unseen_years(common, meta_a, meta_b)]
    if unseen:
        out.append(paired(a[unseen], b[unseen], groups, **kw).assign(year="unseen"))
    if by_year and len(common) > 1:
        for i, y in enumerate(common):
            keep = (a[i].sum((1, 2)) + b[i].sum((1, 2))) > 0
            g = [groups[j] for j in np.flatnonzero(keep)]
            out.append(paired(a[i:i + 1, keep], b[i:i + 1, keep], g, **kw).assign(year=str(y)))
    t = pd.concat(out, ignore_index=True)
    t.insert(0, "region", region)
    t = t.rename(columns={"a": "value_a", "b": "value_b"})
    t.insert(0, "product_b", product_b)
    t.insert(0, "product_a", product_a)
    return t[["product_a", "product_b", "region", "year", "metric", "value_a", "value_b", "b_better_by", "lo", "hi",
              "different", "equivalent", "verdict", "n_blocks"]]


def summary(cfg, products, subset="R1", regions=("all", "in", "out")):
    """Domain values of every product by year: one table that puts all products side by side."""
    rows = []
    for p in products:
        try:
            df = load_confusion(cfg, p, subset)
        except FileNotFoundError:
            continue
        meta = product_meta(cfg, p)
        for region in regions:
            if region != "all" and not meta.get("regions"):
                continue
            d = region_filter(df, meta.get("regions"), region)
            years = sorted(set(d["year"]))
            units = sorted(set(d["unit"]))
            if not years:
                continue
            a = to_array(d, units, years)
            unseen = [i for i, y in enumerate(years) if y in unseen_years(years, meta)]
            sets = [(str(y), [i]) for i, y in enumerate(years)] + [("all", list(range(len(years))))]
            if unseen:
                sets.append(("unseen", unseen))
            for name, idx in sets:
                rows.append(dict(product=p, label=meta.get("label", p), region=region, year=name,
                                 n_years=len(idx), **all_metrics(a[idx])))
    return pd.DataFrame(rows)
