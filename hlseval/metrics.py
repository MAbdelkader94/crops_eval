"""Agreement metrics from confusion matrices.

Convention used everywhere: rows = map (prediction), columns = reference (CDL).
A confusion matrix is a square array of pixel counts for the classes of one legend,
without the no-data class.
"""
import numpy as np
import pandas as pd


# ------------------------------------------------------------------ legends
def legend_lookup(legend, n_classes=13):
    """Return (lut, names). lut maps class codes 0..n_classes to merged codes 0..k (0 = no data)."""
    names = list(legend.keys())
    lut = np.zeros(n_classes + 1, dtype=np.uint8)
    for k, name in enumerate(names, start=1):
        for c in legend[name]:
            lut[int(c)] = k
    if (lut[1:] == 0).any():
        missing = [i for i in range(1, n_classes + 1) if lut[i] == 0]
        raise ValueError(f"legend does not cover classes {missing}")
    return lut, [str(n) for n in names]


def merge_matrix(cm13, legend):
    """Merge a 13 x 13 confusion matrix (classes 1..13) into the classes of a legend."""
    lut, names = legend_lookup(legend, cm13.shape[0])
    k = len(names)
    idx = lut[1:] - 1
    out = np.zeros((k, k), dtype=np.float64)
    np.add.at(out, (idx[:, None], idx[None, :]), cm13)
    return out, names


# ------------------------------------------------------------------ metrics
def _safe(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    out = np.full(np.broadcast(a, b).shape, np.nan)
    np.divide(a, b, out=out, where=b > 0)
    return out


def overall(cm):
    """Overall agreement, quantity disagreement and allocation disagreement (Pontius and Millones, 2011)."""
    cm = np.asarray(cm, dtype=float)
    n = cm.sum()
    if n <= 0:
        return dict(n=0.0, OA=np.nan, Q=np.nan, A=np.nan, kappa=np.nan)
    p = cm / n
    row, col, diag = p.sum(1), p.sum(0), np.diag(p)
    oa = diag.sum()
    q = 0.5 * np.abs(row - col).sum()
    a = (1.0 - oa) - q
    pe = (row * col).sum()
    kappa = (oa - pe) / (1 - pe) if pe < 1 else np.nan
    return dict(n=float(n), OA=float(oa), Q=float(q), A=float(max(a, 0.0)), kappa=float(kappa))


def by_class(cm, names):
    """User's accuracy, producer's accuracy, F1, IoU and area proportions per class."""
    cm = np.asarray(cm, dtype=float)
    n = cm.sum()
    row, col, diag = cm.sum(1), cm.sum(0), np.diag(cm)
    ua = _safe(diag, row)
    pa = _safe(diag, col)
    f1 = _safe(2 * diag, row + col)
    iou = _safe(diag, row + col - diag)
    return pd.DataFrame({
        "class": names,
        "UA": ua, "PA": pa, "F1": f1, "IoU": iou,
        "p_map": _safe(row, n), "p_ref": _safe(col, n),
    })


def summarize(cm13, legends):
    """All metrics of one 13 x 13 matrix for every legend. Returns (overall rows, class rows)."""
    o_rows, c_rows = [], []
    for lname, legend in legends.items():
        cm, names = merge_matrix(cm13, legend)
        o = overall(cm)
        o["legend"] = lname
        o_rows.append(o)
        c = by_class(cm, names)
        c.insert(0, "legend", lname)
        c_rows.append(c)
    return pd.DataFrame(o_rows), pd.concat(c_rows, ignore_index=True)


# ------------------------------------------------------------------ fractions and scale
def fraction_errors(f_map, f_ref):
    """Bias, RMSE, MAE, R2 and slope between mapped and reference fractions (in percentage points)."""
    f_map = np.asarray(f_map, dtype=float) * 100.0
    f_ref = np.asarray(f_ref, dtype=float) * 100.0
    ok = np.isfinite(f_map) & np.isfinite(f_ref)
    f_map, f_ref = f_map[ok], f_ref[ok]
    if f_map.size < 2:
        return dict(n=int(f_map.size), bias=np.nan, rmse=np.nan, mae=np.nan, r2=np.nan, slope=np.nan)
    e = f_map - f_ref
    var = f_ref.var()
    if var > 0:
        slope = np.cov(f_ref, f_map, bias=True)[0, 1] / var
        r = np.corrcoef(f_ref, f_map)[0, 1]
        r2 = r * r
    else:
        slope, r2 = np.nan, np.nan
    return dict(n=int(f_map.size), bias=float(e.mean()), rmse=float(np.sqrt((e ** 2).mean())),
                mae=float(np.abs(e).mean()), r2=float(r2), slope=float(slope))


def change_skill(d_map, d_ref):
    """Skill of the year-to-year change: correlation and signal-to-noise ratio.

    SNR = standard deviation of the reference change / RMSE of the mapped change.
    """
    d_map = np.asarray(d_map, dtype=float) * 100.0
    d_ref = np.asarray(d_ref, dtype=float) * 100.0
    ok = np.isfinite(d_map) & np.isfinite(d_ref)
    d_map, d_ref = d_map[ok], d_ref[ok]
    if d_map.size < 3:
        return dict(n=int(d_map.size), r=np.nan, snr=np.nan, rmse=np.nan, sd_ref=np.nan)
    rmse = float(np.sqrt(((d_map - d_ref) ** 2).mean()))
    sd = float(d_ref.std())
    r = float(np.corrcoef(d_map, d_ref)[0, 1]) if d_map.std() > 0 and sd > 0 else np.nan
    return dict(n=int(d_map.size), r=r, snr=(sd / rmse if rmse > 0 else np.inf), rmse=rmse, sd_ref=sd)


# ------------------------------------------------------------------ rotation
ROTATION_CLASSES = ["Continuous corn", "Corn and soybean rotation", "Corn dominated", "Soybean dominated",
                    "Rotation with other crops", "Not in row crops"]


def rotation_class(n_corn, n_soy, n_years):
    """Rotation class from the number of corn and soybean years (arrays). Codes 1..6, see ROTATION_CLASSES.

    Definitions (edit here and in Table S2 of the paper):
      1 continuous corn            corn in at least n_years - 1 years
      2 corn and soybean rotation  row crop in at least n_years - 1 years, both crops between 3/8 and 5/8 of the years
      3 corn dominated             row crop in at least n_years - 1 years, more corn than soybean
      4 soybean dominated          row crop in at least n_years - 1 years, more soybean than corn
      5 rotation with other crops  row crop in 2 to n_years - 2 years
      6 not in row crops           row crop in fewer than 2 years
    """
    n_corn = np.asarray(n_corn).astype(np.int16)
    n_soy = np.asarray(n_soy).astype(np.int16)
    n_row = n_corn + n_soy
    out = np.full(n_corn.shape, 6, dtype=np.uint8)
    out[(n_row >= 2) & (n_row < n_years - 1)] = 5
    full = n_row >= n_years - 1
    lo, hi = int(np.floor(3 * n_years / 8)), int(np.ceil(5 * n_years / 8))
    out[full & (n_corn > n_soy)] = 3
    out[full & (n_soy > n_corn)] = 4
    out[full & (n_corn >= lo) & (n_corn <= hi) & (n_soy >= lo) & (n_soy <= hi)] = 2
    out[n_corn >= n_years - 1] = 1
    return out


# ------------------------------------------------------------------ bootstrap
def block_bootstrap(cms, groups, func, n=1000, seed=0):
    """Percentile interval of func(sum of matrices) when groups are resampled with replacement.

    cms     array (m, k, k) of confusion matrices of the smallest units
    groups  array (m,) with the block label of each unit (for example its HUC10)
    func    function of a (k, k) matrix that returns a float
    """
    cms = np.asarray(cms, dtype=float)
    labels, inv = np.unique(np.asarray(groups), return_inverse=True)
    g = np.zeros((labels.size,) + cms.shape[1:])
    np.add.at(g, inv, cms)
    rng = np.random.default_rng(seed)
    vals = np.empty(n)
    for b in range(n):
        pick = rng.integers(0, labels.size, labels.size)
        vals[b] = func(g[pick].sum(0))
    return dict(estimate=float(func(g.sum(0))), lo=float(np.nanpercentile(vals, 2.5)),
                hi=float(np.nanpercentile(vals, 97.5)))
