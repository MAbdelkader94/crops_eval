"""Index of the 224 pixel chips of the evaluation grid.

The chips are the cells of a regular grid of 224 by 224 pixels that starts at the upper left corner of
the evaluation grid. For every chip and year the index stores what is needed to choose training data
without opening a raster again:

    chip, row, col          chip number and pixel offset of its upper left corner
    huc12, huc10, huc8      hydrologic unit that covers most of the chip
    domain                  share of the chip inside the domain
    year
    valid                   share of the chip with reflectance at the three dates
    clear                   share of the chip that is clear (no cloud, shadow, snow) at the three dates
    doy1, doy2, doy3        median day of year of the three scenes
    n1 .. n13               pixels of each class in the benchmark
    lon, lat                centre of the chip

Written to <work>/chips/chip_index.parquet by scripts/11_chip_index.py.
"""
import warnings

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

from .common import CHIP, FMASK_NODATA, FMASK_UNCLEAR, N_CLASSES, load_grid


def chip_grid(width, height, size=CHIP):
    """Offsets of the chips: table with chip, row, col."""
    rows = np.arange(0, height - size + 1, size)
    cols = np.arange(0, width - size + 1, size)
    rr, cc = np.meshgrid(rows, cols, indexing="ij")
    return pd.DataFrame({"chip": np.arange(rr.size), "row": rr.ravel(), "col": cc.ravel()})


def _blocks(a, size):
    """(size, n * size) strip -> (n, size * size)."""
    n = a.shape[1] // size
    return a[:, : n * size].reshape(size, n, size).transpose(1, 0, 2).reshape(n, size * size)


def _mode_nonzero(a):
    """Most frequent non-zero value of each row of a 2-D array (0 when the row has none)."""
    out = np.zeros(a.shape[0], dtype=a.dtype)
    for i, row in enumerate(a):
        row = row[row > 0]
        if row.size:
            v, c = np.unique(row, return_counts=True)
            out[i] = v[c.argmax()]
    return out


def static_table(cfg, size=CHIP):
    """Part of the index that does not depend on the year: unit and share inside the domain."""
    t, w, h, crs = load_grid(cfg)
    grid = chip_grid(w, h, size)
    meta = pd.read_csv(cfg.path("units", "huc12.csv"), dtype=str)
    code = np.array([""] * (int(meta["index"].astype(int).max()) + 1), dtype=object)
    code[meta["index"].astype(int).to_numpy()] = meta["huc12"].to_numpy()
    n_cols = (w - size) // size + 1
    unit, share = [], []
    with rasterio.open(cfg.path("units", "huc12.tif")) as U:
        for r in range(0, h - size + 1, size):
            b = _blocks(U.read(1, window=Window(0, r, n_cols * size, size)), size)
            unit.append(_mode_nonzero(b))
            share.append((b > 0).mean(1))
    unit = np.concatenate(unit)
    grid["huc12"] = code[unit]
    grid.loc[unit == 0, "huc12"] = None
    grid["huc10"] = grid["huc12"].str[:10]
    grid["huc8"] = grid["huc12"].str[:8]
    grid["domain"] = np.concatenate(share).astype(np.float32)
    # centre of the chip in geographic coordinates, for models that take the location
    from rasterio.warp import transform as warp
    x = t.c + (grid["col"].to_numpy() + size / 2) * t.a
    y = t.f + (grid["row"].to_numpy() + size / 2) * t.e
    lon, lat = warp(crs, "EPSG:4326", list(x), list(y))
    grid["lon"], grid["lat"] = np.round(lon, 5), np.round(lat, 5)
    return grid


def year_table(cfg, year, grid, size=CHIP):
    """Part of the index of one year: labels and, when the HLS layers exist, validity, clearness and dates.

    grid is the table of the chips to keep (chip, ...). The rasters are read for every chip of the
    evaluation grid, row by row, and the chip number is the position in that order. So the numbers of the
    chips of the table are taken by their chip number: the table can hold fewer chips than the grid.
    """
    t, w, h, crs = load_grid(cfg)
    n_cols = (w - size) // size + 1
    ref_p, obs_p = cfg.path("ref", f"cdl13_{year}.tif"), cfg.path("hls", f"obs_{year}.tif")
    if not ref_p.exists():
        print(f"   {year}: {ref_p.name} missing, year skipped")
        return None
    counts, valid, clear, doys = [], [], [], []
    R = rasterio.open(ref_p)
    O = rasterio.open(obs_p) if obs_p.exists() else None
    if O is None:
        print(f"   {year}: {obs_p.name} missing, the chips of this year cannot be used for training yet")
    offsets = (np.arange(n_cols) * (N_CLASSES + 1))[:, None]
    for r in range(0, h - size + 1, size):
        win = Window(0, r, n_cols * size, size)
        lab = _blocks(R.read(1, window=win), size).astype(np.int64)
        counts.append(np.bincount((lab + offsets).ravel(), minlength=n_cols * (N_CLASSES + 1))
                      .reshape(n_cols, N_CLASSES + 1)[:, 1:])
        if O is not None:
            o = O.read(window=win)                       # doy1..3, fmask1..3
            doy = np.stack([_blocks(o[k], size) for k in range(3)])
            fm = np.stack([_blocks(o[3 + k], size) for k in range(3)])
            ok = (doy > 0).all(0)
            cl = ok & (((fm & FMASK_UNCLEAR) == 0) & (fm != FMASK_NODATA)).all(0)
            valid.append(ok.mean(1))
            clear.append(cl.mean(1))
            d = np.where(doy > 0, doy, np.nan).astype(np.float32)
            with warnings.catch_warnings():              # chips without any observation give NaN
                warnings.simplefilter("ignore", RuntimeWarning)
                doys.append(np.nanmedian(d, axis=2).T)
    R.close()
    out = grid[["chip"]].copy()
    keep = out["chip"].to_numpy()
    out["year"] = year
    c = np.concatenate(counts)[keep]
    for k in range(N_CLASSES):
        out[f"n{k + 1}"] = c[:, k].astype(np.int32)
    if O is not None:
        O.close()
        out["valid"] = np.concatenate(valid)[keep].astype(np.float32)
        out["clear"] = np.concatenate(clear)[keep].astype(np.float32)
        d = np.concatenate(doys)[keep]
        for k in range(3):
            out[f"doy{k + 1}"] = d[:, k].astype(np.float32)
    else:
        out["valid"] = np.nan
        out["clear"] = np.nan
        for k in range(3):
            out[f"doy{k + 1}"] = np.nan
    return out


def build_index(cfg, years, size=CHIP):
    """Build or update <work>/chips/chip_index.parquet for the given years."""
    out_p = cfg.path("chips", "chip_index.parquet", mkdir=True)
    grid = static_table(cfg, size)
    grid = grid[grid["domain"] > 0].reset_index(drop=True)
    parts = [yt for yt in (year_table(cfg, y, grid, size) for y in years) if yt is not None]
    if not parts:
        raise RuntimeError("no year could be indexed")
    new = pd.concat(parts, ignore_index=True).merge(grid, on="chip", how="left")
    if out_p.exists():
        old = pd.read_parquet(out_p)
        new = pd.concat([old[~old["year"].isin(new["year"].unique())], new], ignore_index=True)
    new = new.sort_values(["year", "chip"]).reset_index(drop=True)
    new.to_parquet(out_p, index=False)
    return new


def load_index(cfg):
    p = cfg.path("chips", "chip_index.parquet")
    if not p.exists():
        raise FileNotFoundError(f"{p} not found. Run scripts/11_chip_index.py")
    return pd.read_parquet(p)


def summary(index, cfg):
    """Number of chips that can be used for training, by year."""
    c = cfg["chips"]
    ok = (index["valid"] >= c["min_valid"]) & (index["domain"] >= c["min_domain"])
    t = index.assign(usable=ok).groupby("year").agg(chips=("chip", "size"), usable=("usable", "sum"),
                                                    mean_valid=("valid", "mean"), mean_clear=("clear", "mean"))
    return t.reset_index()
