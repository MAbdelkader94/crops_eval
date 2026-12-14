"""Raster helpers: evaluation grid, windowed reading and accumulation of confusion matrices."""
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window

K = 14  # 13 classes + no data (0)


# ------------------------------------------------------------------ grid
def snapped_grid(bounds, res, origin=(0.0, 0.0)):
    """Grid that covers bounds (xmin, ymin, xmax, ymax) with pixel edges on origin + i * res."""
    xmin, ymin, xmax, ymax = bounds
    ox, oy = origin
    x0 = ox + np.floor((xmin - ox) / res) * res
    y1 = oy + np.ceil((ymax - oy) / res) * res
    w = int(np.ceil((xmax - x0) / res))
    h = int(np.ceil((y1 - ymin) / res))
    return from_origin(x0, y1, res, res), w, h


def write_profile(transform, width, height, crs="EPSG:5070", dtype="uint8", nodata=0, block=512):
    return dict(driver="GTiff", height=height, width=width, count=1, dtype=dtype, crs=crs, transform=transform,
                nodata=nodata, compress="deflate", predictor=1, tiled=True, blockxsize=block, blockysize=block,
                BIGTIFF="IF_SAFER")


# ------------------------------------------------------------------ polygons
def _areas_only(geom):
    """The parts of a repaired geometry that have an area. The repair can leave lines of zero width."""
    import shapely
    if geom.geom_type in ("Polygon", "MultiPolygon"):
        return geom
    parts = [p for p in shapely.get_parts(geom) if p.geom_type in ("Polygon", "MultiPolygon")]
    return shapely.union_all(parts)


def read_polygons(path, crs=None):
    """Read a file of polygons, on crs when given, and repair the outlines that cross themselves.

    The web services of step 0 round the coordinates. A rounded outline can touch or cross itself. Such
    a polygon can be drawn on the grid, but merging or intersecting it stops with a TopologyException.
    The repair keeps the area of the polygon. It says how many outlines it repaired.
    """
    import geopandas as gpd
    import shapely
    g = gpd.read_file(path)
    if crs is not None:
        g = g.to_crs(crs)
    bad = ~g.geometry.is_valid.to_numpy()
    if bad.any():
        geoms = [_areas_only(shapely.make_valid(x)) if b else x for x, b in zip(g.geometry, bad)]
        g = g.set_geometry(gpd.GeoSeries(geoms, index=g.index, crs=g.crs))
        print(f"   {Path(path).name}: {int(bad.sum())} of {len(g)} outlines crossed themselves, repaired")
    return g


def merged(gdf):
    """One geometry that covers all polygons of the table."""
    return gdf.geometry.union_all() if hasattr(gdf.geometry, "union_all") else gdf.unary_union


def windows(width, height, block):
    for r in range(0, height, block):
        for c in range(0, width, block):
            yield Window(c, r, min(block, width - c), min(block, height - r))


def open_on_grid(path, ref_profile, resampling=Resampling.nearest):
    """Open a raster so that it reads on the evaluation grid (reprojected or shifted when needed)."""
    src = rasterio.open(path)
    same = (src.crs == rasterio.crs.CRS.from_user_input(ref_profile["crs"]) and src.transform.almost_equals(ref_profile["transform"])
            and src.width == ref_profile["width"] and src.height == ref_profile["height"])
    if same:
        return src
    return WarpedVRT(src, crs=ref_profile["crs"], transform=ref_profile["transform"], width=ref_profile["width"],
                     height=ref_profile["height"], resampling=resampling, nodata=src.nodata if src.nodata is not None else 0)


def alignment_report(path, ref_profile):
    """Offset in pixels between the grid of a raster and the evaluation grid (0 when aligned)."""
    with rasterio.open(path) as src:
        t, r = src.transform, ref_profile["transform"]
        return dict(file=str(path), crs=str(src.crs), res=(t.a, -t.e),
                    dx_px=((t.c - r.c) / r.a) % 1.0, dy_px=((r.f - t.f) / -r.e) % 1.0)


# ------------------------------------------------------------------ class conversion
def crosswalk_lut(csv_path, n=256):
    """Lookup table CDL code -> class 1..13 from data/cdl_to_prithvi13.csv. Unknown codes go to 13, code 0 to 0."""
    df = pd.read_csv(csv_path)
    lut = np.full(n, 13, dtype=np.uint8)
    lut[0] = 0
    for code, new in zip(df["cdl_code"], df["class13"]):
        lut[int(code)] = int(new)
    return lut


def majority_3x3(a10, lut, n_classes=13):
    """Aggregate a 10 m class raster to 30 m. Returns (class with the largest share, share in percent).

    a10 has a height and width that are multiples of 3. Classes are converted with lut first.
    """
    c = lut[a10]
    h, w = c.shape[0] // 3, c.shape[1] // 3
    c = c[: h * 3, : w * 3].reshape(h, 3, w, 3).transpose(0, 2, 1, 3).reshape(h, w, 9)
    counts = np.zeros((h, w, n_classes + 1), dtype=np.uint8)
    for k in range(9):
        np.add.at(counts, (np.arange(h)[:, None], np.arange(w)[None, :], c[:, :, k]), 1)
    counts[:, :, 0] = 0
    best = counts.argmax(2).astype(np.uint8)
    share = (counts.max(2).astype(np.float32) / 9.0 * 100.0).round().astype(np.uint8)
    return best, share


# ------------------------------------------------------------------ confusion accumulation
def accumulate(pred, ref, unit, n_units, out=None, mask=None):
    """Add the pixels of one window to the confusion matrices of the units.

    pred, ref  uint8 arrays with classes 0..13 (0 = no data)
    unit       integer array with the unit index 1..n_units (0 = outside)
    out        array (n_units + 1, K, K) of int64, created when None
    mask       optional boolean array, only True pixels are counted
    """
    if out is None:
        out = np.zeros((n_units + 1, K, K), dtype=np.int64)
    ok = (pred > 0) & (ref > 0) & (unit > 0)
    if mask is not None:
        ok &= mask
    if ok.any():
        idx = unit[ok].astype(np.int64) * (K * K) + pred[ok].astype(np.int64) * K + ref[ok].astype(np.int64)
        out += np.bincount(idx, minlength=out.size).reshape(out.shape)
    return out


def to_long(cm, unit_codes, **cols):
    """Convert an array (n_units + 1, K, K) to a long table with the non-zero cells."""
    u, i, j = np.nonzero(cm)
    df = pd.DataFrame({"unit": np.asarray(unit_codes, dtype=object)[u], "pred": i.astype(np.uint8),
                       "ref": j.astype(np.uint8), "n": cm[u, i, j]})
    for k, v in cols.items():
        df[k] = v
    return df


def matrix_from_long(df, k=13):
    """13 x 13 matrix (classes 1..13) from a long table with columns pred, ref, n."""
    cm = np.zeros((k, k), dtype=np.float64)
    if len(df):
        np.add.at(cm, (df["pred"].to_numpy() - 1, df["ref"].to_numpy() - 1), df["n"].to_numpy())
    return cm


# ------------------------------------------------------------------ block fractions
def block_counts(a, classes, k):
    """Count the pixels of each class in non-overlapping k x k blocks. Returns (counts[class], valid)."""
    h, w = (a.shape[0] // k) * k, (a.shape[1] // k) * k
    a = a[:h, :w]
    valid = (a > 0).reshape(h // k, k, w // k, k).sum((1, 3))
    out = {}
    for name, codes in classes.items():
        m = np.isin(a, codes)
        out[name] = m.reshape(h // k, k, w // k, k).sum((1, 3))
    return out, valid


def find_predictions(folders, year):
    """All files named pred_<year>.tif below the given folders."""
    files = []
    for f in folders:
        files += sorted(Path(f).rglob(f"pred_{year}.tif"))
    return files
