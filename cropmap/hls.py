"""HLS S30 scenes of the three seasonal windows on the evaluation grid.

For each year one stack of 18 bands (three dates by six bands, date after date) is built for the
whole domain, on the grid of the benchmark, together with the observation layers that the paper
needs: the day of year and the Fmask flags of the scene behind every pixel.

    <work>/hls/picks_<year>.json     scenes found for each window and tile, in order of preference
    <work>/hls/stack_<year>.tif      int16, 18 bands, reflectance x 10000, no data -9999
    <work>/hls/obs_<year>.tif        int16, 6 bands: day of year of the three dates (0 = no data)
                                     and Fmask of the three dates (255 = no data)
    <work>/hls/scenes_<year>.csv     scenes that were used, with cloud cover and pixels contributed

Scene selection follows Section 3.1 of the manuscript: in each window and tile, the granule with the
lowest cloud cover among those that fill the tile, and granules of other dates only where the first
one has no data. A pixel is written once: later granules never replace an earlier, better one.

The work is done tile by tile in files on disk that are mapped to memory, so that it needs little
memory, can be stopped at any time and continues where it stopped. Downloaded granules are deleted
after use unless hls.keep_raw is set.
"""
import os
import re
import shutil
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from .common import FMASK_NODATA, S30_BANDS, load_grid, read_json, write_json


# ------------------------------------------------------------------ domain mask
def domain_mask(cfg):
    """uint8 raster, 1 inside the domain plus a buffer. Written to <work>/units/domain_mask.tif on first use."""
    import rasterio
    from hlseval.grid import merged, read_polygons
    from rasterio import features
    p = cfg.path("units", "domain_mask.tif", mkdir=True)
    t, w, h, crs = load_grid(cfg)
    if p.exists():
        with rasterio.open(p) as src:
            return src.read(1).astype(bool)
    geom = merged(read_polygons(Path(cfg["paths"]["data"]) / "domain_huc8_iowa.geojson", crs))
    geom = geom.buffer(float(cfg["hls"]["domain_buffer_m"]))
    arr = features.rasterize([(geom, 1)], out_shape=(h, w), transform=t, fill=0, dtype="uint8")
    prof = dict(driver="GTiff", height=h, width=w, count=1, dtype="uint8", crs=crs, transform=t, nodata=0,
                compress="deflate", tiled=True, blockxsize=512, blockysize=512)
    # the years run as separate jobs at the same time: each writes its own file and puts it in place in one
    # step, so that no job ever reads half a file
    tmp = p.with_name(f"{p.stem}.{os.getpid()}.part.tif")
    with rasterio.open(tmp, "w", **prof) as dst:
        dst.write(arr, 1)
    os.replace(tmp, p)
    return arr.astype(bool)


def domain_bbox(cfg, pad=0.05):
    import geopandas as gpd
    dom = gpd.read_file(Path(cfg["paths"]["data"]) / "domain_huc8_iowa.geojson").to_crs("EPSG:4326")
    xmin, ymin, xmax, ymax = dom.total_bounds
    return (xmin - pad, ymin - pad, xmax + pad, ymax + pad)


# ------------------------------------------------------------------ scene search
def parse_granule_name(name):
    """'HLS.S30.T15TVG.2025128T170901.v2.0' -> ('T15TVG', 2025, 128)."""
    m = re.search(r"HLS\.[SL]30\.(T\w{5})\.(\d{4})(\d{3})T", name)
    return (m.group(1), int(m.group(2)), int(m.group(3))) if m else (None, None, None)


def _attr(g, name, default):
    try:
        for a in g["umm"].get("AdditionalAttributes", []):
            if a.get("Name") == name:
                return float(a["Values"][0])
    except Exception:  # noqa: BLE001
        pass
    return default


def _footprint(g):
    """Polygon of the data of a granule in geographic coordinates, or None."""
    try:
        from shapely.geometry import Polygon
        polys = g["umm"]["SpatialExtent"]["HorizontalSpatialDomain"]["Geometry"]["GPolygons"]
        pts = polys[0]["Boundary"]["Points"]
        return Polygon([(p["Longitude"], p["Latitude"]) for p in pts])
    except Exception:  # noqa: BLE001
        return None


def rank_candidates(cands, cloud_pref=30.0, min_coverage=90.0, max_fill=2):
    """Order the granules of one tile and window: the scene to use first, then scenes that fill its gaps.

    cands  list of dictionaries with cloud, coverage and doy
    First: lowest cloud cover among the granules that fill the tile (coverage >= min_coverage), with
    preference for those at or below cloud_pref. Without such a granule: the largest coverage.
    Fill: granules of other dates, lowest cloud cover first, only when the first one does not fill the tile.
    """
    if not cands:
        return []
    full = [c for c in cands if c["coverage"] >= min_coverage]
    if full:
        ok = [c for c in full if c["cloud"] <= cloud_pref]
        first = min(ok or full, key=lambda c: (c["cloud"], c["doy"]))
    else:
        first = max(cands, key=lambda c: (c["coverage"], -c["cloud"]))
    out = [dict(first, role="first")]
    if first["coverage"] < min_coverage:
        rest = [c for c in cands if c["doy"] != first["doy"] and c["coverage"] >= 30]
        ok = [c for c in rest if c["cloud"] <= cloud_pref]
        for c in sorted(ok or rest, key=lambda c: (c["cloud"], -c["coverage"]))[:max_fill]:
            out.append(dict(c, role="fill"))
    return out


def search_year(cfg, year):
    """Find the scenes of one year. Returns and stores the picks: one {tile: [granules]} per window."""
    import earthaccess
    from hlseval.grid import merged, read_polygons
    h = cfg["hls"]
    out_p = cfg.path("hls", f"picks_{year}.json", mkdir=True)
    if out_p.exists():
        return read_json(out_p)
    geom = merged(read_polygons(Path(cfg["paths"]["data"]) / "domain_huc8_iowa.geojson", "EPSG:4326"))
    geom = geom.buffer(0.05)
    bbox = domain_bbox(cfg)
    picks = []
    for wi, (a, b) in enumerate(h["windows"]):
        res = earthaccess.search_data(short_name=h["short_name"], version=str(h["version"]), bounding_box=bbox,
                                      temporal=(f"{year}-{a}", f"{year}-{b}"), count=-1)
        by_tile = defaultdict(list)
        for g in res:
            name = g["umm"].get("GranuleUR", "")
            tile, _, doy = parse_granule_name(name)
            if not tile:
                continue
            fp = _footprint(g)
            if fp is not None and not fp.intersects(geom):
                continue
            links = [u for u in g.data_links() if any(u.endswith(f".{x}.tif") for x in S30_BANDS + ["Fmask"])]
            by_tile[tile].append(dict(name=name, tile=tile, doy=doy, cloud=_attr(g, "CLOUD_COVERAGE", 101.0),
                                      coverage=_attr(g, "SPATIAL_COVERAGE", 100.0), links=links))
        sel = {t: rank_candidates(c, h["cloud_pref"], h["min_coverage"], h["max_fill"]) for t, c in sorted(by_tile.items())}
        n_cloudy = sum(1 for v in sel.values() if v and v[0]["cloud"] > h["cloud_pref"])
        print(f"   {year} window {wi + 1} ({a} to {b}): {len(res)} granules, {len(sel)} tiles, "
              f"{n_cloudy} tiles above {h['cloud_pref']}% cloud")
        picks.append(sel)
    write_json(out_p, picks)
    return picks


# ------------------------------------------------------------------ download
def download_verify(links, raw, tries=3):
    """Download band files and check their size and signature. Incomplete files are continued."""
    import earthaccess
    raw.mkdir(parents=True, exist_ok=True)
    todo = [u for u in links if not (raw / u.split("/")[-1]).exists()]
    if todo:
        earthaccess.download(todo, str(raw))
    sess = earthaccess.get_requests_https_session()
    for _ in range(tries):
        bad = []
        for u in links:
            f = raw / u.split("/")[-1]
            try:
                remote = int(sess.head(u, allow_redirects=True, timeout=60).headers.get("Content-Length", -1))
            except Exception:  # noqa: BLE001
                remote = -1
            sig = f.exists() and open(f, "rb").read(2) in (b"II", b"MM")
            if not sig or (remote > 0 and f.stat().st_size != remote):
                bad.append((u, f, sig))
        if not bad:
            return
        for u, f, sig in bad:
            start = f.stat().st_size if (f.exists() and sig) else 0
            r = sess.get(u, headers={"Range": f"bytes={start}-"} if start else {}, stream=True, timeout=300)
            with open(f, "ab" if (start and r.status_code == 206) else "wb") as fh:
                for chunk in r.iter_content(1 << 22):
                    fh.write(chunk)
    raise RuntimeError("downloads incomplete after retries")


# ------------------------------------------------------------------ stacking
class Scratch:
    """Arrays of one year on disk, mapped to memory: stack (18, H, W), doy (3, H, W), fmask (3, H, W)."""

    def __init__(self, folder, height, width, n_dates=3, n_bands=6):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.progress_file = self.folder / "progress.json"
        # the progress file is written after the arrays, so arrays without it are from a start that failed
        fresh = not self.progress_file.exists()
        self.stack = self._array("stack.npy", "int16", (n_dates * n_bands, height, width), fresh)
        self.doy = self._array("doy.npy", "int16", (n_dates, height, width), fresh)
        self.fmask = self._array("fmask.npy", "uint8", (n_dates, height, width), fresh)
        self.progress = read_json(self.progress_file, {"done": [], "scenes": []})
        if fresh:
            write_json(self.progress_file, self.progress)

    def _array(self, name, dtype, shape, fresh):
        """Array on disk, filled with zeros when new (a new file takes no space until it is written)."""
        p = self.folder / name
        if fresh or not p.exists():
            return np.lib.format.open_memmap(p, mode="w+", dtype=dtype, shape=shape)
        a = np.load(p, mmap_mode="r+")
        if a.shape != shape:
            raise RuntimeError(f"{p} has shape {a.shape}, expected {shape}. Delete the folder {self.folder} and start again.")
        return a

    def flush(self):
        for a in (self.stack, self.doy, self.fmask):
            a.flush()
        write_json(self.progress_file, self.progress)

    def close(self):
        self.flush()
        del self.stack, self.doy, self.fmask


def add_granule(files, fmask_file, wi, doy, scratch, mask, grid, nodata=-9999):
    """Write the pixels of one granule that are still empty. Returns the number of pixels written.

    files       six band files of the granule, in the order of the stack
    wi          index of the seasonal window (0, 1, 2)
    scratch     object with arrays stack, doy, fmask
    mask        boolean array, True where pixels are stored (domain plus buffer)
    grid        (transform, width, height, crs) of the evaluation grid
    """
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.warp import reproject, transform_bounds
    from rasterio.windows import Window, from_bounds
    t, w, h, crs = grid
    with rasterio.open(fmask_file) as src:
        b = transform_bounds(src.crs, crs, *src.bounds, densify_pts=21)
        win = from_bounds(*b, transform=t).round_offsets().round_lengths()
        c0, r0 = max(int(win.col_off) - 1, 0), max(int(win.row_off) - 1, 0)
        c1, r1 = min(int(win.col_off + win.width) + 1, w), min(int(win.row_off + win.height) + 1, h)
        if c1 <= c0 or r1 <= r0:
            return 0
        win = Window(c0, r0, c1 - c0, r1 - r0)
        wt = rasterio.windows.transform(win, t)
        sl = (slice(r0, r1), slice(c0, c1))
        todo = mask[sl] & (scratch.doy[wi][sl] == 0)
        if not todo.any():
            return 0
        fm = np.full((r1 - r0, c1 - c0), FMASK_NODATA, dtype="uint8")
        reproject(rasterio.band(src, 1), fm, dst_transform=wt, dst_crs=crs, src_nodata=FMASK_NODATA,
                  dst_nodata=FMASK_NODATA, resampling=Resampling.nearest)
    todo &= fm != FMASK_NODATA
    if not todo.any():
        return 0
    bands = []
    for f in files:
        arr = np.full(fm.shape, nodata, dtype="int16")
        with rasterio.open(f) as src:
            reproject(rasterio.band(src, 1), arr, dst_transform=wt, dst_crs=crs, src_nodata=nodata,
                      dst_nodata=nodata, resampling=Resampling.bilinear)
        todo &= arr != nodata
        bands.append(arr)
    n = int(todo.sum())
    if n == 0:
        return 0
    for k, arr in enumerate(bands):
        view = scratch.stack[wi * len(files) + k][sl]
        view[todo] = arr[todo]
    scratch.fmask[wi][sl][todo] = fm[todo]
    scratch.doy[wi][sl][todo] = doy
    return n


def finalize(cfg, year, scratch, grid, block=2048):
    """Write the compressed GeoTIFF files of one year from the scratch arrays."""
    import rasterio
    from rasterio.windows import Window
    t, w, h, crs = grid
    nodata = int(cfg["hls"]["nodata"])
    nb = scratch.stack.shape[0]
    nd = scratch.doy.shape[0]
    base = dict(driver="GTiff", height=h, width=w, crs=crs, transform=t, tiled=True, blockxsize=256, blockysize=256,
                compress="deflate", predictor=2, interleave="pixel", BIGTIFF="YES")
    stack_p, obs_p = cfg.path("hls", f"stack_{year}.tif"), cfg.path("hls", f"obs_{year}.tif")
    tmp_s, tmp_o = stack_p.with_suffix(".part.tif"), obs_p.with_suffix(".part.tif")
    with rasterio.open(tmp_s, "w", count=nb, dtype="int16", nodata=nodata, **base) as S, \
            rasterio.open(tmp_o, "w", count=2 * nd, dtype="int16", **base) as O:
        for r in range(0, h, block):
            for c in range(0, w, block):
                hh, ww = min(block, h - r), min(block, w - c)
                sl = (slice(r, r + hh), slice(c, c + ww))
                doy = np.asarray(scratch.doy[(slice(None),) + sl])
                if not doy.any():
                    continue                              # empty blocks are left as no data
                st = np.asarray(scratch.stack[(slice(None),) + sl]).copy()
                per_band = nb // nd
                for k in range(nd):
                    st[k * per_band:(k + 1) * per_band][:, doy[k] == 0] = nodata
                fm = np.asarray(scratch.fmask[(slice(None),) + sl]).astype("int16")
                fm[doy == 0] = FMASK_NODATA
                win = Window(c, r, ww, hh)
                S.write(st, window=win)
                O.write(np.concatenate([doy, fm]), window=win)
    tmp_s.replace(stack_p)
    tmp_o.replace(obs_p)
    import pandas as pd
    pd.DataFrame(scratch.progress["scenes"]).to_csv(cfg.path("hls", f"scenes_{year}.csv"), index=False)


def _login_reason(err):
    """One line about a failed login, without the user name and the password."""
    import earthaccess
    parts = err.args[0] if (err.args and isinstance(err.args[0], (tuple, list))) else err.args
    text = " ".join(" ".join(str(x) for x in parts).split()) or "no message"
    auth = getattr(earthaccess, "_auth", None)
    hide = [getattr(auth, "username", None), getattr(auth, "password", None)]
    hide += [os.environ.get(k) for k in ("EARTHDATA_USERNAME", "EARTHDATA_PASSWORD", "EARTHDATA_TOKEN")]
    for word in hide:
        if word:
            text = text.replace(str(word), "***")
    return f"{type(err).__name__}: {text[:300]}"


def earthdata_login(tries=4, wait=20):
    """Log in to NASA Earthdata with the file ~/.netrc (or the variables EARTHDATA_USERNAME and EARTHDATA_PASSWORD).

    The default of the library would ask for the user name at the keyboard when it finds neither. Inside a
    batch job there is no keyboard, so the reason is said in one sentence instead. A login fails for one of
    three reasons, and the sentence says which:
      not set up     no file, no line for urs.earthdata.nasa.gov, no variables. Said at once
      no answer      the server was not reached or was too slow (the library waits 10 s), or it answered
                     with an error of its own. Tried again, tries times, with a longer wait each time
      refused        the server does not accept the user name or the password. Not tried again: repeated
                     wrong logins can lock the account
    """
    import random

    import earthaccess
    from earthaccess.exceptions import LoginAttemptFailure, LoginStrategyUnavailable
    places = {"netrc": "the file ~/.netrc", "environment": "the variables EARTHDATA_USERNAME and EARTHDATA_PASSWORD"}
    for k in range(tries):
        why, again = {}, False
        for strategy in places:
            try:
                if earthaccess.login(strategy=strategy).authenticated:
                    if k:
                        print(f"   Earthdata login: accepted at try {k + 1}", flush=True)
                    return
                why[strategy] = "the library gave no login and no reason"
            except LoginStrategyUnavailable as err:
                why[strategy] = "not set" if strategy == "environment" else f"not set up ({_login_reason(err)})"
            except LoginAttemptFailure as err:
                reason = _login_reason(err)
                if any(word in reason.lower() for word in ("credential", "password", "locked")):
                    why[strategy] = f"the server refused the user name or the password ({reason})"
                    break                                 # the other way of logging in is not tried either
                why[strategy], again = f"no answer from the Earthdata server, it sent an error ({reason})", True
            except Exception as err:  # noqa: BLE001  time out, no connection, no name service
                why[strategy], again = f"no answer from the Earthdata server ({_login_reason(err)})", True
        if not again or k + 1 == tries:
            break
        pause = wait * (k + 1) + random.uniform(0, wait)  # jobs that start together do not come back together
        print(f"   Earthdata login: try {k + 1} of {tries} failed, next try in {pause:.0f} s. "
              + " | ".join(f"{places[s]}: {w}" for s, w in why.items()), flush=True)
        time.sleep(pause)
    n = f"after {k + 1} tries" if again else "(not tried again)"
    advice = ("The server did not answer: submit the job again later." if again
              else "See argon/README.md, section 3.1.")
    raise RuntimeError(f"no Earthdata login {n}. " + ". ".join(f"With {places[s]}: {w}" for s, w in why.items())
                       + f". {advice}")


def build_year(cfg, year, max_hours=0, tiles=None):
    """Search, download and stack the scenes of one year. Returns True when the year is complete."""
    import earthaccess
    h = cfg["hls"]
    stack_p = cfg.path("hls", f"stack_{year}.tif", mkdir=True)
    if stack_p.exists() and cfg.path("hls", f"obs_{year}.tif").exists():
        print(f"   {year}: stack exists")
        return True
    t0 = time.time()
    earthdata_login()
    grid = load_grid(cfg)
    mask = domain_mask(cfg)
    picks = search_year(cfg, year)
    scratch = Scratch(cfg.path("hls", f"scratch_{year}"), grid[2], grid[1], n_dates=len(h["windows"]),
                      n_bands=len(h["bands"]))
    raw = cfg.path("hls_raw", str(year))
    done = set(scratch.progress["done"])
    todo = [(wi, tile) for wi, sel in enumerate(picks) for tile in sel if (tiles is None or tile in tiles)]
    for k, (wi, tile) in enumerate(todo):
        key = f"{wi}:{tile}"
        if key in done:
            continue
        if max_hours and (time.time() - t0) / 3600 > max_hours:
            scratch.close()
            print(f"   {year}: time budget reached after {k} of {len(todo)} tile windows. Run again to continue.")
            return False
        for g in picks[wi][tile]:
            files = {u.split(".")[-2]: raw / u.split("/")[-1] for u in g["links"]}
            missing = [b for b in list(h["bands"]) + ["Fmask"] if b not in files]
            if missing:
                print(f"   {g['name']}: no link for {missing}, granule skipped")
                continue
            download_verify(g["links"], raw)
            n = add_granule([files[b] for b in h["bands"]], files["Fmask"], wi, g["doy"], scratch, mask, grid,
                            nodata=int(h["nodata"]))
            scratch.progress["scenes"].append(dict(year=year, window=wi + 1, tile=tile, granule=g["name"],
                                                   doy=g["doy"], cloud=g["cloud"], coverage=g["coverage"],
                                                   role=g["role"], pixels=n))
            if not h.get("keep_raw"):
                for f in files.values():
                    f.unlink(missing_ok=True)
        scratch.progress["done"].append(key)
        done.add(key)
        scratch.flush()
        print(f"   {year}: window {wi + 1} tile {tile} done ({k + 1} of {len(todo)})", flush=True)
    if tiles is not None:
        scratch.close()
        return False                                     # a subset of tiles never completes a year
    print(f"   {year}: writing the stack")
    finalize(cfg, year, scratch, grid, cfg["grid"]["block"])
    scratch.close()
    shutil.rmtree(cfg.path("hls", f"scratch_{year}"), ignore_errors=True)
    if not h.get("keep_raw"):
        shutil.rmtree(raw, ignore_errors=True)
    return True


# ------------------------------------------------------------------ predictors for step 8
def observation_predictors(cfg, years):
    """Observation variables by HUC12 unit and year, for scripts/08_drivers.py.

    Columns: huc12, year, obs_doy1, obs_doy2, obs_doy3 (median day of year of the three scenes),
    obs_gap12, obs_gap23 (days between them), obs_ndates (different dates inside the unit) and
    obs_clear (share of pixels that are clear at the three dates).
    """
    import pandas as pd
    import rasterio
    from rasterio.windows import Window
    from .common import FMASK_UNCLEAR
    meta = pd.read_csv(cfg.path("units", "huc12.csv"), dtype=str)
    n_units = int(meta["index"].astype(int).max())
    code = np.array([""] * (n_units + 1), dtype=object)
    code[meta["index"].astype(int).to_numpy()] = meta["huc12"].to_numpy()
    block, nd = int(cfg["grid"]["block"]), 367
    rows = []
    for y in years:
        p = cfg.path("hls", f"obs_{y}.tif")
        if not p.exists():
            continue
        hist = np.zeros((3, n_units + 1, nd), dtype=np.int64)     # pixels by date, unit and day of year
        n_ok = np.zeros(n_units + 1, dtype=np.int64)
        n_clear = np.zeros(n_units + 1, dtype=np.int64)
        with rasterio.open(p) as O, rasterio.open(cfg.path("units", "huc12.tif")) as U:
            for r in range(0, O.height, block):
                for c in range(0, O.width, block):
                    win = Window(c, r, min(block, O.width - c), min(block, O.height - r))
                    unit = U.read(1, window=win)
                    if not unit.any():
                        continue
                    o = O.read(window=win)
                    ok = (unit > 0) & (o[:3] > 0).all(0)
                    if not ok.any():
                        continue
                    clear = ok & (((o[3:] & FMASK_UNCLEAR) == 0) & (o[3:] != FMASK_NODATA)).all(0)
                    u = unit[ok].astype(np.int64)
                    n_ok += np.bincount(u, minlength=n_units + 1)
                    n_clear += np.bincount(unit[clear].astype(np.int64), minlength=n_units + 1)
                    for k in range(3):
                        d = np.clip(o[k][ok].astype(np.int64), 0, nd - 1)
                        hist[k] += np.bincount(u * nd + d, minlength=(n_units + 1) * nd).reshape(n_units + 1, nd)
        t = pd.DataFrame({"huc12": code, "year": y, "n": n_ok})
        for k in range(3):
            cum = hist[k].cumsum(1)
            half = (cum[:, -1:] + 1) // 2
            t[f"obs_doy{k + 1}"] = (cum >= np.maximum(half, 1)).argmax(1)       # median day of year
        t["obs_ndates"] = sum((hist[k] > 0).sum(1) for k in range(3))
        t["obs_gap12"] = t.obs_doy2 - t.obs_doy1
        t["obs_gap23"] = t.obs_doy3 - t.obs_doy2
        t["obs_clear"] = n_clear / np.maximum(n_ok, 1)
        rows.append(t[t.n > 0].drop(columns="n"))
    if not rows:
        return None
    out = pd.concat(rows, ignore_index=True)
    d = cfg.path("inputs", "predictors", mkdir=True)
    d.mkdir(parents=True, exist_ok=True)
    out.to_csv(d / "observations.csv", index=False)
    return out
