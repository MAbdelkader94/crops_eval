"""Step 1. Prepare the benchmark: Cropland Data Layer on the evaluation grid.

For each year:
  1. download the national CDL (30 m) from NASS, and the confidence layer when one exists
  2. cut the domain window, convert the CDL codes to the 13 classes of the model
  3. for 2024 and 2025 also read the 10 m edition and compute the purity of each 30 m cell
Outputs in <work>/ref/:
  cdl13_<year>.tif        uint8, classes 1..13, 0 = no data          (benchmark)
  cdlraw_<year>.tif       uint8, original CDL codes                   (kept for checks)
  cdlconf_<year>.tif      uint8, confidence in percent, 0 = missing   (reference subset R2)
  cdlpurity_<year>.tif    uint8, share of the nine 10 m pixels that agree with the 30 m class (2024, 2025)
The first year that is processed defines the evaluation grid (<work>/ref/grid.json).

    python scripts/01_prepare_cdl.py --years 2018-2025
    python scripts/01_prepare_cdl.py --years 2023 --no-download      # zip files already in <work>/cdl_raw

The national files are large (about 2 GB per year at 30 m and more at 10 m).
"""
import argparse
import json
import sys
import time
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
import requests
from rasterio.windows import from_bounds, Window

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


def download(url, dest, tries=6, wait=60):
    """Resumable download. A server error or a broken connection is tried again, from where it stopped."""
    for k in range(1, tries + 1):
        try:
            return download_once(url, dest)
        except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as ex:
            code = getattr(getattr(ex, "response", None), "status_code", None)
            if k == tries or (code is not None and code < 500 and code != 429):
                raise
            print(f"\n   {dest.name}: {ex}. Try {k + 1} of {tries} in {wait * k} s", flush=True)
            time.sleep(wait * k)


def remote_size(url):
    """Size of the file on the server in bytes, 0 when the server does not tell."""
    plain = {"Accept-Encoding": "identity"}  # with compression some servers leave the size out
    try:
        head = requests.head(url, allow_redirects=True, timeout=60, headers=plain)
        size = int(head.headers.get("content-length", 0)) if head.ok else 0
        if not size:
            with requests.get(url, stream=True, timeout=60, headers={**plain, "Range": "bytes=0-0"}) as r:
                if r.status_code == 206 and "/" in r.headers.get("content-range", ""):
                    size = int(r.headers["content-range"].rsplit("/", 1)[1])
        return size
    except (requests.RequestException, ValueError):
        return 0


def download_once(url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    done = dest.stat().st_size if dest.exists() else 0
    total = remote_size(url)
    # A complete file must not be asked for again: the server of the CDL answers a request that starts at
    # the end of the file with "500 Internal Server Error". A zip file can only be read when it is complete.
    if done and (done == total or (not total and zipfile.is_zipfile(dest))):
        print("   already downloaded", dest.name)
        return dest
    if total and done > total:
        dest.unlink()
        done = 0
    headers = {"Range": f"bytes={done}-"} if done else {}
    with requests.get(url, stream=True, headers=headers, timeout=120) as r:
        r.raise_for_status()
        mode = "ab" if done and r.status_code == 206 else "wb"
        if mode == "wb":
            done = 0                                # the server sends the whole file again
        live = sys.stdout.isatty()                  # on a screen one line that updates, in a log one line per 10 %
        tenth = int(10 * done / total) if total else 0
        with open(dest, mode) as fh:
            for chunk in r.iter_content(1 << 22):
                fh.write(chunk)
                done += len(chunk)
                if not total:
                    continue
                if live:
                    print(f"\r   {dest.name}: {done / 1e9:.2f} of {total / 1e9:.2f} GB", end="")
                elif int(10 * done / total) > tenth:
                    tenth = int(10 * done / total)
                    print(f"   {dest.name}: {done / 1e9:.2f} of {total / 1e9:.2f} GB", flush=True)
    if live:
        print()
    return dest


def extract_tif(zip_path):
    """Extract the GeoTIFF of a CDL zip file next to it and return its path."""
    with zipfile.ZipFile(zip_path) as z:
        names = [n for n in z.namelist() if n.lower().endswith((".tif", ".img"))]
        if not names:
            raise RuntimeError(f"no raster in {zip_path}")
        name = max(names, key=lambda n: z.getinfo(n).file_size)
        out = zip_path.parent / Path(name).name
        if not out.exists() or out.stat().st_size != z.getinfo(name).file_size:
            print("   extracting", name)
            z.extract(name, zip_path.parent)
            if (zip_path.parent / name) != out:
                (zip_path.parent / name).replace(out)
    return out


def domain_bounds(cfg, crs):
    dom = gpd.read_file(Path(cfg["paths"]["data"]) / "domain_huc8_iowa.geojson").to_crs(crs)
    xmin, ymin, xmax, ymax = dom.total_bounds
    pad = 3000.0
    return xmin - pad, ymin - pad, xmax + pad, ymax + pad


def make_grid(cfg, src):
    """Evaluation grid: the pixels of the 30 m CDL that cover the domain."""
    gfile = cfg.path("ref", "grid.json", mkdir=True)
    if gfile.exists():
        g = json.load(open(gfile))
        return rasterio.Affine(*g["transform"]), g["width"], g["height"]
    b = domain_bounds(cfg, src.crs)
    win = from_bounds(*b, transform=src.transform).round_offsets().round_lengths()
    t = src.window_transform(win)
    g = dict(transform=list(t)[:6], width=int(win.width), height=int(win.height), crs=src.crs.to_string(), res=src.res[0])
    json.dump(g, open(gfile, "w"), indent=1)
    print(f"   evaluation grid: {g['width']} x {g['height']} pixels of {g['res']} m")
    return t, g["width"], g["height"]


def cut(src_path, cfg, out_path, lut=None, dtype="uint8"):
    """Cut a national 30 m raster to the evaluation grid, optionally converting the codes."""
    with rasterio.open(src_path) as src:
        t, w, h = make_grid(cfg, src)
        if abs(src.res[0] - 30) > 1e-6:
            raise RuntimeError(f"{src_path} is not a 30 m raster")
        col0 = int(round((t.c - src.transform.c) / 30))
        row0 = int(round((src.transform.f - t.f) / 30))
        prof = grid.write_profile(t, w, h, crs=src.crs.to_string(), dtype=dtype)
        with rasterio.open(out_path, "w", **prof) as dst:
            for win in grid.windows(w, h, cfg["grid"]["block"]):
                a = src.read(1, window=Window(win.col_off + col0, win.row_off + row0, win.width, win.height),
                             boundless=True, fill_value=0)
                dst.write(lut[a] if lut is not None else a.astype(dtype), 1, window=win)
    print("   wrote", out_path.name)


def purity_from_10m(src10, cfg, cdl13_path, out_path, lut):
    """Share of the nine 10 m pixels of each 30 m cell that carry the 30 m benchmark class."""
    with rasterio.open(src10) as s10, rasterio.open(cdl13_path) as ref:
        if abs(s10.res[0] - 10) > 1e-6:
            raise RuntimeError(f"{src10} is not a 10 m raster")
        t, w, h = ref.transform, ref.width, ref.height
        col0 = int(round((t.c - s10.transform.c) / 10))
        row0 = int(round((s10.transform.f - t.f) / 10))
        prof = grid.write_profile(t, w, h, crs=ref.crs.to_string())
        with rasterio.open(out_path, "w", **prof) as dst:
            for win in grid.windows(w, h, cfg["grid"]["block"]):
                a = s10.read(1, window=Window(col0 + win.col_off * 3, row0 + win.row_off * 3, win.width * 3, win.height * 3),
                             boundless=True, fill_value=0)
                c = lut[a].reshape(win.height, 3, win.width, 3)
                r = ref.read(1, window=win)
                same = (c == r[:, None, :, None]).sum((1, 3))
                out = np.round(same / 9.0 * 100).astype("uint8")
                out[r == 0] = 0
                dst.write(out, 1, window=win)
    print("   wrote", out_path.name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", default=None)
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--config")
    a = ap.parse_args()
    cfg = config.load(a.config)
    years = parse_years(a.years) if a.years else cfg["years"]
    lut = grid.crosswalk_lut(Path(cfg["paths"]["data"]) / "cdl_to_prithvi13.csv")
    raw = cfg.path("cdl_raw", mkdir=True)
    raw.mkdir(parents=True, exist_ok=True)
    c = cfg["cdl"]
    for y in years:
        print("year", y)
        z = raw / c["cdl_30m"].format(year=y)
        if not a.no_download:
            download(f"{c['base_url']}/{z.name}", z)
        tif = extract_tif(z)
        cut(tif, cfg, cfg.path("ref", f"cdlraw_{y}.tif", mkdir=True))
        cut(tif, cfg, cfg.path("ref", f"cdl13_{y}.tif"), lut=lut)
        conf = c.get("confidence", {}).get(y)
        if conf:
            url = conf if conf.startswith("http") else f"{c['base_url']}/{conf}"
            zc = raw / url.split("/")[-1]
            try:
                if not a.no_download:
                    download(url, zc)
                ctif = extract_tif(zc)
                with rasterio.open(ctif) as s:
                    res = s.res[0]
                if abs(res - 30) < 1e-6:
                    cut(ctif, cfg, cfg.path("ref", f"cdlconf_{y}.tif"))
                else:
                    print(f"   confidence layer of {y} is at {res} m: resample it to the grid by hand or skip subset R2 for this year")
            except Exception as ex:  # noqa: BLE001
                print("   confidence layer skipped:", ex)
        if y >= 2024:
            z10 = raw / c["cdl_10m"].format(year=y)
            try:
                if not a.no_download:
                    download(f"{c['base_url']}/{z10.name}", z10)
                purity_from_10m(extract_tif(z10), cfg, cfg.path("ref", f"cdl13_{y}.tif"),
                                cfg.path("ref", f"cdlpurity_{y}.tif"), lut)
            except Exception as ex:  # noqa: BLE001
                print("   10 m edition skipped:", ex)


if __name__ == "__main__":
    main()
