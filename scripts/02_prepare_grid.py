"""Step 2. Put the Prithvi maps and the units of analysis on the evaluation grid.

Needs step 1 (the grid is defined by the CDL). Outputs:
  <work>/pred/map13_<year>.tif   mosaic of all pred_<year>.tif files found in the prediction folders
  <work>/units/huc12.tif             uint16 index of the HUC12 unit of each pixel (0 = outside the domain)
  <work>/units/huc12.csv             index, huc12, huc10, huc8, name, area
  <work>/units/county.tif, county.csv
  <work>/units/chips.tif             1 = training chip of 2022, 2 = validation chip, 0 = elsewhere
  <work>/units/field_interior.tif    1 = interior of a field polygon (optional, needs --fields)

    python scripts/02_prepare_grid.py --what units
    python scripts/02_prepare_grid.py --what pred --years 2018-2025
    python scripts/02_prepare_grid.py --what fields --fields path/to/CSB.gdb
"""
import argparse
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio import features
from rasterio.enums import Resampling

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hlseval import config, grid  # noqa: E402


def load_grid(cfg):
    g = json.load(open(cfg.path("ref", "grid.json")))
    return rasterio.Affine(*g["transform"]), g["width"], g["height"], g["crs"]


def parse_years(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def rasterize(gdf, values, out_path, t, w, h, crs, dtype):
    shapes = ((geom, int(v)) for geom, v in zip(gdf.geometry, values))
    arr = features.rasterize(shapes, out_shape=(h, w), transform=t, fill=0, dtype=dtype)
    with rasterio.open(out_path, "w", **grid.write_profile(t, w, h, crs=crs, dtype=dtype)) as dst:
        dst.write(arr, 1)
    print("   wrote", out_path.name, "| pixels inside:", int((arr > 0).sum()))
    return arr


def units(cfg):
    t, w, h, crs = load_grid(cfg)
    data = Path(cfg["paths"]["data"])
    out = cfg.path("units", mkdir=True)
    out.mkdir(parents=True, exist_ok=True)
    # HUC12
    g = gpd.read_file(data / "units_huc12.geojson").to_crs(crs)
    g = g.sort_values("huc12").reset_index(drop=True)
    g["index"] = np.arange(1, len(g) + 1)
    rasterize(g, g["index"], out / "huc12.tif", t, w, h, crs, "uint16")
    g["area_km2"] = g.geometry.area / 1e6
    g[["index", "huc12", "huc10", "huc8", "name", "area_km2"]].to_csv(out / "huc12.csv", index=False)
    # counties, with the share of each county that lies inside the domain
    dom = gpd.read_file(data / "domain_huc8_iowa.geojson").to_crs(crs)
    union = dom.geometry.union_all() if hasattr(dom.geometry, "union_all") else dom.unary_union
    c = gpd.read_file(data / "units_counties.geojson").to_crs(crs)
    c = c[c.intersects(union)].sort_values("GEOID").reset_index(drop=True)
    c["index"] = np.arange(1, len(c) + 1)
    c["area_km2"] = c.geometry.area / 1e6
    c["share_in_domain"] = c.geometry.intersection(union).area / c.geometry.area
    rasterize(c, c["index"], out / "county.tif", t, w, h, crs, "uint16")
    c[["index", "GEOID", "NAME", "STATE", "COUNTY", "area_km2", "share_in_domain"]].to_csv(out / "county.csv", index=False)
    # fine-tuning chips of 2022
    ch = gpd.read_file(data / "hls_cdl_2022_chips_in_domain.geojson").to_crs(crs)
    val = ch["split"].map({"train": 1, "validation": 2})
    rasterize(ch.sort_values("split", ascending=False), val.loc[ch.sort_values("split", ascending=False).index],
              out / "chips.tif", t, w, h, crs, "uint8")


def fields(cfg, path, layer=None):
    """Interior of field polygons (Crop Sequence Boundaries), shrunk by the number of pixels in the config."""
    t, w, h, crs = load_grid(cfg)
    dom = gpd.read_file(Path(cfg["paths"]["data"]) / "domain_huc8_iowa.geojson").to_crs(crs)
    f = gpd.read_file(path, layer=layer, bbox=tuple(dom.total_bounds)) if layer else gpd.read_file(path, bbox=tuple(dom.total_bounds))
    f = f.to_crs(crs)
    d = cfg["thresholds"]["field_erosion_px"] * cfg["grid"]["res"]
    f["geometry"] = f.geometry.buffer(-d)
    f = f[~f.geometry.is_empty]
    rasterize(f, np.ones(len(f)), cfg.path("units", "field_interior.tif", mkdir=True), t, w, h, crs, "uint8")
    f["area_ha"] = f.geometry.area / 1e4
    print("   fields kept:", len(f))


def predictions(cfg, years):
    t, w, h, crs = load_grid(cfg)
    prof = grid.write_profile(t, w, h, crs=crs)
    out = cfg.path("pred", mkdir=True)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(cfg["_root"])
    folders = [p if Path(p).is_absolute() else (root / p).resolve() for p in cfg["paths"]["predictions"]]
    for y in years:
        files = grid.find_predictions(folders, y)
        if not files:
            print(f"   {y}: no pred_{y}.tif found in", [str(f) for f in folders])
            continue
        rep = [grid.alignment_report(f, prof) for f in files]
        off = max(max(min(r["dx_px"], 1 - r["dx_px"]), min(r["dy_px"], 1 - r["dy_px"])) for r in rep)
        print(f"   {y}: {len(files)} files, largest grid offset {off:.2f} pixel" + (" (resampled with nearest neighbour)" if off > 0.01 else ""))
        with rasterio.open(out / f"map13_{y}.tif", "w", **prof) as dst:
            srcs = [grid.open_on_grid(f, prof, Resampling.nearest) for f in files]
            for win in grid.windows(w, h, cfg["grid"]["block"]):
                acc = np.zeros((win.height, win.width), dtype="uint8")
                for s in srcs:
                    a = s.read(1, window=win)
                    fill = (acc == 0) & (a > 0) & (a <= 13)
                    acc[fill] = a[fill]
                dst.write(acc, 1, window=win)
            for s in srcs:
                s.close()
        print("   wrote", f"map13_{y}.tif")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", choices=["units", "pred", "fields", "all"], default="all")
    ap.add_argument("--years")
    ap.add_argument("--fields")
    ap.add_argument("--layer")
    ap.add_argument("--config")
    a = ap.parse_args()
    cfg = config.load(a.config)
    if a.what in ("units", "all"):
        units(cfg)
    if a.what in ("pred", "all"):
        predictions(cfg, parse_years(a.years) if a.years else cfg["years"])
    if a.what == "fields" or (a.what == "all" and a.fields):
        fields(cfg, a.fields, a.layer)
