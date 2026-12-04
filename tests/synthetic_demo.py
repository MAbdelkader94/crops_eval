"""End-to-end test of steps 3 to 9 on a small synthetic landscape.

Builds a 27 km by 27 km landscape of square fields with a corn and soybean rotation, a benchmark
("CDL") for eight years and a map with known errors (field edges, swapped fields, a small bias toward
corn, fewer errors inside the training chip in 2022), then runs the scripts. Use it to check that the
installation works and to see what every table and figure looks like before the real data are ready.

    python tests/synthetic_demo.py            # writes to <temporary folder>/hlseval_synthetic
    python tests/synthetic_demo.py --out some/folder
"""
import argparse
import os
import json
import shutil
import subprocess
import sys
import tempfile

# On the cluster argon/env.sh sets the real work folder. It must not replace the synthetic one.
os.environ.pop("HLSEVAL_WORK", None)
os.environ.pop("HLSEVAL_PRODUCT", None)

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import yaml
from rasterio.transform import from_origin

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hlseval import grid  # noqa: E402

N, F, YEARS = 900, 20, list(range(2018, 2026))


def build(work, data):
    rng = np.random.default_rng(7)
    for d in ("ref", "pred", "units", "tables"):
        (work / d).mkdir(parents=True, exist_ok=True)
    data.mkdir(parents=True, exist_ok=True)
    t = from_origin(100005.0, 2200005.0, 30.0, 30.0)
    prof = grid.write_profile(t, N, N)
    json.dump(dict(transform=list(t)[:6], width=N, height=N, crs="EPSG:5070", res=30.0), open(work / "ref" / "grid.json", "w"))

    def write(path, arr, dtype="uint8"):
        with rasterio.open(path, "w", **{**prof, "dtype": dtype}) as dst:
            dst.write(arr.astype(dtype), 1)

    nf = N // F
    fid = (np.arange(N)[:, None] // F) * nf + (np.arange(N)[None, :] // F)
    kind = rng.choice([0, 1, 2], size=nf * nf, p=[0.72, 0.08, 0.20])           # rotation, continuous corn, other
    phase = rng.integers(0, 2, nf * nf)
    other = rng.choice([1, 2, 6, 7, 9], size=nf * nf, p=[0.45, 0.2, 0.2, 0.05, 0.1])
    # more non-crop land toward the east, so that units differ
    east = (np.arange(nf * nf) % nf) > 0.7 * nf
    kind[east & (rng.random(nf * nf) < 0.45)] = 2
    yy, xx = np.arange(N)[:, None] % F, np.arange(N)[None, :] % F
    edge = (yy == 0) | (xx == 0) | (yy == F - 1) | (xx == F - 1)
    chips = np.zeros((N, N), np.uint8)
    chips[100:324, 100:324] = 1
    chips[500:724, 500:724] = 2
    for y in YEARS:
        crop_rot = np.where((phase + y) % 2 == 0, 3, 4)
        field_class = np.where(kind == 0, crop_rot, np.where(kind == 1, 3, other))
        ref = field_class[fid].astype(np.uint8)
        pred_field = field_class.copy()
        swap = (rng.random(nf * nf) < 0.04) & (kind < 2)
        pred_field[swap] = np.where(pred_field[swap] == 3, 4, 3)
        tocorn = (rng.random(nf * nf) < 0.03) & (pred_field == 4)
        pred_field[tocorn] = 3
        pred = pred_field[fid].astype(np.uint8)
        noisy = edge & (rng.random((N, N)) < 0.25)
        pred[noisy] = rng.choice([1, 3, 4, 13], size=int(noisy.sum()))
        speck = rng.random((N, N)) < 0.01
        pred[speck] = rng.choice([11, 12, 9], size=int(speck.sum()))
        if y == 2022:
            inside = chips == 1
            keep = inside & (rng.random((N, N)) < 0.8)
            pred[keep] = ref[keep]
        write(work / "ref" / f"cdl13_{y}.tif", ref)
        write(work / "pred" / f"map13_{y}.tif", pred)
        conf = np.where(edge, rng.integers(40, 95, (N, N)), rng.integers(85, 101, (N, N)))
        write(work / "ref" / f"cdlconf_{y}.tif", conf)
    write(work / "units" / "chips.tif", chips)
    write(work / "units" / "field_interior.tif", (~edge).astype(np.uint8))
    # 36 HUC12 units in a 6 by 6 grid, grouped into 9 HUC10 and 3 HUC8
    ui = (np.arange(N)[:, None] // 150) * 6 + (np.arange(N)[None, :] // 150) + 1
    write(work / "units" / "huc12.tif", ui, "uint16")
    rows, feats, h8feats = [], [], {}
    for k in range(36):
        r, c = divmod(k, 6)
        h8 = ["07100006", "07100007", "07080208"][c // 2]
        code = f"{h8}{(r // 2) + 1:02d}{(r % 2) * 2 + (c % 2) + 1:02d}"
        rows.append(dict(index=k + 1, huc12=code, huc10=code[:10], huc8=h8, name=f"unit {k + 1}", area_km2=20.25))
        x0, y1 = 100005 + c * 4500, 2200005 - r * 4500
        feats.append(dict(type="Feature", properties=dict(huc12=code, huc10=code[:10], huc8=h8, name=f"unit {k + 1}"),
                          geometry=dict(type="Polygon", coordinates=[[[x0, y1], [x0 + 4500, y1], [x0 + 4500, y1 - 4500], [x0, y1 - 4500], [x0, y1]]])))
    pd.DataFrame(rows).to_csv(work / "units" / "huc12.csv", index=False)
    crs = {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::5070"}}
    json.dump(dict(type="FeatureCollection", crs=crs, features=feats), open(data / "units_huc12.geojson", "w"))
    for j, h8 in enumerate(["07100006", "07100007", "07080208"]):
        x0 = 100005 + j * 9000
        h8feats[h8] = dict(type="Feature", properties=dict(huc8=h8, name=h8), geometry=dict(type="Polygon", coordinates=[[[x0, 2200005], [x0 + 9000, 2200005], [x0 + 9000, 2173005], [x0, 2173005], [x0, 2200005]]]))
    json.dump(dict(type="FeatureCollection", crs=crs, features=list(h8feats.values())), open(data / "domain_huc8_iowa.geojson", "w"))
    shutil.copy(ROOT / "data" / "cdl_to_prithvi13.csv", data / "cdl_to_prithvi13.csv")
    # four counties (quadrants) with invented reported acreage, to exercise step 7
    ci = (np.arange(N)[:, None] // 450) * 2 + (np.arange(N)[None, :] // 450) + 1
    write(work / "units" / "county.tif", ci, "uint16")
    pd.DataFrame(dict(index=[1, 2, 3, 4], GEOID=["19001", "19003", "19005", "19007"], NAME=list("ABCD"), STATE="19",
                      COUNTY=["001", "003", "005", "007"], area_km2=182.25, share_in_domain=1.0)).to_csv(work / "units" / "county.csv", index=False)
    rep = []
    for y in YEARS:
        with rasterio.open(work / "ref" / f"cdl13_{y}.tif") as R:
            r = R.read(1)
        for k, geoid in enumerate(["19001", "19003", "19005", "19007"], start=1):
            for crop, code in (("CORN", 3), ("SOYBEANS", 4)):
                ha = ((r == code) & (ci == k)).sum() * 0.09
                rep.append(dict(year=y, GEOID=geoid, crop=crop, planted_acres=ha / 0.404686 * rng.normal(1.02, 0.02)))
    pd.DataFrame(rep).to_csv(work / "tables" / "nass_county_acreage.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(tempfile.gettempdir()) / "hlseval_synthetic"))
    a = ap.parse_args()
    out = Path(a.out)
    work, data = out / "work", out / "data"
    build(work, data)
    cfg = yaml.safe_load(open(ROOT / "config.yaml"))
    cfg["paths"]["work"] = str(work)
    cfg["paths"]["data"] = str(data)
    cfg["grid"]["block"] = 512
    cfg["scales"]["blocks_px"] = [3, 10, 30, 150]
    cfg["bootstrap"]["n"] = 200
    cpath = out / "config_synthetic.yaml"
    yaml.safe_dump(cfg, open(cpath, "w"), sort_keys=False)
    for script in ("03_confusion.py", "04_metrics.py", "05_scales.py", "06_temporal.py", "07_county_acreage.py",
                   "08_drivers.py", "09_figures.py"):
        print("=" * 20, script)
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / script), "--config", str(cpath)], capture_output=True, text=True)
        print(r.stdout[-1800:])
        if r.returncode != 0:
            print(r.stderr[-3000:])
            raise SystemExit(f"{script} failed")
    print("synthetic demo finished. Tables and figures are in", work)


if __name__ == "__main__":
    main()
