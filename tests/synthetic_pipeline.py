"""End-to-end test of the map production on a small synthetic landscape.

Builds a 40 km by 40 km landscape of fields with a corn and soybean rotation, a benchmark for four
years, HLS-like stacks in which every class has its own seasonal spectrum, and the units of analysis.
Then runs the real chain with small settings: chip index (step 11), training of the pixel classifier
and of a small U-Net, leave-one-year-out on the grid and on a stand-in for the public chips (step 22),
maps, evaluation (step 30, steps 03 and 04) and the paired comparison (step 31). Takes a few minutes
on a laptop without a GPU.

    python tests/synthetic_pipeline.py                 # writes to <temporary folder>/cropmap_synthetic
    python tests/synthetic_pipeline.py --out some/folder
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
from hlseval import config, grid  # noqa: E402

CHIP, NC = 224, 6                 # 6 by 6 chips
N, F = CHIP * NC, 28              # pixels per side, pixels per field side
YEARS = [2018, 2019, 2020, 2021]
HUC8 = ["07100006", "07100007", "07080208"]
NODATA = -9999


def spectra(rng):
    """Reflectance (x 10000) of each class, date and band. Corn and soybean are alike in May and differ later."""
    s = np.zeros((14, 3, 6), dtype=np.float32)
    base = dict(soil=[900, 1200, 1500, 2200, 2800, 2300], green=[400, 800, 500, 4500, 2000, 1000],
                forest=[300, 600, 350, 3800, 1500, 700], water=[500, 600, 400, 300, 150, 100],
                built=[1500, 1700, 1900, 2400, 2600, 2300], dry=[800, 1100, 1300, 2600, 3000, 2200])
    b = {k: np.array(v, dtype=np.float32) for k, v in base.items()}
    for c in range(1, 14):
        s[c] = np.stack([b["green"]] * 3) * rng.uniform(0.7, 1.3, (3, 1)) + rng.normal(0, 120, (3, 6))
    s[3] = np.stack([b["soil"], b["green"] * [1, 1, 1, 1.15, 0.9, 0.9], b["green"] * [1.1, 1.1, 1.3, 0.8, 1.2, 1.3]])   # corn
    s[4] = np.stack([b["soil"], b["green"] * [1, 1, 1, 0.95, 1.1, 1.2], b["green"] * [1, 1.2, 1.1, 1.0, 0.9, 0.8]])     # soybean
    s[2] = np.stack([b["forest"] * 1.1, b["forest"], b["forest"] * 0.95])
    s[6] = np.stack([b["built"]] * 3)
    s[7] = np.stack([b["water"]] * 3)
    s[9] = np.stack([b["green"], b["dry"], b["green"] * 0.9])                # alfalfa, cut in summer
    return s


def public_chips(root, stack, ref):
    """A stand-in for the public fine-tuning dataset, with its layout: chips of one year as single files."""
    lists = {"training": [], "validation": []}
    for k in range(NC * NC):
        r, c = divmod(k, NC)
        sl = (slice(r * CHIP, (r + 1) * CHIP), slice(c * CHIP, (c + 1) * CHIP))
        img, lab = stack[(slice(None),) + sl], ref[sl].copy()
        if (img == NODATA).any():
            continue
        lab[:3, :3] = 0                               # the public masks have a no data value
        split = "validation" if k % 5 == 0 else "training"
        name = f"chip_{r:03d}_{c:03d}"
        folder = root / f"{split}_chips"
        folder.mkdir(parents=True, exist_ok=True)
        prof = dict(driver="GTiff", height=CHIP, width=CHIP, crs="EPSG:5070", transform=from_origin(0, 0, 30, 30))
        with rasterio.open(folder / f"{name}_merged.tif", "w", count=18, dtype="int16", **prof) as dst:
            dst.write(img)
        with rasterio.open(folder / f"{name}.mask.tif", "w", count=1, dtype="uint8", **prof) as dst:
            dst.write(lab, 1)
        lists[split].append(name)
    for split, names in lists.items():
        (root / f"{split}_data.txt").write_text("\n".join(names) + "\n", encoding="utf-8")


def build(work, data, seed=7):
    rng = np.random.default_rng(seed)
    for d in ("ref", "units", "hls"):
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
    kind = rng.choice([0, 1, 2], size=nf * nf, p=[0.70, 0.08, 0.22])            # rotation, continuous corn, other
    phase = rng.integers(0, 2, nf * nf)
    other = rng.choice([1, 2, 6, 7, 9], size=nf * nf, p=[0.45, 0.2, 0.2, 0.05, 0.1])
    sig = spectra(rng)
    stack_prof = dict(driver="GTiff", height=N, width=N, count=18, dtype="int16", crs="EPSG:5070", transform=t,
                      nodata=NODATA, tiled=True, blockxsize=256, blockysize=256, compress="deflate", interleave="pixel")
    for y in YEARS:
        field_class = np.where(kind == 0, np.where((phase + y) % 2 == 0, 3, 4), np.where(kind == 1, 3, other))
        ref = field_class[fid].astype(np.uint8)
        write(work / "ref" / f"cdl13_{y}.tif", ref)
        field_shift = rng.normal(1.0, 0.06, (nf * nf, 3, 1)).astype(np.float32)       # fields differ a little
        year_shift = rng.normal(1.0, 0.04, (1, 3, 6)).astype(np.float32)              # and so do years
        refl = (sig[field_class] * field_shift * year_shift)[fid]                     # (N, N, 3, 6)
        refl = refl.reshape(N, N, 18).transpose(2, 0, 1) + rng.normal(0, 120, (18, N, N))
        stack = np.clip(refl, 1, 10000).astype(np.int16)
        doy = np.stack([np.full((N, N), d, np.int16) for d in (130 + y % 7, 196, 250 + y % 5)])
        stack[6:12, :60, :300] = NODATA               # a gap in the July scene
        doy[1, :60, :300] = 0
        stack[:, 900:1000, 1200:] = NODATA            # a place without any scene
        doy[:, 900:1000, 1200:] = 0
        with rasterio.open(work / "hls" / f"stack_{y}.tif", "w", **stack_prof) as dst:
            dst.write(stack)
        fm = np.where(doy > 0, 0, 255).astype(np.int16)
        with rasterio.open(work / "hls" / f"obs_{y}.tif", "w", **{**stack_prof, "count": 6, "nodata": None}) as dst:
            dst.write(np.concatenate([doy, fm]))
        if y == 2020:
            public_chips(work / "public_chips", stack, ref)
    # 36 HUC12 units (one chip each), 9 HUC10 (2 by 2 units) and 3 HUC8 (two columns of units each)
    ui = (np.arange(N)[:, None] // CHIP) * NC + (np.arange(N)[None, :] // CHIP) + 1
    write(work / "units" / "huc12.tif", ui, "uint16")
    rows = []
    for k in range(NC * NC):
        r, c = divmod(k, NC)
        h8 = HUC8[c // 2]
        code = f"{h8}{(r // 2) + 1:02d}{(r % 2) * 2 + (c % 2) + 1:02d}"
        rows.append(dict(index=k + 1, huc12=code, huc10=code[:10], huc8=h8, name=f"unit {k + 1}", area_km2=45.2))
    pd.DataFrame(rows).to_csv(work / "units" / "huc12.csv", index=False)
    pd.DataFrame(dict(huc8=HUC8, name=["west", "middle", "east"], areasqkm=[542.0, 542.0, 542.0])).to_csv(
        data / "domain_huc8_table.csv", index=False)
    shutil.copy(ROOT / "data" / "cdl_to_prithvi13.csv", data / "cdl_to_prithvi13.csv")


def settings(out):
    """Configuration and experiment matrix of the test, derived from the real files."""
    work, data = out / "work", out / "data"
    cfg = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
    cfg["paths"]["work"], cfg["paths"]["data"] = str(work), str(data)
    cfg["years"], cfg["train_year"] = YEARS, None
    cfg["grid"]["block"] = 512
    cfg["bootstrap"]["n"] = 100
    exp = yaml.safe_load(open(ROOT / "experiments.yaml", encoding="utf-8"))
    exp["defaults"].update(epochs=8, patience=8, min_steps=0, warmup_epochs=1, train_chips_per_year=30,
                           val_fraction=0.15, workers=0, stride=224, predict_batch=12, jitter=56)
    exp["models"] = {
        "unet": dict(exp["models"]["unet"], encoder="resnet18", batch_size=8),
        "lgbm": dict(exp["models"]["lgbm"], pixels_per_chip=200,
                     params=dict(n_estimators=80, learning_rate=0.1, num_leaves=15, min_child_samples=20)),
    }
    exp["regimes"]["loyo"]["fold_blocks"] = {2018: "A", 2019: "C", 2020: "A", 2021: "D"}
    exp["reduced_folds"] = [2021]
    exp["tiers"] = {"demo": dict(regime="loyo", models=["lgbm", "unet"], folds=[2020, 2021]),
                    "demo_public": dict(regime="conus22", models=["lgbm", "unet"])}
    cpath, epath = out / "config_synthetic.yaml", out / "experiments_synthetic.yaml"
    yaml.safe_dump(cfg, open(cpath, "w", encoding="utf-8"), sort_keys=False)
    yaml.safe_dump(exp, open(epath, "w", encoding="utf-8"), sort_keys=False)
    return cpath, epath


def script(name, *args):
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / name), *[str(a) for a in args]],
                       capture_output=True, text=True)
    print(r.stdout[-2500:])
    if r.returncode != 0:
        print(r.stderr[-3000:])
        raise SystemExit(f"{name} failed")
    return r.stdout


def main(out=None):
    """Run the chain. Returns the work folder and the two product names."""
    out = Path(out or Path(tempfile.gettempdir()) / "cropmap_synthetic")
    shutil.rmtree(out, ignore_errors=True)
    work, data = out / "work", out / "data"
    build(work, data)
    cpath, epath = settings(out)
    for step in (("11_chip_index.py",), ("12_public_chips.py", "--check"), ("22_run_queue.py", "--list"),
                 ("22_run_queue.py", "--tier", "demo", "demo_public"), ("22_run_queue.py", "--products"),
                 ("30_evaluate_product.py", "--all", "--steps", "03,04")):
        print("=" * 20, " ".join(step))
        extra = ["--experiments", epath] if step[0].startswith("2") else []
        script(step[0], *step[1:], "--config", cpath, *extra)
    a, b = "loyo-lgbm-d123-b100-full-s0", "loyo-unet-d123-b100-full-s0"
    print("=" * 20, "31_compare_products.py")
    script("31_compare_products.py", "--ref", a, "--config", cpath)
    print("synthetic pipeline finished. Everything is in", work)
    return config.load(cpath), a, b


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    main(ap.parse_args().out)
