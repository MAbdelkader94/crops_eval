"""The chip table on a grid that is larger than the domain.

The real grid is the rectangle around the domain, so many chips lie outside the domain and are left out
of the table. The numbers of a year are counted for every chip of the grid and must be given to the
right chips. On the cluster the first chip table stopped here: 7812 chips on the grid, 5192 in the domain.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hlseval.config import Config  # noqa: E402
from cropmap import chips  # noqa: E402

S = 16                                # pixels of one chip in this test
ROWS, COLS = 3, 4                     # chips of the grid
H, W = ROWS * S + 3, COLS * S + 5     # the grid has a rest at the right and at the bottom, as the real one
OUTSIDE = {0, 4, 8, 7}                # chips outside the domain: the first column and one more
HALF = 6                              # a chip of the domain with scenes on half of its pixels only


def make(tmp_path, with_images=True):
    work = tmp_path / "work"
    for d in ("ref", "units", "hls"):
        (work / d).mkdir(parents=True)
    t = from_origin(100005.0, 2200005.0, 30.0, 30.0)
    json.dump(dict(transform=list(t)[:6], width=W, height=H, crs="EPSG:5070"), open(work / "ref" / "grid.json", "w"))
    prof = dict(driver="GTiff", height=H, width=W, crs="EPSG:5070", transform=t)
    chip = np.full((H, W), -1)
    chip[:ROWS * S, :COLS * S] = (np.arange(ROWS * S)[:, None] // S) * COLS + np.arange(COLS * S)[None, :] // S
    unit = np.where(np.isin(chip, list(OUTSIDE)) | (chip < 0), 0, chip + 1)          # one unit per chip of the domain
    with rasterio.open(work / "units" / "huc12.tif", "w", count=1, dtype="uint16", **prof) as dst:
        dst.write(unit.astype("uint16"), 1)
    pd.DataFrame([dict(index=k + 1, huc12=f"0710000601{k + 1:02d}") for k in range(ROWS * COLS)]).to_csv(
        work / "units" / "huc12.csv", index=False)
    label = np.where(chip >= 0, chip % 13 + 1, 0)                                    # every chip is one class
    with rasterio.open(work / "ref" / "cdl13_2023.tif", "w", count=1, dtype="uint8", **prof) as dst:
        dst.write(label.astype("uint8"), 1)
    if with_images:
        doy = np.stack([np.full((H, W), d, np.int16) for d in (130, 196, 250)])
        rows, cols = np.nonzero(chip == HALF)
        doy[1, rows[cols < cols.min() + S // 2], cols[cols < cols.min() + S // 2]] = 0
        fmask = np.where(doy > 0, 0, 255).astype(np.int16)
        with rasterio.open(work / "hls" / "obs_2023.tif", "w", count=6, dtype="int16", **prof) as dst:
            dst.write(np.concatenate([doy, fmask]))
    return Config(paths=dict(work=str(work), ref="ref", units="units", hls="hls", chips="chips"),
                  chips=dict(min_valid=0.9, min_domain=0.5))


def test_the_chips_outside_the_domain_are_left_out_and_the_numbers_stay_with_their_chip(tmp_path):
    cfg = make(tmp_path)
    index = chips.build_index(cfg, [2023], size=S).set_index("chip")
    inside = sorted(set(range(ROWS * COLS)) - OUTSIDE)
    assert list(index.index) == inside
    for c in inside:                                                       # the labels of chip c, not of a neighbour
        counts = index.loc[c, [f"n{k}" for k in range(1, 14)]].to_numpy()
        assert counts[c % 13] == S * S and counts.sum() == S * S, c
    assert index.loc[HALF, "valid"] == 0.5 and index.loc[HALF, "clear"] == 0.5
    assert (index.drop(HALF)["valid"] == 1).all()
    assert (index["doy1"] == 130).all() and (index["doy3"] == 250).all()
    assert (index["row"] == (index.index // COLS) * S).all() and (index["col"] == (index.index % COLS) * S).all()
    assert (index["domain"] == 1).all() and index["huc12"].str.len().eq(12).all()


def test_a_year_without_images_is_in_the_table_with_its_labels(tmp_path):
    cfg = make(tmp_path, with_images=False)
    index = chips.build_index(cfg, [2023], size=S).set_index("chip")
    assert len(index) == ROWS * COLS - len(OUTSIDE)
    assert index["valid"].isna().all() and (index[[f"n{k}" for k in range(1, 14)]].sum(axis=1) == S * S).all()
