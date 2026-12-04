"""Scene ranking and stacking of granules on the evaluation grid (no download)."""
import json
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import transform_bounds

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hlseval.config import Config  # noqa: E402
from cropmap import hls  # noqa: E402

W, H = 400, 300
T = from_origin(150015.0, 2100015.0, 30.0, 30.0)          # a place in central Iowa, EPSG:5070
GRID = (T, W, H, "EPSG:5070")


def test_parse_granule_name():
    assert hls.parse_granule_name("HLS.S30.T15TVG.2025128T170901.v2.0") == ("T15TVG", 2025, 128)
    assert hls.parse_granule_name("something else") == (None, None, None)


def test_rank_prefers_clear_full_tiles_and_fills_partial_ones():
    c = [dict(name="a", doy=130, cloud=5, coverage=60), dict(name="b", doy=135, cloud=20, coverage=100),
         dict(name="c", doy=140, cloud=2, coverage=95), dict(name="d", doy=145, cloud=60, coverage=100)]
    out = hls.rank_candidates(c, cloud_pref=30, min_coverage=90, max_fill=2)
    assert [g["name"] for g in out] == ["c"] and out[0]["role"] == "first"       # a full tile needs no fill
    # all cloudy: the least cloudy full tile is still taken
    out = hls.rank_candidates([dict(name="x", doy=1, cloud=80, coverage=100), dict(name="y", doy=2, cloud=50, coverage=100)])
    assert out[0]["name"] == "y"
    # no granule fills the tile: largest coverage first, then other dates by cloud cover
    part = [dict(name="p", doy=130, cloud=10, coverage=70), dict(name="q", doy=133, cloud=5, coverage=50),
            dict(name="r", doy=138, cloud=40, coverage=45), dict(name="s", doy=130, cloud=1, coverage=40),
            dict(name="t", doy=139, cloud=3, coverage=10)]
    out = hls.rank_candidates(part, cloud_pref=30, min_coverage=90, max_fill=2)
    assert [g["name"] for g in out] == ["p", "q"]          # s is the same day as p, t is too small, r is cloudy
    assert [g["role"] for g in out] == ["first", "fill"]
    assert hls.rank_candidates([]) == []


def granule(folder, name, value, valid_cols, cloud_rows=0):
    """Six band files and an Fmask file in UTM zone 15 that cover the test grid. Returns (band files, fmask file)."""
    b = transform_bounds("EPSG:5070", "EPSG:32615", *rasterio.transform.array_bounds(H, W, T), densify_pts=21)
    x0, y1 = np.floor(b[0] / 30) * 30 - 300, np.ceil(b[3] / 30) * 30 + 300
    w, h = int((b[2] - x0) / 30) + 20, int((y1 - b[1]) / 30) + 20
    prof = dict(driver="GTiff", height=h, width=w, count=1, crs="EPSG:32615", transform=from_origin(x0, y1, 30, 30))
    cols = np.arange(w)[None, :] < int(w * valid_cols)
    files = []
    for k in range(6):
        arr = np.where(cols, value + 100 * k, -9999).astype("int16") * np.ones((h, 1), "int16")
        f = folder / f"{name}.B{k}.tif"
        with rasterio.open(f, "w", dtype="int16", nodata=-9999, **prof) as dst:
            dst.write(arr, 1)
        files.append(f)
    fm = np.where(cols, 0, 255).astype("uint8") * np.ones((h, 1), "uint8")
    fm[:cloud_rows][:, cols[0]] = 2                      # cloud flag in the first rows
    f = folder / f"{name}.Fmask.tif"
    with rasterio.open(f, "w", dtype="uint8", nodata=255, **prof) as dst:
        dst.write(fm, 1)
    return files, f


def test_a_pixel_is_written_once_and_the_stack_is_resumable(tmp_path):
    (tmp_path / "ref").mkdir()
    json.dump(dict(transform=list(T)[:6], width=W, height=H, crs="EPSG:5070"), open(tmp_path / "ref" / "grid.json", "w"))
    cfg = Config({"paths": {"work": str(tmp_path), "hls": "hls", "ref": "ref"}, "hls": {"nodata": -9999}})
    (tmp_path / "hls").mkdir()
    raw = tmp_path / "raw"
    raw.mkdir()
    mask = np.ones((H, W), bool)
    mask[:, :10] = False                                 # outside the domain: never stored
    first, fm1 = granule(raw, "first", 1000, valid_cols=0.55, cloud_rows=40)
    fill, fm2 = granule(raw, "fill", 2000, valid_cols=1.0)
    s = hls.Scratch(tmp_path / "hls" / "scratch_2020", H, W)
    n1 = hls.add_granule(first, fm1, 0, 130, s, mask, GRID)
    n2 = hls.add_granule(fill, fm2, 0, 141, s, mask, GRID)
    n3 = hls.add_granule(fill, fm2, 0, 150, s, mask, GRID)       # nothing left to fill
    assert n1 > 0 and n2 > 0 and n3 == 0
    assert n1 + n2 == int(mask.sum())
    s.progress["done"].append("0:T15TVG")
    s.progress["scenes"].append(dict(year=2020, window=1, tile="T15TVG", granule="first", doy=130, pixels=n1))
    s.close()
    # a new session finds the arrays and the progress
    s = hls.Scratch(tmp_path / "hls" / "scratch_2020", H, W)
    assert s.progress["done"] == ["0:T15TVG"]
    doy = np.asarray(s.doy[0])
    assert set(np.unique(doy)) == {0, 130, 141} and (doy[:, :10] == 0).all()
    b1 = np.asarray(s.stack[0])
    assert (b1[doy == 130] == 1000).all() and (b1[doy == 141] == 2000).all()     # the first scene was not replaced
    assert (np.asarray(s.stack[3])[doy == 130] == 1300).all()                    # bands keep their order
    n4 = hls.add_granule(fill, fm2, 2, 255, s, mask, GRID)                        # third window, second stays empty
    assert n4 == int(mask.sum())
    hls.finalize(cfg, 2020, s, GRID, block=128)
    s.close()
    with rasterio.open(tmp_path / "hls" / "stack_2020.tif") as S, rasterio.open(tmp_path / "hls" / "obs_2020.tif") as O:
        st, ob = S.read(), O.read()
        assert S.count == 18 and O.count == 6 and S.nodata == -9999 and (S.width, S.height) == (W, H)
    assert (st[6:12] == -9999).all() and (ob[1] == 0).all() and (ob[4] == 255).all()      # empty window
    assert (st[:, :, :10] == -9999).all()
    inside = mask & (ob[0] > 0)
    assert inside.sum() == mask.sum() and (st[12][mask] == 2000).all()
    assert (ob[3][ob[0] == 130] != 255).all() and (ob[3] == 2).sum() > 0                  # cloud flags are kept
    assert (tmp_path / "hls" / "scenes_2020.csv").exists()
