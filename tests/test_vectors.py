"""Outlines of the units that cross themselves.

The web services round the coordinates of the outlines. A rounded outline can touch or cross itself, and
merging such polygons stops with a TopologyException. That stopped the job prepare on the cluster.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hlseval import grid  # noqa: E402
from hlseval.config import Config  # noqa: E402
from cropmap import hls  # noqa: E402

CRS = {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::5070"}}
X0, Y1 = 100000.0, 2200000.0          # upper left corner of the small grid, EPSG:5070
N = 200                               # pixels in each direction, 6 km


def square(x, y, size):
    return [[x, y], [x + size, y], [x + size, y - size], [x, y - size], [x, y]]


def spike(x, y, size):
    """A square whose outline leaves and comes back on the same line: a part of zero width."""
    return [[x, y], [x + size / 2, y], [x + size / 2, y + 300], [x + size / 2, y], [x + size, y],
            [x + size, y - size], [x, y - size], [x, y]]


def eight(x, y, size):
    """An outline that crosses itself in the middle: two triangles that meet in one point."""
    return [[x, y], [x + size, y - size], [x + size, y], [x, y - size], [x, y]]


def loop(x, y, size):
    """A square with a small loop at the lower left corner, as rounding of coordinates makes them."""
    return [[x, y], [x + size, y], [x + size, y - size], [x - 60, y - size], [x + 60, y - size + 120],
            [x + 60, y - size - 90], [x, y - size + 30], [x, y]]


def write(path, rings, **columns):
    feats = []
    for k, ring in enumerate(rings):
        props = {name: values[k] for name, values in columns.items()}
        feats.append(dict(type="Feature", properties=props, geometry=dict(type="Polygon", coordinates=[ring])))
    json.dump(dict(type="FeatureCollection", crs=CRS, features=feats), open(path, "w"))
    return path


def test_outlines_that_cross_themselves_are_repaired(tmp_path, capsys):
    p = write(tmp_path / "units.geojson", [square(0, 3000, 3000), spike(3000, 3000, 3000), eight(6000, 3000, 3000)],
              code=["a", "b", "c"])
    g = grid.read_polygons(p, "EPSG:5070")
    assert list(g["code"]) == ["a", "b", "c"] and str(g.crs) == "EPSG:5070"
    assert g.geometry.is_valid.all()
    assert set(g.geometry.geom_type) <= {"Polygon", "MultiPolygon"}        # no line is left over
    assert np.allclose(g.geometry.area, [9e6, 9e6, 4.5e6])                 # the two triangles are half the square
    u = grid.merged(g)
    assert u.is_valid and np.isclose(u.area, 22.5e6)
    assert "2 of 3" in capsys.readouterr().out                             # the repair is not silent


def test_outlines_without_a_problem_are_not_touched(tmp_path, capsys):
    p = write(tmp_path / "units.geojson", [square(0, 3000, 3000), square(3000, 3000, 3000)], code=["a", "b"])
    g = grid.read_polygons(p, "EPSG:5070")
    assert list(g.geometry.geom_type) == ["Polygon", "Polygon"] and capsys.readouterr().out == ""


def test_the_domain_of_the_repository_can_be_merged():
    g = grid.read_polygons(ROOT / "data" / "domain_huc8_iowa.geojson", "EPSG:5070")
    assert len(g) == 57 and g.geometry.is_valid.all()
    u = grid.merged(g)
    assert u.is_valid
    # the repair does not change the domain: same area as the sum of the subbasins and as the source table
    assert np.isclose(u.area, g.geometry.area.sum(), rtol=1e-6)
    assert np.isclose(u.area / 1e6, g["areasqkm"].sum(), rtol=2e-3)


@pytest.fixture
def small(tmp_path):
    """A work folder and a data folder with a domain of two subbasins side by side, one with a crossing outline."""
    work, data = tmp_path / "work", tmp_path / "data"
    (work / "ref").mkdir(parents=True)
    data.mkdir()
    t = from_origin(X0, Y1, 30.0, 30.0)
    json.dump(dict(transform=list(t)[:6], width=N, height=N, crs="EPSG:5070"), open(work / "ref" / "grid.json", "w"))
    write(data / "domain_huc8_iowa.geojson", [square(X0, Y1, 3000), loop(X0 + 3000, Y1, 3000)],
          huc8=["07100006", "07100007"])
    write(data / "units_huc12.geojson", [square(X0, Y1, 3000), loop(X0 + 3000, Y1, 3000)],
          huc12=["071000060101", "071000070101"], huc10=["0710000601", "0710000701"],
          huc8=["07100006", "07100007"], name=["one", "two"])
    # the first county lies half in the domain, the second not at all, the third has a crossing outline
    write(data / "units_counties.geojson",
          [square(X0 - 3000, Y1, 6000), square(X0 + 12000, Y1, 3000), loop(X0 + 3000, Y1, 3000)],
          GEOID=["19001", "19003", "19005"], NAME=list("ABC"), STATE=["19"] * 3, COUNTY=["001", "003", "005"])
    write(data / "hls_cdl_2022_chips_in_domain.geojson", [square(X0, Y1, 900), square(X0 + 3000, Y1, 900)],
          split=["train", "validation"])
    cfg = Config(paths=dict(work=str(work), data=str(data), ref="ref", units="units"),
                 hls=dict(domain_buffer_m=300), grid=dict(res=30, block=512))
    return cfg


def step(name):
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), ROOT / "scripts" / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_step_2_makes_the_unit_rasters_with_a_crossing_outline(small):
    import pandas as pd
    step("02_prepare_grid.py").units(small)
    with rasterio.open(small.path("units", "huc12.tif")) as src:
        u = src.read(1)
    assert abs((u == 1).sum() - 10000) < 30 and abs((u == 2).sum() - 10000) < 30    # the loop is a few pixels
    c = pd.read_csv(small.path("units", "county.csv"), dtype=str)
    assert list(c["GEOID"]) == ["19001", "19005"]                              # the county outside is left out
    assert np.allclose(c["share_in_domain"].astype(float), [0.25, 1.0], atol=0.002)
    with rasterio.open(small.path("units", "chips.tif")) as src:
        ch = src.read(1)
    assert (ch == 1).sum() == 900 and (ch == 2).sum() == 900


def test_the_domain_mask_is_made_with_a_crossing_outline(small):
    m = hls.domain_mask(small)
    assert m.shape == (N, N) and small.path("units", "domain_mask.tif").exists()
    assert m[50, 50] and m[50, 150] and not m[150, 20] and not m[150, 180]     # the two squares, not below them
