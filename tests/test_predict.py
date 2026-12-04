"""Wall-to-wall prediction: window lattice, no data and the pixel classifier."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
torch = pytest.importorskip("torch")
from hlseval.config import Config  # noqa: E402
from cropmap import predict  # noqa: E402
from cropmap.common import NODATA  # noqa: E402

W, H = 700, 500


class Tiny(torch.nn.Module):
    """A network whose output depends on the place of a pixel inside the window (zero padding at the edges)."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(3)
        self.conv = torch.nn.Conv2d(6, 13, 9, padding=4)

    def forward(self, x, **kw):
        return self.conv(x.mean(2))


def make_work(tmp):
    rng = np.random.default_rng(5)
    (tmp / "ref").mkdir(parents=True)
    (tmp / "hls").mkdir()
    t = from_origin(100005.0, 2200005.0, 30.0, 30.0)
    json.dump(dict(transform=list(t)[:6], width=W, height=H, crs="EPSG:5070"), open(tmp / "ref" / "grid.json", "w"))
    stack = rng.integers(100, 4000, (18, H, W)).astype("int16")
    stack[:, 40:90, 300:420] = NODATA                 # hole at all dates
    stack[6:12, 200:260, 50:130] = NODATA             # hole at the second date only
    prof = dict(driver="GTiff", height=H, width=W, count=18, dtype="int16", crs="EPSG:5070", transform=t,
                nodata=NODATA, tiled=True, blockxsize=256, blockysize=256, compress="deflate")
    with rasterio.open(tmp / "hls" / "stack_2020.tif", "w", **prof) as dst:
        dst.write(stack)
    cfg = Config({"paths": {"work": str(tmp), "hls": "hls", "ref": "ref"}})
    return cfg, stack


def run_of(stride, dates=(0, 1, 2)):
    return dict(run_id="r", product_id="p", family="smp", dates=list(dates), coords=False,
                hp=dict(stride=stride, predict_batch=8, amp=False))


def read(p):
    with rasterio.open(p) as src:
        return src.read(1)


def test_read_padded(tmp_path):
    cfg, stack = make_work(tmp_path)
    with rasterio.open(tmp_path / "hls" / "stack_2020.tif") as src:
        a = predict.read_padded(src, -10, -20, 60, 80, NODATA)
        assert a.shape == (18, 60, 80)
        assert (a[:, :10] == NODATA).all() and (a[:, :, :20] == NODATA).all()
        assert np.array_equal(a[:, 10:, 20:], stack[:, :50, :60])
        b = predict.read_padded(src, H - 30, W - 30, 50, 50, NODATA)
        assert np.array_equal(b[:, :30, :30], stack[:, -30:, -30:]) and (b[:, 30:] == NODATA).all()


@pytest.mark.parametrize("stride", [112, 224])
def test_map_does_not_depend_on_the_block_size(tmp_path, stride):
    cfg, stack = make_work(tmp_path)
    run = run_of(stride)
    maps = []
    for block in (224, 448, 2016):
        p = predict.NetPredictor(Tiny(), run, "cpu")
        maps.append(read(predict.predict_year(cfg, run, 2020, tmp_path / f"m{block}.tif", predictor=p, block=block,
                                               log=lambda *a: None)))
    assert np.array_equal(maps[0], maps[1]) and np.array_equal(maps[0], maps[2])
    valid = (stack != NODATA).all(0)
    assert (maps[0][valid] >= 1).all() and (maps[0][valid] <= 13).all()
    assert (maps[0][~valid] == 0).all()                # also where only one date is missing
    assert len(np.unique(maps[0][valid])) > 3


def test_overlap_changes_the_map(tmp_path):
    cfg, _ = make_work(tmp_path)
    a = read(predict.predict_year(cfg, run_of(112), 2020, tmp_path / "a.tif",
                                  predictor=predict.NetPredictor(Tiny(), run_of(112), "cpu"), log=lambda *a: None))
    b = read(predict.predict_year(cfg, run_of(224), 2020, tmp_path / "b.tif",
                                  predictor=predict.NetPredictor(Tiny(), run_of(224), "cpu"), log=lambda *a: None))
    assert 0 < (a != b).mean() < 0.5


def test_stride_must_divide_the_window():
    with pytest.raises(ValueError):
        predict.NetPredictor(Tiny(), run_of(100), "cpu")


def test_fewer_dates_use_the_right_bands(tmp_path):
    """A model that returns the mean of its input shows which bands reach it."""
    cfg, stack = make_work(tmp_path)

    class Probe(torch.nn.Module):
        seen = []

        def forward(self, x, **kw):
            Probe.seen.append(x.shape)
            return x.mean((1, 2))[:, None].repeat(1, 13, 1, 1)

    run = run_of(224, dates=(0, 2))
    predict.predict_year(cfg, run, 2020, tmp_path / "m.tif", predictor=predict.NetPredictor(Probe(), run, "cpu"),
                         log=lambda *a: None)
    assert all(s[1:] == (6, 2, 224, 224) for s in Probe.seen)


def test_released_layout_reproduces_the_released_pipeline():
    """Same network, same image: the map of this code equals the map of the script that made the six-basin maps."""
    from cropmap import models
    from cropmap.models import prithvi_v1_released as released
    rng = np.random.default_rng(2)
    img = rng.integers(100, 4000, (18, 448, 672)).astype("int16")
    net = Tiny().eval()
    old = released.predict(net, img, stride=224, device="cpu", progress=False)
    run = run_of(224)
    new = predict.NetPredictor(models.SegModel(net, "released"), run, "cpu")(img, np.ones(img.shape[1:], bool))
    assert np.array_equal(old, new)
    plain = predict.NetPredictor(models.SegModel(net, "bcthw"), run, "cpu")(img, np.ones(img.shape[1:], bool))
    assert (plain != new).mean() > 0.2                 # the order of bands and dates does matter


def test_pixel_classifier_block():
    lgb = pytest.importorskip("lightgbm")
    from cropmap import lgbm
    rng = np.random.default_rng(0)
    y = rng.integers(0, 13, 6000)
    x = (rng.normal(0, 30, (18, 6000)) + 200 * (y + 1)).astype("int16")      # class is readable from any band
    f = lgbm.features(x, [0, 1, 2])
    assert f.shape == (6000, 24) and np.isfinite(f).all()
    assert lgbm.features(x, [1], with_indices=False).shape == (6000, 6)
    assert len(lgbm.feature_names([0, 2])) == 16
    booster = lgb.train(dict(objective="multiclass", num_class=13, verbose=-1, num_leaves=15, min_data_in_leaf=5),
                        lgb.Dataset(f, y), num_boost_round=30)
    block = x[:, :5000].reshape(18, 50, 100)
    valid = np.ones((50, 100), bool)
    valid[:5] = False
    lab = lgbm.predict_block(booster, block, valid, [0, 1, 2], chunk=1500)
    assert (lab[:5] == 0).all()
    assert (lab[5:].ravel() == y[500:5000] + 1).mean() > 0.95
