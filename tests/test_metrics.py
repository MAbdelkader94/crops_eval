"""Unit tests of the metric functions on small cases that can be checked by hand.

    pytest tests/test_metrics.py
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hlseval import grid, metrics  # noqa: E402


def test_overall_and_class_metrics():
    cm = np.array([[40, 10], [5, 45]])          # rows = map, columns = reference
    o = metrics.overall(cm)
    assert o["OA"] == pytest.approx(0.85)
    assert o["Q"] == pytest.approx(0.05)         # 0.5 * (|0.50 - 0.45| + |0.50 - 0.55|)
    assert o["A"] == pytest.approx(0.10)         # (1 - 0.85) - 0.05
    assert o["Q"] + o["A"] == pytest.approx(1 - o["OA"])
    c = metrics.by_class(cm, ["a", "b"])
    assert c.loc[0, "UA"] == pytest.approx(40 / 50)
    assert c.loc[0, "PA"] == pytest.approx(40 / 45)
    assert c.loc[0, "F1"] == pytest.approx(2 * 40 / (50 + 45))
    assert c.loc[0, "IoU"] == pytest.approx(40 / (50 + 45 - 40))
    assert c.loc[1, "p_map"] == pytest.approx(0.5) and c.loc[1, "p_ref"] == pytest.approx(0.55)


def test_perfect_and_empty():
    o = metrics.overall(np.diag([5, 7, 9]))
    assert o["OA"] == 1 and o["Q"] == 0 and o["A"] == 0
    assert np.isnan(metrics.overall(np.zeros((3, 3)))["OA"])
    c = metrics.by_class(np.array([[0, 0], [0, 10]]), ["a", "b"])
    assert np.isnan(c.loc[0, "UA"]) and c.loc[1, "F1"] == 1


def test_pure_allocation_error_has_no_quantity_disagreement():
    cm = np.array([[30, 20], [20, 30]])
    o = metrics.overall(cm)
    assert o["Q"] == pytest.approx(0.0) and o["A"] == pytest.approx(0.4)


def test_merge_matrix_keeps_totals():
    rng = np.random.default_rng(1)
    cm13 = rng.integers(0, 100, (13, 13))
    legend = {"Corn": [3], "Soybean": [4], "Other": [1, 2, 5, 6, 7, 8, 9, 10, 11, 12, 13]}
    m, names = metrics.merge_matrix(cm13, legend)
    assert names == ["Corn", "Soybean", "Other"]
    assert m.sum() == cm13.sum()
    assert m[0, 0] == cm13[2, 2] and m[0, 1] == cm13[2, 3] and m[1, 0] == cm13[3, 2]
    assert m[0].sum() == cm13[2].sum()
    with pytest.raises(ValueError):
        metrics.legend_lookup({"Corn": [3]})


def test_accumulate_matches_direct_count():
    rng = np.random.default_rng(2)
    pred = rng.integers(0, 14, (60, 70)).astype(np.uint8)
    ref = rng.integers(0, 14, (60, 70)).astype(np.uint8)
    unit = rng.integers(0, 4, (60, 70)).astype(np.uint16)
    cm = grid.accumulate(pred, ref, unit, 3)
    assert cm[0].sum() == 0 and cm[:, 0, :].sum() == 0 and cm[:, :, 0].sum() == 0
    assert cm[2, 3, 4] == ((unit == 2) & (pred == 3) & (ref == 4)).sum()
    assert cm.sum() == ((pred > 0) & (ref > 0) & (unit > 0)).sum()
    again = grid.accumulate(pred, ref, unit, 3, out=cm.copy(), mask=np.zeros(pred.shape, bool))
    assert (again == cm).all()
    long = grid.to_long(cm, ["", "A", "B", "C"], year=2020)
    back = grid.matrix_from_long(long[long.unit == "B"])
    assert (back == cm[2, 1:, 1:]).all()


def test_block_counts_and_fraction_errors():
    a = np.zeros((6, 6), dtype=np.uint8)
    a[:3, :3] = 3
    a[:3, 3:] = 4
    a[3:, :3] = 1
    counts, valid = grid.block_counts(a, {"Corn": [3], "Row crop": [3, 4]}, 3)
    assert counts["Corn"].tolist() == [[9, 0], [0, 0]]
    assert counts["Row crop"].tolist() == [[9, 9], [0, 0]]
    assert valid.tolist() == [[9, 9], [9, 0]]
    e = metrics.fraction_errors([0.5, 0.6, 0.7], [0.4, 0.6, 0.8])
    assert e["bias"] == pytest.approx(0.0) and e["rmse"] == pytest.approx(np.sqrt(200 / 3))
    assert e["slope"] == pytest.approx(0.5)


def test_majority_3x3():
    lut = np.arange(256, dtype=np.uint8)
    lut[14:] = 13
    a = np.array([[3, 3, 3, 4, 4, 4], [3, 3, 4, 4, 4, 1], [3, 4, 4, 1, 1, 1]], dtype=np.uint8)
    best, share = grid.majority_3x3(a, lut)
    assert best.tolist() == [[3, 4]]
    assert share.tolist() == [[67, 56]]


def test_rotation_classes():
    n = 8
    corn = np.array([8, 4, 6, 2, 3, 0, 7])
    soy = np.array([0, 4, 2, 6, 1, 1, 0])
    cls = metrics.rotation_class(corn, soy, n)
    # continuous corn, rotation, corn dominated, soybean dominated, with other crops, not in row crops, continuous corn
    assert cls.tolist() == [1, 2, 3, 4, 5, 6, 1]


def test_change_skill_and_bootstrap():
    rng = np.random.default_rng(3)
    d_ref = rng.normal(0, 0.05, 500)
    s = metrics.change_skill(d_ref + rng.normal(0, 0.01, 500), d_ref)
    assert s["r"] > 0.95 and 3.5 < s["snr"] < 7
    cms = rng.integers(50, 100, (40, 3, 3)).astype(float)
    groups = np.repeat(np.arange(10), 4)
    b = metrics.block_bootstrap(cms, groups, lambda m: np.trace(m) / m.sum(), n=200, seed=1)
    assert b["lo"] <= b["estimate"] <= b["hi"]
