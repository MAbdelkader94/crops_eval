"""Held-out years, held-out subbasins and label budgets."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cropmap import runs, splits  # noqa: E402

YEARS = list(range(2018, 2026))
CFG = {"chips": {"min_valid": 0.9, "min_domain": 0.5}}


def domain_table():
    return pd.read_csv(ROOT / "data" / "domain_huc8_table.csv", dtype={"huc8": str})


def fake_index(n_chips=3000, seed=1):
    """Chip index with the real subbasins and invented chips."""
    rng = np.random.default_rng(seed)
    h8 = rng.choice(domain_table()["huc8"].str.zfill(8).to_numpy(), n_chips)
    h10 = np.array([f"{a}{d:02d}" for a, d in zip(h8, rng.integers(1, 9, n_chips))])
    base = pd.DataFrame({"chip": np.arange(n_chips), "row": 0, "col": 0, "huc8": h8, "huc10": h10, "domain": 1.0})
    parts = []
    for y in YEARS:
        t = base.assign(year=y, valid=np.where(rng.random(n_chips) < 0.9, 1.0, 0.5))
        for k in range(1, 14):
            t[f"n{k}"] = rng.integers(0, 5000, n_chips)
        parts.append(t)
    return pd.concat(parts, ignore_index=True)


def blocks():
    t = splits.make_blocks(domain_table())
    return dict(zip(t["huc8"], t["block"]))


def loyo_runs():
    return [r for r in runs.expand(runs.load_experiments(), YEARS) if r["regime"] == "loyo" and not r["tag"]]


def test_blocks_have_similar_area_and_follow_the_code_order():
    t = splits.make_blocks(domain_table())
    area = t.groupby("block")["areasqkm"].sum()
    assert list(area.index) == ["A", "B", "C", "D"]
    assert area.min() / area.max() > 0.6
    assert t["block"].is_monotonic_increasing                      # blocks are runs of neighbouring codes
    assert len(t) == 57


def test_committed_blocks_match_the_rule():
    f = ROOT / "data" / "spatial_blocks.csv"
    assert f.exists()
    saved = pd.read_csv(f, dtype={"huc8": str})
    assert dict(zip(saved["huc8"].str.zfill(8), saved["block"])) == blocks()


def test_no_chip_of_the_test_year_or_test_subbasins_is_used():
    index, b = fake_index(), blocks()
    for run in loyo_runs()[::7]:
        train, val = splits.select(index, run, CFG, b)
        held = set(splits.held_out_huc8(b, run["test_block"]))
        for part in (train, val):
            assert len(part)
            assert run["fold"] not in set(part["year"])
            assert not (set(part["huc8"]) & held)
            assert (part["valid"] >= 0.9).all()
        assert not (set(train["huc10"]) & set(val["huc10"]))       # validation watersheds are not trained on


def test_every_model_trains_on_the_same_chips():
    index, b = fake_index(), blocks()
    rs = [r for r in loyo_runs() if r["tier"] == "t2" and r["fold"] == 2023]
    assert len(rs) == 5
    keys = [tuple(splits.select(index, r, CFG, b)[0][["chip", "year"]].itertuples(index=False, name=None)) for r in rs]
    assert all(k == keys[0] for k in keys)


def test_budgets_are_nested_and_seeds_differ():
    index, b = fake_index(), blocks()
    by_id = {r["run_id"]: r for r in loyo_runs()}

    def chips_of(run_id):
        tr, va = splits.select(index, by_id[run_id], CFG, b)
        return set(zip(tr["chip"], tr["year"])), set(zip(va["chip"], va["year"]))

    small, _ = chips_of("loyo-unet-y2023-d123-b001-full-s0")
    mid, _ = chips_of("loyo-unet-y2023-d123-b010-full-s0")
    full, val_full = chips_of("loyo-unet-y2023-d123-b100-full-s0")
    assert small < mid < full
    assert len(small) == 7 * 15                                     # 1% of 1500 chips in each of 7 years
    other, val_other = chips_of("loyo-unet-y2023-d123-b100-full-s1")
    assert other != full
    # the validation watersheds are the same for every seed
    assert {c for c, _ in val_full} and val_other is not None
    tr0, va0 = splits.select(index, by_id["loyo-unet-y2023-d123-b100-full-s0"], CFG, b)
    tr1, va1 = splits.select(index, by_id["loyo-unet-y2023-d123-b100-full-s1"], CFG, b)
    assert set(va0["huc10"]) == set(va1["huc10"])


def test_class_weights():
    t = pd.DataFrame({f"n{k}": [0] for k in range(1, 14)})
    t["n3"], t["n4"], t["n1"], t["n9"] = 5000, 4000, 1000, 10
    w = splits.class_weights(t)
    assert len(w) == 13 and w[1] == 1.0                             # a class without pixels keeps weight 1
    assert w[2] < w[0] < w[8] and min(w) >= 0.25 and max(w) <= 4.0
    assert splits.class_weights(t, "none") is None


def test_regions_of_a_product():
    b = blocks()
    rs = [r for r in loyo_runs() if r["tier"] == "t2" and r["model"] == "unet"]
    product = runs.products(rs, YEARS)["loyo-unet-d123-b100-full-s0"]
    regions = splits.regions_by_year(product, b)
    assert sorted(regions) == YEARS
    assert regions[2018] == regions[2023] == splits.held_out_huc8(b, "A")
    assert not (set(regions[2019]) & set(regions[2020]))
