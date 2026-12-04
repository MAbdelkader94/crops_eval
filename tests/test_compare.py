"""Paired comparison of products."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cropmap import compare  # noqa: E402


def landscape(n_units=60, n_years=3, seed=0):
    """Reference class shares of the units: corn, soybean and grass, different in every unit."""
    rng = np.random.default_rng(seed)
    share = rng.dirichlet([4, 4, 2], (n_years, n_units))
    return (share * 20000).astype(int)                 # pixels of corn (3), soybean (4), natural vegetation (1)


def product(ref, swap, seed):
    """Confusion matrices of a map that confuses a share of the corn and soybean pixels.

    Corn is mapped as soybean, soybean half as corn and half as grass, so the row crop fraction is too low.
    """
    rng = np.random.default_rng(seed)
    a = np.zeros(ref.shape[:2] + (13, 13))
    for y in range(ref.shape[0]):
        for u in range(ref.shape[1]):
            corn, soy, grass = ref[y, u]
            s = np.clip(swap + rng.normal(0, 0.02), 0, 1)
            a[y, u, 2, 2], a[y, u, 3, 2] = corn * (1 - s), corn * s          # rows = map, columns = reference
            a[y, u, 3, 3], a[y, u, 2, 3], a[y, u, 0, 3] = soy * (1 - s), soy * 0.5 * s, soy * 0.5 * s
            a[y, u, 0, 0] = grass
    return a


GROUPS = [f"g{u // 4}" for u in range(60)]


def test_better_product_is_found_with_the_right_sign():
    ref = landscape()
    a, b = product(ref, 0.20, 1), product(ref, 0.05, 2)
    t = compare.paired(a, b, GROUPS, n_boot=300, seed=1, margin=3.0).set_index("metric")
    assert t.loc["F1_corn", "b_better_by"] > 5 and t.loc["F1_corn", "verdict"] == "b better"
    assert t.loc["rmse_rowcrop", "b"] < t.loc["rmse_rowcrop", "a"]
    assert t.loc["rmse_rowcrop", "b_better_by"] > 0                # lower RMSE counts as better
    assert (t["lo"] <= t["b_better_by"]).all() and (t["b_better_by"] <= t["hi"]).all()
    back = compare.paired(b, a, GROUPS, n_boot=300, seed=1, margin=3.0).set_index("metric")
    assert back.loc["F1_corn", "verdict"] == "a better"
    assert np.isclose(back.loc["F1_corn", "b_better_by"], -t.loc["F1_corn", "b_better_by"])


def test_same_product_is_equivalent():
    ref = landscape()
    a = product(ref, 0.10, 1)
    t = compare.paired(a, a.copy(), GROUPS, n_boot=200, seed=1).set_index("metric")
    assert (t["b_better_by"].abs() < 1e-9).all()
    assert (t["verdict"] == "equivalent").all()


def test_small_real_difference_is_reported_as_within_margin():
    ref = landscape()
    a, b = product(ref, 0.100, 1), product(ref, 0.085, 1)
    t = compare.paired(a, b, GROUPS, n_boot=300, seed=1, margin=3.0).set_index("metric")
    assert t.loc["F1_corn", "different"] and t.loc["F1_corn", "equivalent"]
    assert t.loc["F1_corn", "verdict"] == "b better, within margin"


def test_pairing_narrows_the_interval():
    """Drawing the same watersheds for both products gives a narrower interval than drawing them separately."""
    ref = landscape()
    a, b = product(ref, 0.10, 1), product(ref, 0.08, 2)
    t = compare.paired(a, b, GROUPS, n_boot=400, seed=1).set_index("metric")
    rng = np.random.default_rng(1)
    labels, inv = np.unique(GROUPS, return_inverse=True)

    def draw():
        return np.bincount(rng.integers(0, labels.size, labels.size), minlength=labels.size)[inv].astype(float)

    unpaired = [compare.all_metrics(b, draw())["F1_corn"] - compare.all_metrics(a, draw())["F1_corn"] for _ in range(400)]
    width_unpaired = np.ptp(np.percentile(unpaired, [5, 95]))
    assert (t.loc["F1_corn", "hi"] - t.loc["F1_corn", "lo"]) < width_unpaired


def test_metrics_of_a_known_matrix():
    cm = np.zeros((13, 13))
    cm[2, 2], cm[3, 3], cm[2, 3], cm[3, 2], cm[0, 0] = 80, 60, 20, 10, 30
    m = compare.matrix_metrics(cm)
    assert np.isclose(m["F1_corn"], 100 * 2 * 80 / (100 + 90))
    assert np.isclose(m["F1_soybean"], 100 * 2 * 60 / (70 + 80))
    assert np.isclose(m["OA"], 100 * 170 / 200)
    assert np.isclose(m["mIoU"], 100 * np.mean([80 / 110, 60 / 90, 1.0]))


def test_identical_maps_compare_as_equal_whatever_their_strata(tmp_path):
    """The released model splits 2022 into strata, a regional model does not. Same maps must give no difference."""
    import pandas as pd
    import yaml
    from hlseval.config import Config
    rng = np.random.default_rng(0)
    rows = []
    for y in (2021, 2022, 2023):
        for u in range(24):
            for p, r in ((3, 3), (4, 4), (3, 4), (4, 3), (1, 1)):
                rows.append(dict(year=y, unit=f"0710000{u // 12}{u // 4:02d}{u:02d}", subset="R1", pred=p, ref=r,
                                 n=int(rng.integers(100, 5000))))
    base = pd.DataFrame(rows)
    plain = base.assign(stratum="S3", region="all")
    parts = []
    for name, share in (("S1", 0.2), ("V", 0.1), ("S2", 0.7)):                  # the same counts, cut into strata
        parts.append(base[base["year"] == 2022].assign(stratum=name, region="all", n=lambda d: d["n"] * share))
    split = pd.concat([base[base["year"] != 2022].assign(stratum="S3", region="all")] + parts)
    for name, table, meta in (("released", split, dict(train_year=2022)), ("regional", plain, dict(train_year=None))):
        d = tmp_path / "products" / name
        (d / "tables").mkdir(parents=True)
        table.to_parquet(d / "tables" / "confusion_huc12.parquet", index=False)
        yaml.safe_dump(meta, open(d / "product.yaml", "w"))
    cfg = Config({"paths": {"work": str(tmp_path)}, "compare": {"margin": 3.0, "level": 0.9},
                  "bootstrap": {"n": 100, "seed": 1}})
    t = compare.compare(cfg, "released", "regional")
    assert set(t["year"]) == {"all", "unseen", "2021", "2022", "2023"}
    assert np.allclose(t["b_better_by"], 0, atol=1e-9) and (t["verdict"] == "equivalent").all()
    s = compare.summary(cfg, ["released", "regional"], regions=("all",))
    assert s[(s["product"] == "released") & (s["year"] == "unseen")]["n_years"].iloc[0] == 2
    assert s[(s["product"] == "regional") & (s["year"] == "unseen")]["n_years"].iloc[0] == 3


def test_region_filter():
    import pandas as pd
    df = pd.DataFrame({"year": [2019, 2019, 2020, 2020], "unit": ["070802050101", "071000060101"] * 2,
                       "pred": 3, "ref": 3, "n": 1})
    regions = {2019: ["07080205"], "2020": ["07100006"]}
    out = compare.region_filter(df, regions, "out")
    assert list(zip(out["year"], out["unit"])) == [(2019, "070802050101"), (2020, "071000060101")]
    assert len(compare.region_filter(df, regions, "in")) == 2
    assert len(compare.region_filter(df, regions, "all")) == 4
