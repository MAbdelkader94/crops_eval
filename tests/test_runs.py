"""The experiment matrix: names, folds and products."""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cropmap import runs  # noqa: E402

YEARS = list(range(2018, 2026))


def all_runs(**kw):
    return runs.expand(runs.load_experiments(), YEARS, **kw)


def test_run_names_are_unique_and_stable():
    rs = all_runs(include_optional=True)
    ids = [r["run_id"] for r in rs]
    assert len(ids) == len(set(ids))
    assert "loyo-prithvi_v2_300-y2023-d123-b100-full-s0" in ids
    assert "conus22-unet-all-d123-b100-full-s0" in ids
    assert "released-released_v1" in ids


def test_default_queue_leaves_optional_tiers_out():
    tiers = {r["tier"] for r in all_runs()}
    assert not any(t.startswith("o_") for t in tiers)
    assert {"t0", "t1", "t2", "x_frozen", "x_dates", "x_budget", "x_seeds"} <= tiers


def test_leave_one_year_out_never_trains_on_the_test_year():
    for r in all_runs(include_optional=True):
        if r["regime"] != "loyo":
            continue
        assert r["fold"] not in r["train_years"]
        assert r["test_block"] in "ABCD"
        if r["forward"]:
            assert r["train_years"] and max(r["train_years"]) < r["fold"]
        else:
            assert sorted(r["train_years"] + [r["fold"]]) == YEARS


def test_main_products_cover_every_year_with_the_run_that_held_it_out():
    rs = all_runs()
    prods = runs.products(rs, YEARS)
    for model in ("prithvi_v1_100", "prithvi_v2_300", "terramind_base", "unet", "lgbm"):
        p = prods[f"loyo-{model}-d123-b100-full-s0"]
        assert p["years"] == YEARS
        for y in YEARS:
            assert p["runs"][y] == f"loyo-{model}-y{y}-d123-b100-full-s0"
        assert p["train_year"] is None
        q = prods[f"conus22-{model}-d123-b100-full-s0"]
        assert q["years"] == YEARS and len(set(q["runs"].values())) == 1 and q["train_year"] == 2022


def test_every_fold_has_a_held_out_block_and_blocks_rotate():
    exp = runs.load_experiments()
    blocks = exp["regimes"]["loyo"]["fold_blocks"]
    assert sorted(blocks) == YEARS
    assert Counter(blocks.values()) == Counter({"A": 2, "B": 2, "C": 2, "D": 2})
    assert len({blocks[y] for y in exp["reduced_folds"]}) == 4       # the reduced folds test every block once


def test_axes_change_the_name_and_the_settings():
    rs = {r["run_id"]: r for r in all_runs(include_optional=True)}
    assert rs["loyo-prithvi_v2_300-y2023-d1-b100-full-s0"]["dates"] == [0]
    assert rs["loyo-unet-y2019-d12-b100-full-s0"]["dates"] == [0, 1]
    assert rs["loyo-unet-y2019-d123-b001-full-s2"]["budget"] == 0.01
    assert rs["loyo-prithvi_v1_100-y2020-d123-b100-frozen-s0"]["mode"] == "frozen"
    assert rs["loyo-prithvi_v2_300-y2025-d123-b100-full-tl-s0"]["coords"] is True
    assert rs["fwd-unet-y2024-d123-b100-full-s0"]["train_years"] == list(range(2018, 2024))
    pilot = rs["pilot-loyo-unet-y2023-d123-b100-full-s0"]
    assert pilot["hp"]["epochs"] == 2 and pilot["hp"]["min_steps"] == 0
    # model settings replace the defaults, tier overrides replace both
    assert rs["loyo-unet-y2023-d123-b100-full-s0"]["hp"]["encoder_lr_mult"] == 1.0
    assert rs["loyo-prithvi_v2_300-y2023-d123-b100-full-s0"]["hp"]["batch_size"] == 8


def test_the_learning_rate_check_has_its_own_names_and_makes_no_map():
    rs = all_runs(include_optional=True)
    check = [r for r in rs if r["tier"] == "lr"]
    assert len(check) == 16 and {r["fold"] for r in check} == {2023}
    for model in ("prithvi_v1_100", "prithvi_v2_300", "terramind_base", "unet"):
        assert sorted(r["hp"]["lr"] for r in check if r["model"] == model) == [1e-4, 3e-4, 1e-3, 3e-3]
    names = {r["run_id"] for r in check}
    assert {f"lr-loyo-unet-y2023-d123-b100-full-s0-lr{v}" for v in ("0.0001", "0.0003", "0.001", "0.003")} <= names
    # no map of the test year is made, so the test year cannot play a role in the choice
    prods = runs.products(rs, YEARS)
    assert all(prods[r["product_id"]]["years"] == [] for r in check)
    assert not any(r["tier"] == "lr" for r in all_runs())           # only when it is asked for
    # everything else is as in the main run of the same fold
    main = {r["run_id"]: r for r in rs}["loyo-prithvi_v2_300-y2023-d123-b100-full-s0"]
    same = [r for r in check if r["model"] == "prithvi_v2_300" and r["hp"]["lr"] == main["hp"]["lr"]]
    assert len(same) == 1 and same[0]["hp"] == main["hp"] and same[0]["test_block"] == main["test_block"]


def test_every_network_trains_with_the_learning_rate_of_the_check():
    main = [r for r in all_runs(include_optional=True) if r["tier"] not in ("lr", "pilot")
            and r["family"] in ("terratorch", "smp")]
    assert {r["model"] for r in main} == {"unet", "prithvi_v1_100", "prithvi_v2_300", "prithvi_v2_600", "terramind_base"}
    assert {r["hp"]["lr"] for r in main} == {1e-3}
    # a pretrained encoder gets a tenth, the U-Net has no pretrained part
    assert {r["hp"]["encoder_lr_mult"] for r in main if r["family"] == "terratorch"} == {0.1}


def test_the_best_epoch_is_chosen_by_corn_and_soybean():
    assert {r["hp"]["select_metric"] for r in all_runs(include_optional=True)} == {"f1_cornsoy"}


def test_pixel_classifier_ignores_axes_that_do_not_apply():
    for r in all_runs(include_optional=True):
        if r["family"] in ("lgbm", "released"):
            assert r["mode"] == "full" and r["coords"] is False
