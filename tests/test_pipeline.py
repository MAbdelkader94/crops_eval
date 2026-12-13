"""The whole chain on the synthetic landscape: index, training, maps, evaluation, comparison."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
pytest.importorskip("torch")
pytest.importorskip("lightgbm")
pytest.importorskip("segmentation_models_pytorch")


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    import synthetic_pipeline
    return synthetic_pipeline.main(tmp_path_factory.mktemp("pipeline"))


def test_chip_index(result):
    cfg, a, b = result
    index = pd.read_parquet(cfg.path("chips", "chip_index.parquet"))
    assert len(index) == 36 * 4
    one = index[index["year"] == 2020].set_index("chip")
    assert one.loc[0, "valid"] < 1 and one.loc[14, "valid"] == 1          # the gap of the July scene is seen
    assert (one[[f"n{k}" for k in range(1, 14)]].sum(axis=1) == 224 * 224).all()
    assert one["huc8"].nunique() == 3 and one["huc10"].nunique() == 9
    assert one["doy2"].dropna().eq(196).all()
    assert one["lat"].between(30, 50).all() and one["lon"].between(-110, -80).all()


def test_runs_are_recorded(result):
    cfg, a, b = result
    for run_id in ("loyo-unet-y2020-d123-b100-full-s0", "loyo-lgbm-y2021-d123-b100-full-s0"):
        rd = cfg.path("runs", run_id)
        status = json.load(open(rd / "status.json"))
        assert status["state"] == "done" and status["best"] is not None
        meta = json.load(open(rd / "run.json"))
        fold = meta["fold"]
        train = pd.read_parquet(rd / "chips_train.parquet")
        val = pd.read_parquet(rd / "chips_val.parquet")
        assert fold not in set(train["year"]) and fold not in set(val["year"])
        held = {"A": "07080208", "D": "07100007"}[meta["test_block"]]      # blocks follow the order of the codes
        assert held not in set(train["huc8"]) | set(val["huc8"])
        assert not set(train["huc10"]) & set(val["huc10"])
        assert not (rd / "last.pt").exists()
    assert (cfg.path("runs", "loyo-unet-y2020-d123-b100-full-s0") / "best.pt").exists()


def test_a_stopped_run_continues_where_it_stopped(result):
    cfg, a, b = result
    from cropmap import runs, train
    exp = runs.load_experiments(Path(cfg["paths"]["work"]).parent / "experiments_synthetic.yaml")
    run = dict(runs.find(runs.expand(exp, cfg["years"], tiers=["demo"]), "loyo-unet-y2021-d123-b100-full-s0"))
    run["run_id"] = "resume-test"
    run["hp"] = dict(run["hp"], epochs=3, patience=3)
    log = []
    assert train.train_run(cfg, run, max_hours=1e-9, log=log.append) == "stopped"     # the budget ends after one epoch
    rd = cfg.path("runs", "resume-test")
    assert json.load(open(rd / "status.json"))["state"] == "stopped" and (rd / "last.pt").exists()
    assert len(pd.read_csv(rd / "history.csv")) == 1
    assert train.train_run(cfg, run, log=log.append) == "done"
    assert any("continuing after epoch 1" in s for s in log)
    hist = pd.read_csv(rd / "history.csv")
    assert list(hist["epoch"]) == [1, 2, 3] and hist["train_loss"].iloc[-1] < hist["train_loss"].iloc[0]
    assert json.load(open(rd / "status.json"))["state"] == "done" and not (rd / "last.pt").exists()
    assert train.train_run(cfg, run, log=log.append) == "done" and "already done" in log[-1]
    model = train.load_trained(cfg, run, "cpu")
    assert not model.training


def synthetic_run(cfg, run_id, **hp):
    """A copy of the U-Net run of fold 2021 under another name, with other settings."""
    from cropmap import runs
    exp = runs.load_experiments(Path(cfg["paths"]["work"]).parent / "experiments_synthetic.yaml")
    run = dict(runs.find(runs.expand(exp, cfg["years"], tiers=["demo"]), "loyo-unet-y2021-d123-b100-full-s0"))
    run["run_id"] = run_id
    run["hp"] = dict(run["hp"], **hp)
    return run


def test_the_log_and_the_history_show_how_the_gpu_is_used(result):
    cfg, a, b = result
    hist = pd.read_csv(cfg.path("runs", "loyo-unet-y2020-d123-b100-full-s0") / "history.csv")
    assert {"chips_per_second", "data_wait", "gpu_mem_gb", "val_seconds", "save_seconds", "top_share"} <= set(hist.columns)
    assert hist["data_wait"].between(0, 1).all() and (hist["chips_per_second"] > 0).all()
    rec = json.load(open(cfg.path("runs", "loyo-unet-y2020-d123-b100-full-s0") / "run.json"))
    start = rec["starts"][0]
    assert start["from_epoch"] == 0 and "torch" in start["packages"] and start["host"] and rec["commit"] == start["commit"]
    assert rec["passes_per_epoch"] == 1


def test_the_state_to_continue_is_not_written_in_every_epoch(result, monkeypatch):
    cfg, a, b = result
    from cropmap import train
    saved = []
    real = train.save_atomic
    monkeypatch.setattr(train, "save_atomic", lambda obj, path: (saved.append(path.name), real(obj, path))[1])
    log = []
    assert train.train_run(cfg, synthetic_run(cfg, "throttle-test", epochs=3, patience=3), log=log.append) == "done"
    assert "last.pt" not in saved and "best.pt" in saved            # three short epochs: far less than 15 minutes
    assert "data wait" in log[-1] and "chips/s" in log[-1]
    saved.clear()
    run = synthetic_run(cfg, "throttle-test-0", epochs=3, patience=3, checkpoint_minutes=0)
    assert train.train_run(cfg, run, log=log.append) == "done"
    assert saved.count("last.pt") == 2                              # after epoch 1 and 2, not after the last one


def test_a_damaged_checkpoint_does_not_block_the_run(result):
    cfg, a, b = result
    from cropmap import train
    run = synthetic_run(cfg, "damaged-test", epochs=2, patience=2)
    assert train.train_run(cfg, run, max_hours=1e-9, log=lambda *x: None) == "stopped"
    rd = cfg.path("runs", "damaged-test")
    (rd / "last.pt").write_bytes((rd / "last.pt").read_bytes()[:2000])          # the write was cut
    log = []
    assert train.train_run(cfg, run, log=log.append) == "done"
    assert any("last.pt cannot be read" in s for s in log) and (rd / "last.pt.damaged").exists()
    assert list(pd.read_csv(rd / "history.csv")["epoch"]) == [1, 2]
    assert len(json.load(open(rd / "run.json"))["starts"]) == 2                 # both starts are on record


def test_a_run_continues_only_with_the_chips_it_started_with(result):
    cfg, a, b = result
    from cropmap import train
    run = synthetic_run(cfg, "chips-test", epochs=2, patience=2)
    assert train.train_run(cfg, run, max_hours=1e-9, log=lambda *x: None) == "stopped"
    f = cfg.path("runs", "chips-test") / "chips_train.parquet"
    pd.read_parquet(f).iloc[1:].to_parquet(f, index=False)                      # as if the chip index was built again
    with pytest.raises(RuntimeError, match="the chips of this run changed"):
        train.train_run(cfg, run, log=lambda *x: None)


def test_a_small_set_makes_the_same_number_of_epochs(result):
    cfg, a, b = result
    from cropmap import train
    run = synthetic_run(cfg, "small-test", epochs=2, patience=2, min_steps=40, train_chips_per_year=4)
    assert train.train_run(cfg, run, log=lambda *x: None) == "done"
    rec = json.load(open(cfg.path("runs", "small-test") / "run.json"))
    assert rec["passes_per_epoch"] > 1 and rec["passes_per_epoch"] * 2 * rec["steps_per_epoch"] >= 40
    assert len(pd.read_csv(cfg.path("runs", "small-test") / "history.csv")) == 2


def test_maps_and_product_file(result):
    cfg, a, b = result
    root = Path(cfg["paths"]["work"]) / "products"
    for p in (a, b):
        meta = yaml.safe_load(open(root / p / "product.yaml"))
        assert meta["years"] == [2020, 2021] and meta["train_year"] is None
        assert meta["regions"] == {2020: ["07080208"], 2021: ["07100007"]}
        for y in (2020, 2021):
            with rasterio.open(root / p / "pred" / f"map13_{y}.tif") as M, \
                    rasterio.open(cfg.path("hls", f"stack_{y}.tif")) as S:
                m, valid = M.read(1), (S.read() != -9999).all(0)
            assert (m[valid] >= 1).all() and (m[valid] <= 13).all() and (m[~valid] == 0).all()


def test_pixel_classifier_reads_the_synthetic_spectra(result):
    """Classes have distinct spectra in the synthetic data, so the pixel classifier must be nearly right."""
    cfg, a, b = result
    s = pd.read_csv(Path(cfg["paths"]["work"]) / "comparisons" / "summary_products.csv")
    row = s[(s["product"] == a) & (s["region"] == "all") & (s["year"] == "unseen")].iloc[0]
    assert row["F1_corn"] > 95 and row["F1_soybean"] > 95 and row["n_years"] == 2


def test_network_learns_in_a_few_epochs(result):
    cfg, a, b = result
    s = pd.read_csv(Path(cfg["paths"]["work"]) / "comparisons" / "summary_products.csv")
    row = s[(s["product"] == b) & (s["region"] == "out") & (s["year"] == "all")].iloc[0]
    assert row["F1_corn"] > 60 and row["OA"] > 60


def test_evaluation_separates_seen_and_unseen_subbasins(result):
    cfg, a, b = result
    conf = pd.read_parquet(Path(cfg["paths"]["work"]) / "products" / b / "tables" / "confusion_huc12.parquet")
    assert set(conf["region"]) == {"in", "out"} and set(conf["stratum"]) == {"S3"}
    out = conf[(conf["region"] == "out") & (conf["year"] == 2020)]
    assert set(out["unit"].str[:8]) == {"07080208"}
    with rasterio.open(Path(cfg["paths"]["work"]) / "products" / b / "pred" / "map13_2020.tif") as M:
        n_valid = int((M.read(1) > 0).sum())
    assert int(conf[(conf["year"] == 2020) & (conf["subset"] == "R1")]["n"].sum()) == n_valid


def test_models_trained_on_the_public_chips(result):
    """The other regime: one run on single chip files, applied to every year."""
    cfg, a, b = result
    root = Path(cfg["paths"]["work"]) / "products"
    for model in ("lgbm", "unet"):
        p = f"conus22-{model}-d123-b100-full-s0"
        meta = yaml.safe_load(open(root / p / "product.yaml"))
        assert meta["years"] == [2018, 2019, 2020, 2021] and meta["train_year"] == 2022 and "regions" not in meta
        assert len(set(meta["runs"].values())) == 1
        rec = json.load(open(cfg.path("runs", f"conus22-{model}-all-d123-b100-full-s0") / "run.json"))
        assert rec["data"]["n_train"] > 20 and rec["data"]["n_val"] >= 5
    s = pd.read_csv(Path(cfg["paths"]["work"]) / "comparisons" / "summary_products.csv")
    row = s[(s["product"] == "conus22-lgbm-d123-b100-full-s0") & (s["region"] == "all") & (s["year"] == "unseen")].iloc[0]
    assert row["F1_corn"] > 90 and row["n_years"] == 4
    assert not ((s["product"].str.startswith("conus22")) & (s["region"] != "all")).any()   # no held-out subbasins


def test_weights_can_be_dropped_after_mapping(result):
    cfg, a, b = result
    from cropmap import queue, runs, train
    exp = runs.load_experiments(Path(cfg["paths"]["work"]).parent / "experiments_synthetic.yaml")
    all_runs = runs.expand(exp, cfg["years"], tiers=["demo"])
    run = runs.find(all_runs, "loyo-unet-y2021-d123-b100-full-s0")
    product = runs.products(all_runs, cfg["years"])[b]
    rd = cfg.path("runs", run["run_id"])
    assert queue.drop_weights(cfg, run, product, log=lambda *a: None) and not (rd / "best.pt").exists()
    assert runs.train_status(cfg, run) == "done"
    assert train.train_run(cfg, run, log=lambda *a: None) == "done" and not (rd / "best.pt").exists()   # not trained again
    with pytest.raises(FileNotFoundError, match="deleted after mapping"):
        train.load_trained(cfg, run, "cpu")
    assert queue.missing_maps(cfg, run, product) == []


def test_comparison_table(result):
    cfg, a, b = result
    t = pd.read_csv(Path(cfg["paths"]["work"]) / "comparisons" / f"compare__{a}.csv")
    assert set(t["region"]) == {"all", "in", "out"} and set(t["year"].astype(str)) == {"all", "unseen", "2020", "2021"}
    assert set(t["product_b"]) == {b, "conus22-lgbm-d123-b100-full-s0", "conus22-unet-d123-b100-full-s0"}
    assert np.isfinite(t["b_better_by"]).all() and (t["lo"] <= t["hi"]).all()
    assert set(t["verdict"]) <= {"a better", "b better", "equivalent", "inconclusive", "a better, within margin",
                                 "b better, within margin"}
