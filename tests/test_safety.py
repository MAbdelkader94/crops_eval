"""Small guards of a long campaign: the version of the code, failed runs, checkpoints, what counts as evaluated."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hlseval.config import Config  # noqa: E402
from cropmap import common, queue, splits  # noqa: E402


def load_script(name):
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), ROOT / "scripts" / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make(tmp_path):
    cfg = Config({"paths": {"work": str(tmp_path), "runs": "runs"}})
    return cfg, dict(run_id="loyo-unet-y2023-d123-b100-full-s0", product_id="p", family="smp")


# ------------------------------------------------------------------ version of the code
def test_a_job_keeps_the_version_it_started_with(monkeypatch):
    monkeypatch.setenv("CROPS_COMMIT", "abc1234+changed")
    assert common.git_commit() == "abc1234+changed"
    monkeypatch.setattr(common, "_git", lambda args, root=None: "abc1234")
    assert common.head_moved() is False                                 # the folder still has that version
    monkeypatch.setattr(common, "_git", lambda args, root=None: "def5678")
    assert common.head_moved() is True                                  # the folder was updated
    monkeypatch.setattr(common, "_git", lambda args, root=None: None)
    assert common.head_moved() is False                                 # git gives no answer: nothing is claimed
    monkeypatch.setenv("CROPS_COMMIT", "unknown")
    assert common.head_moved() is False
    monkeypatch.delenv("CROPS_COMMIT")
    assert common.head_moved() is False                                 # outside a batch job


def test_a_changed_file_marks_the_version(tmp_path, monkeypatch):
    monkeypatch.delenv("CROPS_COMMIT", raising=False)
    git = ["git", "-c", "user.name=test", "-c", "user.email=test@example.org"]
    (tmp_path / "a.txt").write_text("1\n")
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", "first"]):
        assert subprocess.run([*git, *args], cwd=tmp_path, capture_output=True).returncode == 0
    clean = common.git_commit(tmp_path)
    assert clean and "+" not in clean
    (tmp_path / "a.txt").write_text("2\n")
    assert common.git_commit(tmp_path) == clean + "+changed"
    (tmp_path / "new.txt").write_text("a file that git does not track changes nothing\n")
    (tmp_path / "a.txt").write_text("1\n")
    assert common.git_commit(tmp_path) == clean


def test_the_queue_stops_when_the_code_was_updated(tmp_path, monkeypatch):
    cfg, run = make(tmp_path)
    second = dict(run, run_id="second")
    answers = iter([False, True])
    monkeypatch.delenv("JOB_ID", raising=False)
    monkeypatch.setattr(queue, "head_moved", lambda: next(answers))
    trained = []
    monkeypatch.setattr(queue, "train_one", lambda cfg, run, **k: trained.append(run["run_id"]) or "stopped")
    log = []
    left = queue.run_queue(cfg, {}, [run, second], {"p": {}}, do_predict=False, log=log.append)
    assert trained == [run["run_id"]] and left == 2                     # the first is not finished, the second not started
    assert "the code of this folder changed since this job started" in log[-1]


def test_provenance_names_the_packages(monkeypatch):
    monkeypatch.setenv("CROPS_COMMIT", "abc1234")
    p = common.provenance()
    assert p["commit"] == "abc1234"
    assert {"time", "commit", "job", "host", "python", "packages"} <= set(p)
    assert "numpy" in p["packages"]


# ------------------------------------------------------------------ runs that fail
def test_a_failed_training_is_shown_as_failed(tmp_path, monkeypatch):
    cfg, run = make(tmp_path)
    monkeypatch.setenv("JOB_ID", "91")
    monkeypatch.setattr(queue, "job_alive", lambda j: False)
    monkeypatch.setattr(queue, "head_moved", lambda: False)

    def crash(*a, **k):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(queue, "train_one", crash)
    log = []
    assert queue.run_queue(cfg, {}, [run], {"p": {}}, log=log.append) == 1
    status = json.load(open(tmp_path / "runs" / run["run_id"] / "status.json"))
    assert status["state"] == "failed" and status["error"] == "RuntimeError: CUDA out of memory" and status["job"] == "91"
    assert "FAILED in training" in log[0]


def test_a_failed_map_keeps_the_training_done(tmp_path, monkeypatch):
    monkeypatch.setenv("JOB_ID", "92")                                  # the tests can run inside a batch job
    cfg, run = make(tmp_path)
    rd = tmp_path / "runs" / run["run_id"]
    rd.mkdir(parents=True)
    (rd / "status.json").write_text(json.dumps(dict(state="done", epoch=12, best=0.6)))
    queue.mark_failed(cfg, run, FileNotFoundError("best.pt"), key="map_error")
    status = json.load(open(rd / "status.json"))
    assert status["state"] == "done" and status["map_error"].startswith("FileNotFoundError")
    queue.clear_map_error(cfg, run)                                     # the next attempt made the maps
    assert json.load(open(rd / "status.json")) == dict(state="done", epoch=12, best=0.6, job="92")


def test_a_queue_started_by_hand_respects_a_live_job(tmp_path, monkeypatch):
    cfg, run = make(tmp_path)
    queue.claim(cfg, run, "55", lambda j: True)
    monkeypatch.delenv("JOB_ID", raising=False)
    assert queue.claim(cfg, run, alive=lambda j: True) == "55"          # job 55 is alive
    assert queue.claim(cfg, run, alive=lambda j: False) is None         # job 55 ended
    assert (tmp_path / "runs" / run["run_id"] / "claim.txt").read_text() == "55"   # by hand nothing is reserved


# ------------------------------------------------------------------ checkpoints
def test_an_interrupted_write_keeps_the_old_checkpoint(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from cropmap import train
    f = tmp_path / "last.pt"
    train.save_atomic(dict(epoch=1), f)
    real = torch.save

    def cut(obj, path):
        Path(path).write_bytes(b"half a file")
        raise KeyboardInterrupt

    monkeypatch.setattr(torch, "save", cut)
    with pytest.raises(KeyboardInterrupt):
        train.save_atomic(dict(epoch=2), f)
    monkeypatch.setattr(torch, "save", real)
    assert torch.load(f, weights_only=False)["epoch"] == 1


def test_a_small_training_set_is_repeated_inside_the_epoch():
    pytest.importorskip("torch")
    from cropmap.train import passes_per_epoch
    hp = dict(epochs=40, accumulate=1, min_steps=1500)
    assert passes_per_epoch(hp, 656) == 1                               # 10,500 chips, batch 16: more than enough updates
    assert passes_per_epoch(hp, 6) == 7                                 # 1 % of the chips: 7 passes, 42 updates per epoch
    assert passes_per_epoch(dict(hp, accumulate=2), 13) == 7
    assert passes_per_epoch(dict(hp, min_steps=0), 6) == 1


# ------------------------------------------------------------------ labels of held-out units
def test_labels_of_held_out_units_are_named(tmp_path):
    cfg = Config({"paths": {"work": str(tmp_path), "units": "units"}})
    (tmp_path / "units").mkdir()
    pd.DataFrame(dict(index=[1, 2, 3, 5], huc12=["070802080101", "070802080102", "071000070101", "071000070201"])
                 ).to_csv(tmp_path / "units" / "huc12.csv", index=False)
    drop = splits.no_label_units(cfg, huc8=["07080208"], huc10=["0710000702"])
    assert drop[:6].tolist() == [False, True, True, False, False, True]  # index 0 = outside the domain, 4 is not used
    assert not drop[6:].any() and len(drop) == 2 ** 16                  # every value of the raster has an answer
    assert not splits.no_label_units(cfg).any()


def test_a_border_chip_teaches_nothing_about_the_held_out_unit(tmp_path):
    """Half of the chip lies in a held-out unit: its labels there become 'no data'."""
    pytest.importorskip("torch")
    rasterio = pytest.importorskip("rasterio")
    from cropmap import datasets
    cfg = Config({"paths": {"work": str(tmp_path), "units": "units", "hls": "hls", "ref": "ref"}})
    profile = dict(driver="GTiff", height=8, width=8, crs="EPSG:5070",
                   transform=rasterio.Affine(30, 0, 0, 0, -30, 0))
    for d in ("units", "hls", "ref"):
        (tmp_path / d).mkdir()
    unit = np.ones((8, 8), dtype=np.uint16)
    unit[:, 4:] = 2                                                     # right half: unit 2
    with rasterio.open(tmp_path / "units" / "huc12.tif", "w", count=1, dtype="uint16", **profile) as dst:
        dst.write(unit, 1)
    with rasterio.open(tmp_path / "ref" / "cdl13_2020.tif", "w", count=1, dtype="uint8", **profile) as dst:
        dst.write(np.full((8, 8), 3, dtype=np.uint8), 1)
    with rasterio.open(tmp_path / "hls" / "stack_2020.tif", "w", count=18, dtype="int16", **profile) as dst:
        dst.write(np.full((18, 8, 8), 500, dtype=np.int16))
    table = pd.DataFrame(dict(row=[0], col=[0], year=[2020]))
    plain = datasets.GridChips(table, cfg, size=8)
    assert (plain[0]["y"] == 2).all()                                   # class 3 is label 2
    drop = np.zeros(2 ** 16, dtype=bool)
    drop[2] = True
    masked = datasets.GridChips(table, cfg, size=8, no_label=drop)
    y = masked[0]["y"]
    assert (y[:, :4] == 2).all() and (y[:, 4:] == -1).all()
    assert (masked.raw(0)[1][:, 4:] == 0).all()                         # the pixel classifier reads raw(): same rule


# ------------------------------------------------------------------ step 00 and the evaluation
def test_the_domain_of_the_repository_is_not_downloaded_again():
    step00 = load_script("00_build_domain.py")
    assert step00.steps(None, ["huc8"]) == ["huc10", "huc12", "counties"]
    assert step00.steps(None, ["huc8", "huc10", "huc12", "counties"]) == []
    assert step00.steps(None, []) == ["huc8", "huc10", "huc12", "counties"]
    assert step00.steps("huc8", ["huc8"]) == ["huc8"]                   # asked for by name


def test_a_product_is_evaluated_again_when_it_got_new_maps(tmp_path, monkeypatch):
    step30 = load_script("30_evaluate_product.py")
    product = tmp_path / "p"
    (product / "pred").mkdir(parents=True)
    (product / "pred" / "map13_2020.tif").write_bytes(b"")
    (product / "pred" / "map13_2021.part.tif").write_bytes(b"")           # a map that is being written
    assert step30.map_years(product) == [2020]
    assert not step30.is_evaluated(product, ["03", "04"])
    step30.record_evaluation(product, [2020], ["03", "04"])
    assert step30.is_evaluated(product, ["03", "04"]) and step30.is_evaluated(product, ["03"])
    assert not step30.is_evaluated(product, ["03", "04", "05"])         # the other steps were not done yet
    step30.record_evaluation(product, [2020], ["05"])
    assert step30.is_evaluated(product, ["03", "04", "05"])
    (product / "pred" / "map13_2021.part.tif").rename(product / "pred" / "map13_2021.tif")
    assert not step30.is_evaluated(product, ["03"])                     # a new year: the tables are out of date
