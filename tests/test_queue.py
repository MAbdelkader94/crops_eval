"""Two batch jobs never work on the same run."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hlseval.config import Config  # noqa: E402
from cropmap import queue  # noqa: E402


@pytest.fixture(autouse=True)
def code_not_updated(monkeypatch):
    """These tests are about the claim of a run. The stop after an update of the code is tested in test_safety."""
    monkeypatch.setattr(queue, "head_moved", lambda: False)


def make(tmp_path):
    cfg = Config({"paths": {"work": str(tmp_path), "runs": "runs"}})
    return cfg, dict(run_id="loyo-unet-y2023-d123-b100-full-s0", product_id="p", family="smp")


def test_no_job_id_no_claim(tmp_path, monkeypatch):
    monkeypatch.delenv("JOB_ID", raising=False)
    cfg, run = make(tmp_path)
    assert queue.claim(cfg, run) is None
    assert not (tmp_path / "runs" / run["run_id"] / "claim.txt").exists()


def test_a_run_belongs_to_the_first_live_job(tmp_path):
    cfg, run = make(tmp_path)
    live = {"101"}
    alive = lambda j: j in live  # noqa: E731
    assert queue.claim(cfg, run, "101", alive) is None                 # first job takes the run
    assert queue.claim(cfg, run, "102", alive) == "101"                # second job is told who has it
    assert queue.claim(cfg, run, "101", alive) is None                 # the same job after a restart
    assert (tmp_path / "runs" / run["run_id"] / "claim.txt").read_text() == "101"
    live.clear()                                                       # job 101 ended
    assert queue.claim(cfg, run, "102", alive) is None
    assert (tmp_path / "runs" / run["run_id"] / "claim.txt").read_text() == "102"


def test_job_id_comes_from_the_scheduler(tmp_path, monkeypatch):
    cfg, run = make(tmp_path)
    monkeypatch.setenv("JOB_ID", "7")
    assert queue.claim(cfg, run, alive=lambda j: True) is None
    monkeypatch.setenv("JOB_ID", "8")
    assert queue.claim(cfg, run, alive=lambda j: True) == "7"


def test_queue_leaves_a_claimed_run_alone(tmp_path, monkeypatch):
    cfg, run = make(tmp_path)
    queue.claim(cfg, run, "55", lambda j: True)
    monkeypatch.setenv("JOB_ID", "56")
    monkeypatch.setattr(queue, "job_alive", lambda j: True)
    monkeypatch.setattr(queue, "train_one", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not train")))
    log = []
    left = queue.run_queue(cfg, {}, [run], {"p": {}}, log=log.append)
    assert left == 1 and "job 55 is working on it" in log[0]


def test_without_qstat_a_claim_does_not_block():
    assert queue.job_alive("123456789") is False                       # no scheduler on this machine
