"""Train and map the runs of the experiment matrix, one after the other.

Every step looks at what exists on disk and does only what is missing, so the queue can be stopped
and started again at any time, also with a time budget (--max-hours) that fits an interactive session.
"""
import os
import subprocess
import time

import pandas as pd

from . import runs
from .common import git_commit, head_moved, read_json, write_json


def job_alive(job_id):
    """True when the scheduler of the cluster (Grid Engine, qstat) still knows the job."""
    try:
        return subprocess.run(["qstat", "-j", str(job_id)], capture_output=True, timeout=120).returncode == 0
    except (OSError, subprocess.SubprocessError) as e:
        # without an answer the other job counts as ended. Said aloud, because two jobs could then take one run
        print(f"qstat gave no answer ({type(e).__name__}): job {job_id} is taken as ended", flush=True)
        return False


def claim(cfg, run, job_id=None, alive=None):
    """Reserve a run for this batch job. Returns the id of another live job that holds it, else None.

    Two jobs that select the same run would write to the same folder. A batch job has an id (JOB_ID):
    the first job that reaches a run writes its id to <run>/claim.txt, and a second job leaves the run
    alone as long as the first is known to the scheduler. The claim of a job that ended does not block,
    and neither does the claim of the same job after it was interrupted and started again. A queue that
    is started by hand (no JOB_ID) reserves nothing, but it also leaves the run of a live job alone.
    """
    job_id = str(job_id or os.environ.get("JOB_ID") or "")
    f = runs.run_dir(cfg, run["run_id"]) / "claim.txt"
    if f.exists():
        other = f.read_text().strip()
        if other and other != job_id and (alive or job_alive)(other):
            return other
    if job_id:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(job_id)
    return None


def mark_failed(cfg, run, error, key="error"):
    """Write the error of a run into its status.json, so that the list of runs shows it.

    A failed training gets the state 'failed' (the next attempt continues from the last finished epoch).
    A failed map keeps the state of the training, which is done: only the key map_error is added.
    """
    f = runs.run_dir(cfg, run["run_id"]) / "status.json"
    status = read_json(f, {}) or {}
    if key == "error":
        status["state"] = "failed"
    status[key] = f"{type(error).__name__}: {error}"[:500]
    status["job"] = os.environ.get("JOB_ID")
    f.parent.mkdir(parents=True, exist_ok=True)
    write_json(f, status)


def clear_map_error(cfg, run):
    """Forget the error of an earlier attempt once the maps of a run are complete."""
    f = runs.run_dir(cfg, run["run_id"]) / "status.json"
    status = read_json(f, {}) or {}
    if "map_error" in status:
        del status["map_error"]
        write_json(f, status)


def train_one(cfg, run, max_hours=0, device=None, log=print):
    """Train a run. Returns 'done', 'stopped' or 'n/a' (a released checkpoint has no training)."""
    if run["family"] == "released":
        return "n/a"
    if run["family"] == "lgbm":
        from . import lgbm
        return lgbm.train_run(cfg, run, log=log)
    from . import train
    return train.train_run(cfg, run, max_hours=max_hours, device=device, log=log)


def missing_maps(cfg, run, product, years=None, overwrite=False):
    """Years that this run has to map and that have no map yet."""
    from .predict import years_of_run
    todo = [y for y in years_of_run(run, product) if years is None or y in years]
    return [y for y in todo if overwrite or not runs.map_path(cfg, run["product_id"], y).exists()]


def predict_one(cfg, run, product, exp, years=None, device=None, overwrite=False, deadline=None, log=print):
    """Write the maps of a run that are missing. Returns True when none is left."""
    from . import predict
    todo = missing_maps(cfg, run, product, years, overwrite)
    predictor, left = None, 0
    for y in todo:
        if not cfg.path("hls", f"stack_{y}.tif").exists():
            log(f"{run['product_id']} {y}: no HLS stack, map skipped")
            left += 1
            continue
        if deadline and time.time() > deadline:
            return False
        predictor = predictor or predict.load_predictor(cfg, run, device)
        predict.predict_year(cfg, run, y, runs.map_path(cfg, run["product_id"], y), predictor=predictor, log=log)
        predict.write_product_yaml(cfg, product, exp)
    return left == 0


def drop_weights(cfg, run, product, log=print):
    """Delete the weights of a network once all its maps exist. The record of the run is kept.

    The weights of the large encoders take more than 1 GB per run. The maps are what the evaluation
    needs, and a run can be trained again from its record when its weights are needed.
    """
    from .common import write_json
    from .predict import years_of_run
    rd = runs.run_dir(cfg, run["run_id"])
    f = rd / "best.pt"
    if not f.exists() or not all(runs.map_path(cfg, run["product_id"], y).exists() for y in years_of_run(run, product)):
        return False
    size = f.stat().st_size / 1e9
    status = read_json(rd / "status.json", {})
    status["weights"] = "dropped"
    write_json(rd / "status.json", status)
    f.unlink()
    log(f"{run['run_id']}: weights deleted ({size:.1f} GB)")
    return True


def status_table(cfg, all_runs, prods):
    """One row per run: state of the training and maps written."""
    rows = []
    for r in all_runs:
        p = prods[r["product_id"]]
        from .predict import years_of_run
        ys = years_of_run(r, p)
        done = sum(runs.map_path(cfg, r["product_id"], y).exists() for y in ys)
        s = read_json(runs.run_dir(cfg, r["run_id"]) / "status.json", {}) or {}
        best = s.get("best")
        rows.append(dict(tier=r["tier"], run_id=r["run_id"], train=runs.train_status(cfg, r), epoch=s.get("epoch", ""),
                         best="" if best is None else f"{best:.3f}", hours=s.get("hours", ""), maps=f"{done}/{len(ys)}",
                         problem=(s.get("error") if s.get("state") == "failed"
                                  else s.get("map_error") or s.get("warning")) or ""))
    return pd.DataFrame(rows)


def product_table(cfg, prods):
    """One row per product: maps written and whether the evaluation tables exist."""
    from pathlib import Path
    rows = []
    for pid, p in prods.items():
        base = Path(cfg["paths"]["work"]) / "products" / pid
        done = sum(runs.map_path(cfg, pid, y).exists() for y in p["years"])
        ev = read_json(base / "tables" / "evaluated.json", {}) or {}
        have = [int(y) for y in p["years"] if runs.map_path(cfg, pid, y).exists()]
        state = "" if not ev else ("yes" if ev.get("years") == have else f"{len(ev.get('years', []))} years, maps changed")
        rows.append(dict(product_id=pid, tier=p["tier"], maps=f"{done}/{len(p['years'])}", evaluated=state))
    return pd.DataFrame(rows)


def run_queue(cfg, exp, selected, prods, max_hours=0, device=None, do_train=True, do_predict=True, years=None,
              drop=False, log=print):
    """Train and map the selected runs in order. Returns the number of runs that are not finished."""
    t0 = time.time()
    deadline = t0 + max_hours * 3600 if max_hours else None
    open_runs = 0
    for k, run in enumerate(selected):
        if deadline and time.time() > deadline:
            log(f"time budget reached, {len(selected) - k} runs not started. Run the same command again to continue.")
            return open_runs + len(selected) - k
        if head_moved():
            log(f"the code of this folder changed since this job started (it started with {git_commit()}). The job "
                f"stops here, so that no result mixes two versions. {len(selected) - k} runs not started. "
                f"Submit the same command again.")
            return open_runs + len(selected) - k
        other = claim(cfg, run)
        if other:
            log(f"{run['run_id']}: job {other} is working on it, left alone")
            open_runs += 1
            continue
        state = runs.train_status(cfg, run)
        if do_train and state not in ("done", "n/a"):
            left = max((deadline - time.time()) / 3600, 0.01) if deadline else 0
            try:
                state = train_one(cfg, run, max_hours=left, device=device, log=log)
            except Exception as e:  # noqa: BLE001  one failed run must not stop the queue
                log(f"{run['run_id']}: FAILED in training: {type(e).__name__}: {e}")
                mark_failed(cfg, run, e)
                open_runs += 1
                continue
        if state not in ("done", "n/a"):
            open_runs += 1
            continue
        if do_predict:
            try:
                if not predict_one(cfg, run, prods[run["product_id"]], exp, years, device, deadline=deadline, log=log):
                    open_runs += 1
                else:
                    clear_map_error(cfg, run)
                    if drop and years is None:
                        drop_weights(cfg, run, prods[run["product_id"]], log=log)
            except Exception as e:  # noqa: BLE001
                log(f"{run['run_id']}: FAILED in mapping: {type(e).__name__}: {e}")
                mark_failed(cfg, run, e, key="map_error")
                open_runs += 1
    return open_runs
