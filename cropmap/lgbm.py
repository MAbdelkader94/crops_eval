"""Pixel baseline: gradient boosted trees (LightGBM) on the band values of single pixels.

The classifier sees one pixel at a time: the six bands of each date and, optionally, two indices per
date (NDVI and LSWI). It has no spatial context and no pretraining, so it shows what the spectral and
seasonal signal alone gives. It is trained on pixels sampled from the same chips as the networks.

    <work>/runs/<run_id>/model.txt      the trees of the best iteration on the validation pixels
    <work>/runs/<run_id>/status.json, run.json, history.csv   as for the networks
"""
import time

import numpy as np
import pandas as pd

from . import runs
from .common import N_BANDS, N_CLASSES, NODATA, provenance, read_json, write_json

EARLY_STOP = 30                      # iterations without improvement on the validation pixels


def features(x, dates, with_indices=True):
    """Feature table of N pixels.

    x      int16 (18, N), three dates by six bands, date after date
    dates  indices of the dates that are used
    Returns float32 (N, F) with F = 6 or 8 values per date: blue, green, red, NIR, SWIR1, SWIR2, NDVI, LSWI.
    """
    n_dates = x.shape[0] // N_BANDS
    v = x.reshape(n_dates, N_BANDS, -1)[list(dates)].astype(np.float32)        # (T, 6, N)
    cols = [v.reshape(-1, v.shape[-1])]
    if with_indices:
        red, nir, sw1 = v[:, 2], v[:, 3], v[:, 4]

        def ratio(a, b):
            d = a + b
            return np.divide(a - b, d, out=np.zeros_like(d), where=np.abs(d) > 1.0)

        cols += [ratio(nir, red), ratio(nir, sw1)]
    return np.ascontiguousarray(np.concatenate(cols).T)


def feature_names(dates, with_indices=True):
    names = [f"d{d + 1}_{b}" for d in dates for b in ("blue", "green", "red", "nir", "swir1", "swir2")]
    if with_indices:
        names += [f"d{d + 1}_ndvi" for d in dates] + [f"d{d + 1}_lswi" for d in dates]
    return names


def sample_pixels(ds, dates, n_per_chip, rng):
    """Labelled pixels of the chips of a dataset: (x int16 (18, N), y int64 (N,) classes 0..12)."""
    xs, ys = [], []
    sel = [d * N_BANDS + b for d in dates for b in range(N_BANDS)]
    for i in range(len(ds)):
        img, lab = ds.raw(i)
        ok = (lab > 0) & (img[sel] != NODATA).all(0)
        idx = np.flatnonzero(ok.ravel())
        if idx.size == 0:
            continue
        if idx.size > n_per_chip:
            idx = rng.choice(idx, size=n_per_chip, replace=False)
        xs.append(img.reshape(img.shape[0], -1)[:, idx])
        ys.append(lab.ravel()[idx].astype(np.int64) - 1)
    if not xs:
        raise RuntimeError("no labelled pixel in the chips")
    return np.concatenate(xs, axis=1), np.concatenate(ys)


def train_run(cfg, run, max_hours=0, log=print, **_):
    """Train the pixel classifier of one run. The training is short and starts again when interrupted."""
    import lightgbm as lgb
    from .train import confusion_np, make_datasets, scores
    rd = runs.run_dir(cfg, run["run_id"])
    rd.mkdir(parents=True, exist_ok=True)
    if read_json(rd / "status.json", {}).get("state") == "done" and (rd / "model.txt").exists():
        log(f"{run['run_id']}: already done")
        return "done"
    t0 = time.time()
    write_json(rd / "status.json", dict(state="running", epoch=0, best=None))
    mdef = run["model_def"]
    ds_tr, ds_va, weights, info = make_datasets(cfg, run)
    rng = np.random.default_rng([41, int(run["fold"] or 0), int(run["seed"])])
    n_px, with_idx = int(mdef.get("pixels_per_chip", 300)), bool(mdef.get("indices_features", True))
    x_tr, y_tr = sample_pixels(ds_tr, run["dates"], n_px, rng)
    x_va, y_va = sample_pixels(ds_va, run["dates"], n_px, rng)
    f_tr, f_va = features(x_tr, run["dates"], with_idx), features(x_va, run["dates"], with_idx)
    w = np.asarray(weights, dtype=np.float32) if weights is not None else None
    params = dict(mdef.get("params") or {})
    n_rounds = int(params.pop("n_estimators", 400))
    params.update(objective="multiclass", num_class=N_CLASSES, seed=int(run["seed"]), verbose=-1)
    names = feature_names(run["dates"], with_idx)
    d_tr = lgb.Dataset(f_tr, y_tr, weight=None if w is None else w[y_tr], feature_name=names)
    d_va = lgb.Dataset(f_va, y_va, weight=None if w is None else w[y_va], reference=d_tr)
    log(f"{run['run_id']}: {f_tr.shape[0]:,} training and {f_va.shape[0]:,} validation pixels, {f_tr.shape[1]} features")
    evals = {}
    booster = lgb.train(params, d_tr, num_boost_round=n_rounds, valid_sets=[d_va], valid_names=["val"],
                        callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False), lgb.record_evaluation(evals)])
    best_it = booster.best_iteration or booster.current_iteration()
    pred = booster.predict(f_va, num_iteration=best_it).argmax(1)
    val = scores(confusion_np(pred, y_va))
    booster.save_model(str(rd / "model.txt"), num_iteration=best_it)
    loss = evals["val"]["multi_logloss"]
    pd.DataFrame({"epoch": np.arange(1, len(loss) + 1), "val_loss": loss}).to_csv(rd / "history.csv", index=False)
    gain = booster.feature_importance(importance_type="gain", iteration=best_it)
    pd.DataFrame({"feature": names, "gain": gain}).sort_values("gain", ascending=False).to_csv(
        rd / "feature_importance.csv", index=False)
    start = provenance()
    write_json(rd / "run.json", dict(run, data=dict(info, n_train_pixels=int(f_tr.shape[0]), n_val_pixels=int(f_va.shape[0])),
                                     class_weights=weights, features=names, best_iteration=int(best_it),
                                     validation=val, commit=start["commit"], starts=[start]))
    metric = run["hp"]["select_metric"]
    write_json(rd / "status.json", dict(state="done", epoch=int(best_it), best=val[metric],
                                        hours=round((time.time() - t0) / 3600, 3)))
    log(f"{run['run_id']}: {best_it} iterations, val {metric} {val[metric]:.4f}, {(time.time() - t0) / 60:.1f} min")
    return "done"


def load_trained(cfg, run):
    import lightgbm as lgb
    p = runs.run_dir(cfg, run["run_id"]) / "model.txt"
    if not p.exists():
        raise FileNotFoundError(f"{p} not found. Train the run first.")
    return lgb.Booster(model_file=str(p))


def predict_block(booster, block, valid, dates, with_indices=True, chunk=2_000_000):
    """Classes 1..13 of the valid pixels of a block (0 elsewhere).

    block  int16 (18, H, W)
    valid  boolean (H, W)
    """
    out = np.zeros(valid.shape, dtype=np.uint8)
    idx = np.flatnonzero(valid.ravel())
    flat = block.reshape(block.shape[0], -1)
    res = out.ravel()
    for k in range(0, idx.size, chunk):
        part = idx[k:k + chunk]
        res[part] = booster.predict(features(flat[:, part], dates, with_indices)).argmax(1).astype(np.uint8) + 1
    return out
