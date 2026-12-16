"""The experiment matrix: experiments.yaml -> list of runs and map products.

A run is one training job, identified by run_id. A product is a set of annual maps, identified by
product_id. In the leave-one-year-out regime, the runs of the eight folds feed one product: the map
of year Y comes from the run that held out Y.
"""
from pathlib import Path
import copy

import yaml

from .common import read_json

ROOT = Path(__file__).resolve().parents[1]
HP_KEYS = ("epochs", "patience", "batch_size", "accumulate", "lr", "encoder_lr_mult", "weight_decay", "warmup_epochs",
           "amp", "class_weights", "select_metric", "train_chips_per_year", "val_fraction", "jitter", "workers",
           "stride", "predict_batch", "min_steps", "checkpoint_minutes", "full_resolution")
AXES = ("dates", "budget", "mode", "coords", "seed")
# The grid of a tier can also hold a training setting (a key of HP_KEYS, for example lr). Its value is then part of
# the name of the run. A tier with "maps: false" is trained only: its runs make no map and are not evaluated.


def load_experiments(path=None):
    path = Path(path) if path else ROOT / "experiments.yaml"
    return yaml.safe_load(open(path, encoding="utf-8"))


def _code(run):
    d = "d" + "".join(str(int(i) + 1) for i in run["dates"])
    b = f"b{int(round(float(run['budget']) * 100)):03d}"
    tl = "-tl" if run.get("coords") else ""
    settings = "".join(f"-{k}{v:g}" for k, v in (run.get("settings") or {}).items())
    return f"{d}-{b}-{run['mode']}{tl}-s{int(run['seed'])}{settings}"


def run_ids(run):
    regime = "fwd" if run.get("forward") else run["regime"]
    tag = f"{run['tag']}-" if run.get("tag") else ""
    fold = f"y{run['fold']}" if run.get("fold") else "all"
    if run["family"] == "released":
        return f"{tag}{regime}-{run['model']}", f"{tag}{regime}-{run['model']}"
    code = _code(run)
    return f"{tag}{regime}-{run['model']}-{fold}-{code}", f"{tag}{regime}-{run['model']}-{code}"


def _grid(grid):
    """Cartesian product of the values of a grid, as a list of dictionaries."""
    combos = [{}]
    for key, values in (grid or {}).items():
        combos = [dict(c, **{key: v}) for c in combos for v in values]
    return combos


def expand(exp, years, tiers=None, include_optional=False):
    """All runs of the selected tiers, in the order of experiments.yaml. Duplicates are dropped."""
    out, seen = [], set()
    for tname, tier in exp["tiers"].items():
        if tiers is not None and tname not in tiers:
            continue
        if tiers is None and tier.get("optional") and not include_optional:
            continue
        regime = exp["regimes"][tier["regime"]]
        folds = tier.get("folds")
        if tier["regime"] == "loyo":
            if folds in (None, "all"):
                folds = list(years)
            elif folds == "reduced":
                folds = list(exp["reduced_folds"])
        else:
            folds = [None]
        for model in tier["models"]:
            mdef = exp["models"][model]
            for combo in _grid(tier.get("grid")):
                for fold in folds:
                    hp = copy.deepcopy(exp["defaults"])
                    hp.update({k: v for k, v in mdef.items() if k in HP_KEYS})
                    hp.update(tier.get("overrides") or {})
                    settings = {k: v for k, v in combo.items() if k in HP_KEYS}
                    hp.update(settings)
                    run = dict(tier=tname, regime=tier["regime"], model=model, family=mdef["family"],
                               fold=fold, forward=bool(tier.get("forward")), tag=tier.get("tag"),
                               settings=settings, maps=bool(tier.get("maps", True)))
                    for axis in AXES:
                        run[axis] = combo.get(axis, hp.get(axis))
                    run["dates"] = [int(d) for d in run["dates"]]
                    if run["family"] in ("lgbm", "released"):
                        run["mode"], run["coords"] = "full", False
                    if tier["regime"] == "loyo":
                        run["test_block"] = regime["fold_blocks"][fold]
                        if run["forward"]:
                            run["train_years"] = [y for y in years if y < fold]
                        else:
                            run["train_years"] = [y for y in years if y != fold]
                    else:
                        run["test_block"], run["train_years"] = None, [regime["train_year"]]
                    run["train_year"] = regime.get("train_year")
                    run["hp"] = {k: hp[k] for k in HP_KEYS if k in hp}
                    run["model_def"] = copy.deepcopy(mdef)
                    run["run_id"], run["product_id"] = run_ids(run)
                    if run["run_id"] in seen:
                        continue
                    seen.add(run["run_id"])
                    out.append(run)
    return out


def products(runs, years):
    """product_id -> dict(years, runs={year: run_id}, regime, model, ...) for a list of runs."""
    out = {}
    for r in runs:
        p = out.setdefault(r["product_id"], dict(product_id=r["product_id"], regime=r["regime"], model=r["model"],
                                                 family=r["family"], tier=r["tier"], dates=r["dates"],
                                                 budget=r["budget"], mode=r["mode"], coords=r["coords"],
                                                 seed=r["seed"], forward=r["forward"],
                                                 train_year=r["train_year"], runs={}, blocks={}))
        if not r.get("maps", True):
            continue
        if r["regime"] == "loyo":
            p["runs"][int(r["fold"])] = r["run_id"]
            p["blocks"][int(r["fold"])] = r["test_block"]
        else:
            for y in years:
                p["runs"][int(y)] = r["run_id"]
    for p in out.values():
        p["years"] = sorted(p["runs"])
    return out


def run_dir(cfg, run_id):
    return cfg.path("runs", run_id)


def train_status(cfg, run):
    """'none', 'running', 'stopped', 'failed' or 'done' for the training of a run ('n/a' for a released checkpoint)."""
    if run["family"] == "released":
        return "n/a"
    s = read_json(run_dir(cfg, run["run_id"]) / "status.json")
    return s.get("state", "none") if s else "none"


def map_path(cfg, product_id, year):
    return Path(cfg["paths"]["work"]) / "products" / product_id / "pred" / f"map13_{year}.tif"


def find(runs, run_id):
    for r in runs:
        if r["run_id"] == run_id:
            return r
    raise KeyError(f"run {run_id} is not in the experiment matrix. List the runs with scripts/22_run_queue.py --list")
