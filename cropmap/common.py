"""Constants and small helpers shared by the modules of cropmap."""
import json
import os
import platform
import socket
import subprocess
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

N_CLASSES = 13
N_BANDS = 6
CHIP = 224
NODATA = -9999
IGNORE = -1

# band names of TerraTorch for the six HLS bands, in the order of the stacks
BANDS = ["BLUE", "GREEN", "RED", "NIR_NARROW", "SWIR_1", "SWIR_2"]
S30_BANDS = ["B02", "B03", "B04", "B8A", "B11", "B12"]

# mean and standard deviation of each band in the HLS multi-temporal crop classification dataset
# (values of the released fine-tuning configuration, reflectance x 10000). One normalization for all models.
MEANS = np.array([494.905781, 815.239594, 924.335066, 2968.881459, 2634.621962, 1739.579917], dtype=np.float32)
STDS = np.array([284.925432, 357.84876, 575.566823, 896.601013, 951.900334, 921.407808], dtype=np.float32)

CLASSES = ("Natural vegetation", "Forest", "Corn", "Soybeans", "Wetlands", "Developed and barren", "Open water",
           "Winter wheat", "Alfalfa", "Fallow and idle cropland", "Cotton", "Sorghum", "Other")
CORN, SOY = 3, 4          # class codes 1..13

CLASS_COLORS = {
    0: (0, 0, 0), 1: (233, 255, 190), 2: (149, 206, 147), 3: (255, 212, 0), 4: (38, 115, 0), 5: (128, 179, 179),
    6: (156, 156, 156), 7: (77, 112, 163), 8: (168, 112, 0), 9: (255, 168, 227), 10: (191, 191, 122),
    11: (255, 38, 38), 12: (255, 158, 15), 13: (0, 175, 77),
}

# bits of the HLS Fmask layer: 1 cloud, 2 adjacent to cloud or shadow, 3 cloud shadow, 4 snow or ice
FMASK_UNCLEAR = 0b00011110
FMASK_NODATA = 255


def parse_years(s):
    """'2018-2025' or '2019,2020,2023' -> list of integers."""
    out = []
    for part in str(s).split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def load_grid(cfg):
    """Evaluation grid written by scripts/01_prepare_cdl.py: (transform, width, height, crs)."""
    import rasterio
    p = cfg.path("ref", "grid.json")
    if not p.exists():
        raise FileNotFoundError(f"{p} not found. Run scripts/01_prepare_cdl.py first, it defines the evaluation grid.")
    g = json.load(open(p))
    return rasterio.Affine(*g["transform"]), int(g["width"]), int(g["height"]), g["crs"]


def write_json(path, obj):
    """Write a JSON file through a temporary file, so that an interruption never leaves half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, default=str)
    os.replace(tmp, path)


def read_json(path, default=None):
    path = Path(path)
    if not path.exists():
        return default
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _git(args, root=None):
    """Output of a git command in the repository, or None when git cannot answer."""
    try:
        r = subprocess.run(["git", *args], cwd=root or Path(__file__).resolve().parents[1],
                           capture_output=True, text=True, timeout=30)
        return r.stdout.strip() if r.returncode == 0 else None
    except Exception:  # noqa: BLE001
        return None


def git_commit(root=None):
    """Version of the code that produced a result: short hash, with '+changed' when a tracked file differs.

    Inside a batch job the version is the one the job started with (CROPS_COMMIT, set by argon/job_start.sh):
    that is the code in memory, also when the folder was updated since. None outside a repository.
    """
    if root is None and os.environ.get("CROPS_COMMIT", "unknown") != "unknown":
        return os.environ["CROPS_COMMIT"]
    commit = _git(["rev-parse", "--short", "HEAD"], root)
    if not commit:
        return None
    changed = _git(["-c", "core.fileMode=false", "status", "--porcelain", "--untracked-files=no"], root)
    return commit + ("+changed" if changed else "")


def head_moved(root=None):
    """True when the code of the folder is no longer the version this batch job started with.

    A long job imports some modules late and can be started again after an interruption. If the folder
    was updated in between, old and new code would be mixed in one result. The queue asks this before
    every run and stops when the answer is yes.
    """
    start = os.environ.get("CROPS_COMMIT", "unknown").split("+")[0]
    if start == "unknown":
        return False
    now = _git(["rev-parse", "--short", "HEAD"], root)
    return bool(now) and now != start


def provenance():
    """Where, when and with what a result is made. One entry is kept for every start of a run."""
    packages = {}
    for name in ("torch", "torchvision", "terratorch", "segmentation-models-pytorch", "timm", "lightgbm", "numpy",
                 "rasterio"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            pass
    return dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), commit=git_commit(), job=os.environ.get("JOB_ID"),
                host=socket.gethostname(), python=platform.python_version(), packages=packages)


def normalize(x):
    """Standardize reflectance. x is a float32 array with the six bands on axis 0, for example (6, T, H, W)."""
    shape = [1] * x.ndim
    shape[0] = N_BANDS
    return (x - MEANS.reshape(shape)) / STDS.reshape(shape)
