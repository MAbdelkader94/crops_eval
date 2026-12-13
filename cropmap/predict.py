"""Wall-to-wall maps of a product.

One protocol for every model. The yearly HLS stack is read in blocks. A window of 224 pixels moves
over the block with a step of `stride` pixels, the class probabilities of the windows that cover a
pixel are averaged, and the class with the largest mean probability is written. The windows sit on
one lattice for the whole domain, so the result does not depend on the block size. The pixel
classifier needs no window and is applied pixel by pixel.

A pixel gets a class only where the three dates have reflectance, also for models that use fewer
dates. All products of one year therefore cover the same pixels and can be compared pixel by pixel.

    <work>/products/<product_id>/pred/map13_<year>.tif    uint8, classes 1..13, 0 = no data
    <work>/products/<product_id>/product.yaml             what the evaluation needs to know about the product
"""
import time
from pathlib import Path

import numpy as np
import yaml

from . import runs, splits
from .common import CHIP, CLASSES, MEANS, N_BANDS, N_CLASSES, NODATA, STDS, git_commit, load_grid

BLOCK = 2016                          # 9 windows of 224 pixels


# ------------------------------------------------------------------ reading
def read_padded(src, r0, c0, h, w, fill, indexes=None):
    """Window of a raster that may reach beyond its edges. Returns (bands, h, w) filled with `fill` outside."""
    from rasterio.windows import Window
    n = src.count if indexes is None else len(indexes)
    out = np.full((n, h, w), fill, dtype=src.dtypes[0])
    ra, rb = max(r0, 0), min(r0 + h, src.height)
    ca, cb = max(c0, 0), min(c0 + w, src.width)
    if rb > ra and cb > ca:
        out[:, ra - r0:rb - r0, ca - c0:cb - c0] = src.read(indexes, window=Window(ca, ra, cb - ca, rb - ra))
    return out


def window_offsets(extent, size, stride):
    """Offsets of the windows along one axis of a block of `extent` pixels."""
    return list(range(0, extent - size + 1, stride))


# ------------------------------------------------------------------ networks
class NetPredictor:
    """Applies a network to a block that includes a margin of size - stride pixels on each side."""

    def __init__(self, model, run, device, size=CHIP):
        import torch
        self.torch = torch
        self.model = model.to(device).eval()
        self.device = torch.device(device)
        self.size, self.stride = size, int(run["hp"]["stride"])
        if size % self.stride:
            raise ValueError(f"stride {self.stride} must divide the window of {size} pixels")
        self.margin = size - self.stride
        self.dates = list(run["dates"])
        self.batch = int(run["hp"]["predict_batch"])
        self.amp = bool(run["hp"].get("amp", True)) and self.device.type == "cuda"
        self.coords = bool(run.get("coords"))
        self.mean = torch.tensor(MEANS, device=self.device).view(1, N_BANDS, 1, 1, 1)
        self.std = torch.tensor(STDS, device=self.device).view(1, N_BANDS, 1, 1, 1)
        self.n_windows = 0

    def __call__(self, block, valid, coords=None):
        """Classes 1..13 of the inner part of the block (0 where not valid).

        block   int16 (18, H + 2 margin, W + 2 margin)
        valid   boolean, same height and width, True where the three dates have reflectance
        coords  optional function (rows, cols) -> (temporal (n, T, 2), location (n, 2)) for the windows
        """
        torch = self.torch
        s, m = self.size, self.margin
        hh, ww = valid.shape
        inner = (slice(m, hh - m), slice(m, ww - m)) if m else (slice(None), slice(None))
        out = np.zeros(valid[inner].shape, dtype=np.uint8)
        if not valid[inner].any():
            return out
        wins = [(r, c) for r in window_offsets(hh, s, self.stride) for c in window_offsets(ww, s, self.stride)
                if valid[r:r + s, c:c + s].any()]
        blk = torch.from_numpy(block).to(self.device)
        n_dates = block.shape[0] // N_BANDS
        acc = torch.zeros((N_CLASSES, hh, ww), dtype=torch.float32, device=self.device)
        with torch.no_grad():
            for k in range(0, len(wins), self.batch):
                part = wins[k:k + self.batch]
                x = torch.stack([blk[:, r:r + s, c:c + s] for r, c in part])               # (n, 18, s, s)
                x = x.view(len(part), n_dates, N_BANDS, s, s)[:, self.dates].permute(0, 2, 1, 3, 4)
                bad = (x == NODATA).any(dim=1).any(dim=1)                                  # (n, s, s)
                x = ((x.float() - self.mean) / self.std).masked_fill(bad[:, None, None], 0.0)
                kw = {}
                if self.coords and coords is not None:
                    tc, lc = coords([r for r, _ in part], [c for _, c in part])
                    kw = dict(temporal_coords=torch.as_tensor(tc, dtype=torch.float32, device=self.device),
                              location_coords=torch.as_tensor(lc, dtype=torch.float32, device=self.device))
                with torch.autocast(device_type=self.device.type, enabled=self.amp):
                    logits = self.model(x, **kw)
                prob = torch.softmax(logits.float(), dim=1)
                for j, (r, c) in enumerate(part):
                    acc[:, r:r + s, c:c + s] += prob[j]
        self.n_windows += len(wins)
        lab = (acc[(slice(None),) + inner].argmax(0) + 1).to(torch.uint8).cpu().numpy()
        lab[~valid[inner]] = 0
        return lab


def window_coords(obs_block, dates, year, transform, crs, r0, c0, size=CHIP):
    """Function that gives the dates and the location of windows of a block, for models that take them.

    obs_block  int16 (3, H, W) day of year of the three dates in the block (0 = no data)
    r0, c0     row and column of the upper left corner of the block in the grid (can be negative)
    """
    from rasterio.warp import transform as warp
    from .datasets import DEFAULT_DOY

    def fn(rows, cols):
        tc = np.zeros((len(rows), len(dates), 2), dtype=np.float32)
        xs, ys = [], []
        for i, (r, c) in enumerate(zip(rows, cols)):
            for j, d in enumerate(dates):
                v = obs_block[d, r:r + size, c:c + size]
                v = v[v > 0]
                tc[i, j] = (year, (float(np.median(v)) if v.size else DEFAULT_DOY[d]) - 1.0)
            xs.append(transform.c + (c0 + c + size / 2) * transform.a)
            ys.append(transform.f + (r0 + r + size / 2) * transform.e)
        lon, lat = warp(crs, "EPSG:4326", xs, ys)
        return tc, np.stack([lat, lon], axis=1).astype(np.float32)

    return fn


# ------------------------------------------------------------------ one year
def load_predictor(cfg, run, device=None):
    """Object that turns a block of the stack into classes: a network or the pixel classifier."""
    if run["family"] == "lgbm":
        from . import lgbm
        return lgbm.load_trained(cfg, run)
    import torch
    from . import models
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if run["family"] == "released":
        ckpt = models.released_checkpoint(cfg, run["model_def"])
        model = models.build(run, len(run["dates"]), checkpoint=ckpt, device=device)
    else:
        from .train import load_trained
        model = load_trained(cfg, run, device)
    return NetPredictor(model, run, device)


def predict_year(cfg, run, year, out_path, predictor=None, device=None, block=BLOCK, log=print):
    """Map of one year with the model of one run. Returns the path of the map."""
    import rasterio
    from rasterio.windows import Window
    from hlseval import grid as hgrid
    t, w, h, crs = load_grid(cfg)
    stack_p = cfg.path("hls", f"stack_{year}.tif")
    if not stack_p.exists():
        raise FileNotFoundError(f"{stack_p} not found. Run scripts/10_hls_stacks.py --years {year}")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    predictor = predictor or load_predictor(cfg, run, device)
    is_net = isinstance(predictor, NetPredictor)
    if is_net:
        predictor.n_windows = 0
    margin = predictor.margin if is_net else 0
    use_coords = is_net and predictor.coords
    obs_p = cfg.path("hls", f"obs_{year}.tif")
    tmp = out_path.with_suffix(".part.tif")
    t0, counts = time.time(), np.zeros(N_CLASSES + 1, dtype=np.int64)
    with rasterio.open(stack_p) as S, rasterio.open(tmp, "w", **hgrid.write_profile(t, w, h, crs)) as dst:
        if (S.width, S.height) != (w, h):
            raise RuntimeError(f"{stack_p} is not on the evaluation grid ({S.width} x {S.height}, expected {w} x {h})")
        O = rasterio.open(obs_p) if (use_coords and obs_p.exists()) else None
        for r0 in range(0, h, block):
            for c0 in range(0, w, block):
                blk = read_padded(S, r0 - margin, c0 - margin, block + 2 * margin, block + 2 * margin, NODATA)
                valid = (blk != NODATA).all(0)
                if not valid.any():
                    continue
                if is_net:
                    coords = None
                    if O is not None:
                        obs = read_padded(O, r0 - margin, c0 - margin, block + 2 * margin, block + 2 * margin, 0,
                                          indexes=[1, 2, 3])
                        coords = window_coords(obs, run["dates"], year, t, crs, r0 - margin, c0 - margin)
                    lab = predictor(blk, valid, coords)
                else:
                    from . import lgbm
                    lab = lgbm.predict_block(predictor, blk, valid, run["dates"],
                                             bool(run["model_def"].get("indices_features", True)))
                hh, ww = min(block, h - r0), min(block, w - c0)
                dst.write(lab[:hh, :ww], 1, window=Window(c0, r0, ww, hh))
                counts += np.bincount(lab[:hh, :ww].ravel(), minlength=N_CLASSES + 1)
        if O is not None:
            O.close()
        dst.update_tags(run_id=run["run_id"], product_id=run["product_id"], year=str(year), commit=str(git_commit()))
    tmp.replace(out_path)
    dt = time.time() - t0
    extra = f", {predictor.n_windows / max(dt, 1e-6):.0f} windows/s" if is_net else ""
    n_valid = int(counts[1:].sum())
    # the two largest classes of the map: a map that is one class only is seen at once in the log
    top = ", ".join(f"{CLASSES[k - 1]} {100 * counts[k] / max(n_valid, 1):.0f}%" for k in np.argsort(-counts[1:])[:2] + 1)
    log(f"{run['product_id']} {year}: {n_valid:,} pixels in {dt / 60:.1f} min{extra} | {top}")
    return out_path


# ------------------------------------------------------------------ products
def product_label(product, exp):
    m, r = exp["models"][product["model"]], exp["regimes"][product["regime"]]
    parts = [m.get("label", product["model"]), r.get("label", product["regime"])]
    if product.get("forward"):
        parts.append("trained on earlier years only")
    if list(product["dates"]) != [0, 1, 2]:
        parts.append("dates " + "+".join(str(d + 1) for d in product["dates"]))
    if float(product["budget"]) < 1:
        parts.append(f"{float(product['budget']) * 100:g}% of the chips")
    if product["mode"] != "full":
        parts.append("frozen encoder")
    if product.get("coords"):
        parts.append("with dates and location")
    if int(product["seed"]):
        parts.append(f"seed {product['seed']}")
    return ", ".join(parts)


def write_product_yaml(cfg, product, exp):
    """Write products/<id>/product.yaml with the years that have a map."""
    base = Path(cfg["paths"]["work"]) / "products" / product["product_id"]
    years = [int(y) for y in product["years"] if runs.map_path(cfg, product["product_id"], y).exists()]
    meta = dict(product=product["product_id"], label=product_label(product, exp), years=years,
                train_year=product.get("train_year"), regime=product["regime"], model=product["model"],
                dates=[int(d) for d in product["dates"]], budget=float(product["budget"]), mode=product["mode"],
                coords=bool(product["coords"]), seed=int(product["seed"]),
                runs={int(y): r for y, r in product["runs"].items()})
    if product["regime"] == "loyo":
        meta["regions"] = splits.regions_by_year(product, splits.load_blocks(cfg))
    base.mkdir(parents=True, exist_ok=True)
    with open(base / "product.yaml", "w", encoding="utf-8") as fh:
        yaml.safe_dump(meta, fh, sort_keys=False)
    return meta


def years_of_run(run, product):
    """Years of the product that are mapped with this run."""
    return sorted(int(y) for y, rid in product["runs"].items() if rid == run["run_id"])
