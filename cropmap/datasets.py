"""Chips as tensors.

Two sources give samples of the same form:

    GridChips    windows of the yearly HLS stacks and of the benchmark on the evaluation grid (Iowa)
    FolderChips  the public HLS multi-temporal crop classification dataset (CONUS, 2022)

A sample is a dictionary with
    x      float32 (6, T, 224, 224), standardized reflectance, 0 where there is no data
    y      int64 (224, 224), class 0..12, -1 where the label or the reflectance is missing
    tc     float32 (T, 2), year and day of year of each date      (only when coords are requested)
    lc     float32 (2,), latitude and longitude of the chip centre (only when coords are requested)
"""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .common import CHIP, IGNORE, N_BANDS, NODATA, normalize

DEFAULT_DOY = (135.0, 196.0, 253.0)        # middle of the three seasonal windows, used when a date is unknown


def to_sample(img, lab, dates, augment=False, rng=None):
    """Raw arrays -> tensors.

    img    int16 (18, H, W), three dates by six bands, date after date
    lab    integer (H, W), classes 1..13 and 0 for no data
    dates  indices of the dates that are kept
    """
    n_dates = img.shape[0] // N_BANDS
    x = img.reshape(n_dates, N_BANDS, *img.shape[1:])[list(dates)]          # (T, 6, H, W)
    bad = (x == NODATA).any(axis=(0, 1))
    x = normalize(np.ascontiguousarray(x.transpose(1, 0, 2, 3)).astype(np.float32))   # (6, T, H, W)
    x[:, :, bad] = 0.0
    y = lab.astype(np.int64) - 1
    y[bad] = IGNORE
    if augment:
        if rng is None:
            k, fh = int(torch.randint(0, 4, (1,))), bool(torch.randint(0, 2, (1,)))
        else:
            k, fh = int(rng.integers(0, 4)), bool(rng.integers(0, 2))
        if k:
            x, y = np.rot90(x, k, axes=(2, 3)), np.rot90(y, k, axes=(0, 1))
        if fh:
            x, y = x[..., ::-1], y[..., ::-1]
    return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(np.ascontiguousarray(y))


class GridChips(Dataset):
    """Chips of the evaluation grid. table has the columns row, col, year (and doy1..3, lat, lon for coords).

    no_label  optional lookup of cropmap.splits.no_label_units: the labels of the pixels of these units are
              set to "no data", so a chip at the border of a held-out subbasin teaches nothing about it
    """

    def __init__(self, table, cfg, dates=(0, 1, 2), augment=False, jitter=0, coords=False, size=CHIP, no_label=None):
        self.t = table.reset_index(drop=True)
        self.stack = {int(y): str(cfg.path("hls", f"stack_{int(y)}.tif")) for y in self.t["year"].unique()}
        self.label = {int(y): str(cfg.path("ref", f"cdl13_{int(y)}.tif")) for y in self.t["year"].unique()}
        for p in list(self.stack.values()) + list(self.label.values()):
            if not Path(p).exists():
                raise FileNotFoundError(p)
        self.dates, self.augment, self.jitter, self.coords, self.size = list(dates), augment, int(jitter), coords, size
        self.no_label = no_label if no_label is not None and no_label.any() else None
        if self.no_label is not None:
            self.units = str(cfg.path("units", "huc12.tif"))
            if not Path(self.units).exists():
                raise FileNotFoundError(self.units)
        self._open = {}

    def __len__(self):
        return len(self.t)

    def _src(self, path):
        import rasterio
        if path not in self._open:                       # one handle per file and per worker process
            self._open[path] = rasterio.open(path)
        return self._open[path]

    def raw(self, i, jitter=0):
        """Arrays of chip i as stored: reflectance int16 (18, size, size) and classes 1..13 (0 = no data)."""
        from rasterio.windows import Window
        row = self.t.iloc[i]
        year = int(row["year"])
        S, L = self._src(self.stack[year]), self._src(self.label[year])
        r, c = int(row["row"]), int(row["col"])
        if jitter:
            dr, dc = torch.randint(-jitter, jitter + 1, (2,)).tolist()
            r = min(max(r + dr, 0), S.height - self.size)
            c = min(max(c + dc, 0), S.width - self.size)
        win = Window(c, r, self.size, self.size)
        lab = L.read(1, window=win)
        if self.no_label is not None:
            lab[self.no_label[self._src(self.units).read(1, window=win)]] = 0
        return S.read(window=win), lab

    def __getitem__(self, i):
        row = self.t.iloc[i]
        year = int(row["year"])
        x, y = to_sample(*self.raw(i, self.jitter), self.dates, self.augment)
        out = {"x": x, "y": y}
        if self.coords:
            doy = [float(row.get(f"doy{k + 1}", np.nan)) for k in self.dates]
            doy = [d if np.isfinite(d) else DEFAULT_DOY[k] for d, k in zip(doy, self.dates)]
            out["tc"] = torch.tensor([[float(year), d - 1.0] for d in doy], dtype=torch.float32)
            out["lc"] = torch.tensor([float(row["lat"]), float(row["lon"])], dtype=torch.float32)
        return out


class FolderChips(Dataset):
    """Chips of the public dataset: <root>/<split>_chips/<id>_merged.tif and <id>.mask.tif.

    split is 'training' or 'validation'. The list <root>/<split>_data.txt gives the chips of the split.
    Dates and locations of these chips (chips_df.csv of the dataset) are not read yet, so coords is refused.
    """

    def __init__(self, root, split, dates=(0, 1, 2), augment=False, coords=False, limit=None, seed=0):
        if coords:
            raise NotImplementedError("dates and locations of the public chips are not wired in. Use coords with the "
                                      "Iowa chips, or read chips_df.csv of the dataset here.")
        root = Path(root)
        folder = root / f"{split}_chips"
        ids = [s.strip() for s in open(root / f"{split}_data.txt", encoding="utf-8") if s.strip()]
        self.items = [(folder / f"{i}_merged.tif", folder / f"{i}.mask.tif", i) for i in ids]
        self.items = [it for it in self.items if it[0].exists() and it[1].exists()]
        if not self.items:
            raise FileNotFoundError(f"no chip found in {folder}. Run scripts/12_public_chips.py")
        if limit is not None and limit < len(self.items):            # nested subsets for label budgets
            order = np.random.default_rng([31, int(seed)]).permutation(len(self.items))
            self.items = [self.items[k] for k in sorted(order[:limit])]
        self.dates, self.augment = list(dates), augment

    def __len__(self):
        return len(self.items)

    def raw(self, i):
        """Arrays of chip i as stored: reflectance int16 (18, 224, 224) and classes 1..13 (0 = no data)."""
        import rasterio
        img_p, lab_p, _ = self.items[i]
        with rasterio.open(img_p) as s:
            img = s.read()
        with rasterio.open(lab_p) as s:
            lab = s.read(1)
        return img.astype(np.int16), np.where((lab >= 1) & (lab <= 13), lab, 0)

    def __getitem__(self, i):
        x, y = to_sample(*self.raw(i), self.dates, self.augment)
        return {"x": x, "y": y}

    def class_counts(self, max_chips=400):
        """Pixels of each class in a sample of the chips, for the class weights."""
        import rasterio
        counts = np.zeros(13, dtype=np.int64)
        step = max(1, len(self.items) // max_chips)
        for _, lab_p, _ in self.items[::step]:
            with rasterio.open(lab_p) as s:
                lab = s.read(1)
            counts += np.bincount(lab[(lab >= 1) & (lab <= 13)].ravel(), minlength=14)[1:]
        return counts


def collate(batch):
    out = {k: torch.stack([b[k] for b in batch]) for k in batch[0]}
    return out
