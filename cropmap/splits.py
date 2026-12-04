"""Held-out years, held-out subbasins and label budgets.

Three rules keep the comparison of models fair:
  1. the chips of a fold depend on the fold and on the seed only, never on the model, so every model
     trains on the same chips and model differences are paired
  2. budgets are nested: the chips of the 1% budget are part of the 10% budget, which is part of 100%
  3. validation chips come from whole HUC10 watersheds of the training region and training years, so the
     held-out year and the held-out subbasins play no role in the choice of the checkpoint
"""
from pathlib import Path

import numpy as np
import pandas as pd

BLOCK_NAMES = ("A", "B", "C", "D")


def make_blocks(table, names=BLOCK_NAMES):
    """Divide the subbasins into spatial blocks of similar area.

    The subbasins are taken in the order of their hydrologic unit code, which follows the river network,
    and cut where the cumulative area passes 1/4, 2/4 and 3/4 of the total. The blocks are therefore
    groups of neighbouring river basins and not a random selection.
    """
    t = table[["huc8", "name", "areasqkm"]].copy()
    t["huc8"] = t["huc8"].astype(str).str.zfill(8)
    t = t.sort_values("huc8").reset_index(drop=True)
    mid = (t["areasqkm"].cumsum() - t["areasqkm"] / 2) / t["areasqkm"].sum()
    k = np.minimum((mid * len(names)).astype(int), len(names) - 1)
    t["block"] = [names[i] for i in k]
    return t


def load_blocks(cfg, create=True):
    """huc8 -> block from data/spatial_blocks.csv. The file is created from the domain table when missing."""
    data = Path(cfg["paths"]["data"])
    f = data / "spatial_blocks.csv"
    if not f.exists():
        if not create:
            raise FileNotFoundError(f)
        make_blocks(pd.read_csv(data / "domain_huc8_table.csv", dtype={"huc8": str})).to_csv(f, index=False)
    t = pd.read_csv(f, dtype={"huc8": str})
    return dict(zip(t["huc8"].str.zfill(8), t["block"]))


def held_out_huc8(blocks, block):
    return sorted(h for h, b in blocks.items() if b == block)


def eligible(index, cfg):
    """Chips that can be used for training: enough valid reflectance and mostly inside the domain."""
    c = cfg["chips"]
    return (index["valid"] >= c["min_valid"]) & (index["domain"] >= c["min_domain"]) & index["huc8"].notna()


def select(index, run, cfg, blocks):
    """Training and validation chips of a leave-one-year-out run.

    index  table of scripts/11_chip_index.py: chip, row, col, year, huc8, huc10, valid, domain, n1..n13
    run    dictionary of cropmap.runs.expand with train_years, test_block, budget, seed, hp
    Returns (train, val), two tables with the rows of index that are used.
    """
    hp = run["hp"]
    held = set(held_out_huc8(blocks, run["test_block"])) if run.get("test_block") else set()
    pool = index[eligible(index, cfg) & index["year"].isin(run["train_years"]) & ~index["huc8"].isin(held)]
    pool = pool.sort_values(["year", "chip"]).reset_index(drop=True)
    if pool.empty:
        raise RuntimeError("no eligible training chip. Check that the HLS stacks and the chip index exist for "
                           f"the years {run['train_years']}")
    # validation watersheds: fixed for a fold, the same for every model, seed and budget
    fold_key = int(run["fold"] or 0)
    units = np.array(sorted(pool["huc10"].dropna().unique()))
    rng_units = np.random.default_rng([11, fold_key])
    n_val_units = max(1, int(round(len(units) * hp["val_fraction"])))
    val_units = set(rng_units.choice(units, size=n_val_units, replace=False))
    is_val = pool["huc10"].isin(val_units)
    # ranking of the chips: depends on the fold and the seed only
    rng = np.random.default_rng([23, fold_key, int(run["seed"])])
    pool = pool.assign(rank_key=rng.random(len(pool)))
    budget = float(run["budget"])
    n_train = max(1, int(np.ceil(hp["train_chips_per_year"] * budget)))
    n_val = max(8, int(np.ceil(hp["train_chips_per_year"] * hp["val_fraction"] * budget)))

    def take(part, n):
        return part.sort_values("rank_key").groupby("year", sort=True).head(n)

    train = take(pool[~is_val], n_train).drop(columns="rank_key").reset_index(drop=True)
    val = take(pool[is_val], n_val).drop(columns="rank_key").reset_index(drop=True)
    return train, val


def class_weights(train, mode="auto", n_classes=13, clip=(0.25, 4.0)):
    """Weights of the cross entropy loss.

    auto: median frequency balancing on the labels of the training chips (median frequency / frequency
    of the class), limited to the range clip. Classes without any pixel get weight 1.
    """
    if mode in (None, "none", False):
        return None
    if isinstance(mode, (list, tuple)):
        return [float(v) for v in mode]
    counts = np.array([train[f"n{k}"].sum() for k in range(1, n_classes + 1)], dtype=float)
    freq = counts / max(counts.sum(), 1.0)
    present = freq > 0
    w = np.ones(n_classes)
    w[present] = np.clip(np.median(freq[present]) / freq[present], *clip)
    return [float(v) for v in w]


def regions_by_year(product, blocks):
    """{year: [held-out huc8]} of a leave-one-year-out product, for product.yaml (strata 'in' and 'out')."""
    return {int(y): held_out_huc8(blocks, b) for y, b in product.get("blocks", {}).items()}
