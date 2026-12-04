"""Read config.yaml and resolve paths.

Two environment variables change where things are read and written:

  HLSEVAL_WORK      the work folder (large rasters and tables), overrides paths.work
  HLSEVAL_PRODUCT   the map product under evaluation. Its maps, tables and figures are then read
                    and written in <work>/products/<product>/, and the keys of
                    <work>/products/<product>/product.yaml (years, train_year, label) replace
                    those of config.yaml. The benchmark, the units and the shared input tables
                    stay in <work>.
"""
from pathlib import Path
import os
import yaml

PRODUCT_KEYS = ("years", "train_year", "label")


class Config(dict):
    def path(self, key, *parts, mkdir=False):
        p = Path(self["paths"][key])
        if not p.is_absolute():
            p = Path(self["paths"]["work"]) / p
        p = p.joinpath(*[str(x) for x in parts])
        if mkdir:
            (p if p.suffix == "" else p.parent).mkdir(parents=True, exist_ok=True)
        return p


def product_dir(cfg, product):
    return Path(cfg["paths"]["work"]) / "products" / str(product)


def apply_product(cfg, product):
    """Point the map, table and figure folders of the configuration to one map product."""
    base = product_dir(cfg, product)
    # shared inputs (county acreage, predictor tables) stay where they were
    cfg["paths"].setdefault("inputs", cfg["paths"].get("tables", "tables"))
    inputs = Path(cfg["paths"]["inputs"])
    if not inputs.is_absolute():
        cfg["paths"]["inputs"] = str(Path(cfg["paths"]["work"]) / inputs)
    for key in ("pred", "tables", "figures"):
        cfg["paths"][key] = str(base / key)
    meta = base / "product.yaml"
    cfg["product"] = str(product)
    cfg["product_meta"] = {}
    if meta.exists():
        m = yaml.safe_load(open(meta, encoding="utf-8")) or {}
        cfg["product_meta"] = m
        for key in PRODUCT_KEYS:
            if key in m:
                cfg[key] = m[key]
    return cfg


def load(path=None, product=None):
    """Load the configuration.

    The work folder can be overridden with HLSEVAL_WORK and the product with HLSEVAL_PRODUCT.
    """
    here = Path(__file__).resolve().parents[1]
    path = Path(path) if path else here / "config.yaml"
    cfg = Config(yaml.safe_load(open(path, encoding="utf-8")))
    cfg["_root"] = str(here)
    work = os.environ.get("HLSEVAL_WORK", cfg["paths"]["work"])
    work = Path(work)
    if not work.is_absolute():
        work = (here / work).resolve()
    cfg["paths"]["work"] = str(work)
    data = Path(cfg["paths"].get("data", "data"))
    cfg["paths"]["data"] = str(data if data.is_absolute() else (here / data).resolve())
    cfg["paths"].setdefault("inputs", cfg["paths"].get("tables", "tables"))
    cfg.setdefault("product", None)
    product = product or os.environ.get("HLSEVAL_PRODUCT")
    if product:
        apply_product(cfg, product)
    return cfg
