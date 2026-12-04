"""Step 11. Index of the 224 pixel chips of the evaluation grid.

Needs the benchmark (step 1), the units (step 2) and the HLS stacks (step 10). For every chip and
year the index holds the watershed, the class counts of the benchmark, the share of valid and of clear
pixels and the dates of the scenes. Training and validation chips are chosen from this table.

    python scripts/11_chip_index.py --years 2018-2025
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hlseval import config  # noqa: E402
from cropmap import chips, splits  # noqa: E402
from cropmap.common import parse_years  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years")
    ap.add_argument("--config")
    a = ap.parse_args()
    cfg = config.load(a.config)
    years = parse_years(a.years) if a.years else cfg["years"]
    index = chips.build_index(cfg, years)
    print("wrote", cfg.path("chips", "chip_index.parquet"), len(index), "rows")
    print(chips.summary(index, cfg).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    blocks = splits.load_blocks(cfg)
    usable = index[splits.eligible(index, cfg)]
    by_block = usable.assign(block=usable["huc8"].map(blocks)).groupby(["year", "block"]).size().unstack(fill_value=0)
    print("usable chips by spatial block:")
    print(by_block.to_string())


if __name__ == "__main__":
    main()
