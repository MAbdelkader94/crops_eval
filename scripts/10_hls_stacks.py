"""Step 10. HLS scenes of the three seasonal windows, stacked on the evaluation grid.

Needs step 1 (the grid) and an Earthdata login (file ~/.netrc, or the variables EARTHDATA_USERNAME
and EARTHDATA_PASSWORD). One stack per year for the whole domain:
  <work>/hls/stack_<year>.tif   18 bands: three dates by six bands
  <work>/hls/obs_<year>.tif     day of year and Fmask of the scene behind every pixel
  <work>/hls/scenes_<year>.csv  scenes used

The work is done tile by tile and continues where it stopped, so it can be run in several sessions.

    python scripts/10_hls_stacks.py --years 2023 --search-only     # how many scenes, no download
    python scripts/10_hls_stacks.py --years 2018-2025 --max-hours 6
    python scripts/10_hls_stacks.py --predictors                   # observation variables for step 8
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hlseval import config  # noqa: E402
from cropmap import hls  # noqa: E402
from cropmap.common import parse_years  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years")
    ap.add_argument("--max-hours", type=float, default=0, help="stop cleanly after this time, run again to continue")
    ap.add_argument("--tiles", help="comma separated MGRS tiles, for a test on a few tiles (the year is not completed)")
    ap.add_argument("--search-only", action="store_true", help="list the scenes and stop")
    ap.add_argument("--predictors", action="store_true", help="write the observation variables of the HUC12 units")
    ap.add_argument("--config")
    a = ap.parse_args()
    cfg = config.load(a.config)
    years = parse_years(a.years) if a.years else cfg["years"]
    if a.predictors:
        out = hls.observation_predictors(cfg, years)
        print("no observation layer found" if out is None else f"wrote observation variables, {len(out)} rows")
        return
    t0 = time.time()
    if a.search_only:
        for y in years:
            picks = hls.search_year(cfg, y)
            n = sum(len(g) for sel in picks for g in sel.values())
            print(f"   {y}: {n} granules to download for {sum(len(s) for s in picks)} tile windows "
                  f"(about {n * 0.12:.0f} GB passes through the disk, the stack keeps about 10 to 15 GB)")
        return
    tiles = set(a.tiles.split(",")) if a.tiles else None
    for y in years:
        left = a.max_hours - (time.time() - t0) / 3600 if a.max_hours else 0
        if a.max_hours and left <= 0:
            print("time budget reached. Run again to continue.")
            break
        done = hls.build_year(cfg, y, max_hours=left, tiles=tiles)
        print(f"{y}: {'complete' if done else 'not complete'}")


if __name__ == "__main__":
    main()
