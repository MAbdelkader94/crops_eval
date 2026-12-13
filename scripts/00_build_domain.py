"""Step 0. Build the study domain and the vector units of analysis.

Downloads from public web services (no account needed) and writes GeoJSON files to data/:
  domain_huc8_iowa.geojson      HUC8 subbasins that intersect Iowa, plus extra upstream subbasins
  units_huc10.geojson           HUC10 watersheds inside the domain
  units_huc12.geojson           HUC12 subwatersheds inside the domain
  units_counties.geojson        counties of the states touched by the domain

The domain file is part of the repository: the spatial blocks (data/spatial_blocks.csv) and the evaluation
grid belong to it. It is therefore not downloaded again, unless --only huc8 asks for it. The three files
of units are not in the repository. A file that exists is kept, so the script can be run again.

Only the Python standard library is used, so it runs anywhere.

    python scripts/00_build_domain.py                 # what is missing
    python scripts/00_build_domain.py --only huc12    # this file again, also when it exists
"""
import argparse
import json
import os
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path

WBD = "https://hydro.nationalmap.gov/arcgis/rest/services/wbd/MapServer"
TIGER = "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/State_County/MapServer"
LAYER = {"huc8": 4, "huc10": 5, "huc12": 6}
# subbasins that do not touch Iowa but lie upstream of a river that crosses the state
EXTRA_UPSTREAM = ["07100001"]          # Des Moines Headwaters (Minnesota)
STATES = {"IA": "19", "MN": "27", "WI": "55", "IL": "17", "MO": "29", "KS": "20", "NE": "31", "SD": "46"}
DATA = Path(__file__).resolve().parents[1] / "data"
# answers of the web service, kept so that an interrupted run continues. Inside a batch job the temporary
# folder is deleted when the job ends, so the cache lives in the work folder when there is one
CACHE = Path(os.environ.get("HLSEVAL_WORK") or tempfile.gettempdir()) / "wbd_cache"
OUTPUT = {"huc8": "domain_huc8_iowa.geojson", "huc10": "units_huc10.geojson", "huc12": "units_huc12.geojson",
          "counties": "units_counties.geojson"}
T0 = time.time()
MAX_SECONDS = 0


def get(url, params, tries=6):
    q = urllib.parse.urlencode(params)
    for k in range(tries):
        try:
            with urllib.request.urlopen(f"{url}?{q}", timeout=180) as r:
                d = json.load(r)
            if "error" in d:
                raise RuntimeError(d["error"])
            return d
        except Exception as ex:  # noqa: BLE001
            if k == tries - 1:
                raise
            print("   retry after error:", ex)
            time.sleep(5 * (k + 1))


def query_all(url, where, fields, precision=5, page=200):
    """Paged GeoJSON query."""
    feats, off = [], 0
    while True:
        d = get(url + "/query", {"where": where, "outFields": fields, "outSR": 4326, "f": "geojson",
                                 "geometryPrecision": precision, "resultOffset": off, "resultRecordCount": page,
                                 "orderByFields": fields.split(",")[0]})
        got = d.get("features", [])
        feats += got
        if len(got) < page:
            return feats
        off += page


def save(name, feats, label):
    """Write through a temporary file, so that an interruption never leaves half a file."""
    out = DATA / name
    tmp = out.with_suffix(".tmp")
    with open(tmp, "w") as fh:
        json.dump({"type": "FeatureCollection", "name": label, "features": feats}, fh)
    os.replace(tmp, out)
    print(f"   wrote {out.name}: {len(feats)} features, {out.stat().st_size / 1e6:.1f} MB")


def steps(only, exists):
    """Files to build. only: the choice of --only or None. exists: the steps whose file is already there."""
    if only:
        return [only]
    return [s for s in OUTPUT if s not in exists]


def build_huc8():
    feats = query_all(f"{WBD}/{LAYER['huc8']}", "states LIKE '%IA%'", "huc8,name,areasqkm,states")
    if EXTRA_UPSTREAM:
        ids = ",".join(f"'{h}'" for h in EXTRA_UPSTREAM)
        feats += query_all(f"{WBD}/{LAYER['huc8']}", f"huc8 IN ({ids})", "huc8,name,areasqkm,states")
    for f in feats:
        f["properties"]["intersects_iowa"] = "IA" in f["properties"]["states"].split(",")
    feats.sort(key=lambda f: f["properties"]["huc8"])
    save(OUTPUT["huc8"], feats, "huc8_domain_iowa_watersheds")
    return feats


def domain_codes():
    d = json.load(open(DATA / OUTPUT["huc8"]))
    return sorted(f["properties"]["huc8"] for f in d["features"])


def build_level(level):
    """One query per HUC8, cached in the temporary folder so that the script can be stopped and resumed."""
    field = level
    feats = []
    CACHE.mkdir(parents=True, exist_ok=True)
    codes = domain_codes()
    for h in codes:
        cache = CACHE / f"{level}_{h}.json"
        if cache.exists():
            got = json.load(open(cache))
        else:
            if MAX_SECONDS and time.time() - T0 > MAX_SECONDS:
                print(f"   time limit reached, {len(feats)} units so far. Run again to continue.")
                return False
            got = query_all(f"{WBD}/{LAYER[level]}", f"{field} LIKE '{h}%'", f"{field},name,areasqkm,states",
                            precision=4)
            tmp = cache.with_suffix(".tmp")
            with open(tmp, "w") as fh:
                json.dump(got, fh)
            os.replace(tmp, cache)
            print(f"   {h}: {len(got)} {level} units")
        for f in got:
            f["properties"]["huc8"] = h
            if level == "huc12":
                f["properties"]["huc10"] = f["properties"]["huc12"][:10]
        feats += got
    feats.sort(key=lambda f: f["properties"][field])
    save(OUTPUT[level], feats, f"{level}_in_domain")
    return True


def build_counties():
    ids = ",".join(f"'{v}'" for v in STATES.values())
    info = get(TIGER, {"f": "json"})
    layer = next(l["id"] for l in info["layers"] if l["name"].strip().lower() == "counties")
    feats = query_all(f"{TIGER}/{layer}", f"STATE IN ({ids})", "GEOID,NAME,STATE,COUNTY,AREALAND", precision=4)
    save(OUTPUT["counties"], feats, "counties_of_domain_states")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=list(OUTPUT), help="build this file again, also when it exists")
    ap.add_argument("--max-seconds", type=int, default=0, help="stop cleanly after this time, run again to resume")
    a = ap.parse_args()
    MAX_SECONDS = a.max_seconds
    DATA.mkdir(exist_ok=True)
    exists = [s for s, name in OUTPUT.items() if (DATA / name).exists()]
    todo = steps(a.only, exists)
    for s in exists:
        if s not in todo:
            print(f"{OUTPUT[s]}: exists, kept" + (" (the domain of the repository)" if s == "huc8" else ""))
    for step in todo:
        print("building", step)
        if step == "huc8":
            fs = build_huc8()
            print("   domain:", len(fs), "subbasins,", round(sum(f["properties"]["areasqkm"] for f in fs)), "km2")
        elif step == "counties":
            build_counties()
        else:
            build_level(step)
