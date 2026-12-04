"""Step 0. Build the study domain and the vector units of analysis.

Downloads from public web services (no account needed) and writes GeoJSON files to data/:
  domain_huc8_iowa.geojson      HUC8 subbasins that intersect Iowa, plus extra upstream subbasins
  units_huc10.geojson           HUC10 watersheds inside the domain
  units_huc12.geojson           HUC12 subwatersheds inside the domain
  units_counties.geojson        counties of the states touched by the domain

Only the Python standard library is used, so it runs anywhere.

    python scripts/00_build_domain.py                 # everything
    python scripts/00_build_domain.py --only huc12
"""
import argparse
import json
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
CACHE = Path(tempfile.gettempdir()) / "hlseval_wbd_cache"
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
    out = DATA / name
    json.dump({"type": "FeatureCollection", "name": label, "features": feats}, open(out, "w"))
    print(f"   wrote {out.name}: {len(feats)} features, {out.stat().st_size / 1e6:.1f} MB")


def build_huc8():
    feats = query_all(f"{WBD}/{LAYER['huc8']}", "states LIKE '%IA%'", "huc8,name,areasqkm,states")
    if EXTRA_UPSTREAM:
        ids = ",".join(f"'{h}'" for h in EXTRA_UPSTREAM)
        feats += query_all(f"{WBD}/{LAYER['huc8']}", f"huc8 IN ({ids})", "huc8,name,areasqkm,states")
    for f in feats:
        f["properties"]["intersects_iowa"] = "IA" in f["properties"]["states"].split(",")
    feats.sort(key=lambda f: f["properties"]["huc8"])
    save("domain_huc8_iowa.geojson", feats, "huc8_domain_iowa_watersheds")
    return feats


def domain_codes():
    d = json.load(open(DATA / "domain_huc8_iowa.geojson"))
    return sorted(f["properties"]["huc8"] for f in d["features"])


def build_level(level):
    """One query per HUC8, cached in the temporary folder so that the script can be stopped and resumed."""
    field = level
    feats = []
    CACHE.mkdir(exist_ok=True)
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
            json.dump(got, open(cache, "w"))
            print(f"   {h}: {len(got)} {level} units")
        for f in got:
            f["properties"]["huc8"] = h
            if level == "huc12":
                f["properties"]["huc10"] = f["properties"]["huc12"][:10]
        feats += got
    feats.sort(key=lambda f: f["properties"][field])
    save(f"units_{level}.geojson", feats, f"{level}_in_domain")
    return True


def build_counties():
    ids = ",".join(f"'{v}'" for v in STATES.values())
    info = get(TIGER, {"f": "json"})
    layer = next(l["id"] for l in info["layers"] if l["name"].strip().lower() == "counties")
    feats = query_all(f"{TIGER}/{layer}", f"STATE IN ({ids})", "GEOID,NAME,STATE,COUNTY,AREALAND", precision=4)
    save("units_counties.geojson", feats, "counties_of_domain_states")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["huc8", "huc10", "huc12", "counties"])
    ap.add_argument("--max-seconds", type=int, default=0, help="stop cleanly after this time, run again to resume")
    a = ap.parse_args()
    MAX_SECONDS = a.max_seconds
    DATA.mkdir(exist_ok=True)
    todo = [a.only] if a.only else ["huc8", "huc10", "huc12", "counties"]
    for step in todo:
        print("building", step)
        if step == "huc8":
            fs = build_huc8()
            print("   domain:", len(fs), "subbasins,", round(sum(f["properties"]["areasqkm"] for f in fs)), "km2")
        elif step == "counties":
            build_counties()
        else:
            build_level(step)
