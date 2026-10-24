"""Download the public data behind the Bay Area transit experiment into data/bayarea/raw/.

    .venv/Scripts/python python/bayarea/fetch.py

- 2020 Census population per tract with each tract's population-weighted centre
  ("Centers of Population", California), from census.gov.
- 2020 cartographic boundary tracts for California at 1:500,000 (clipped to the shoreline,
  so together they form a land mask), from census.gov.
- Passenger rail routes (BART, Caltrain, VTA, Muni Metro, SMART, ACE, Capitol Corridor, ...)
  with geometry, from OpenStreetMap via the Overpass API (data (c) OpenStreetMap contributors, ODbL).
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RAW = REPO / "data" / "bayarea" / "raw"

CENSUS_POP = "https://www2.census.gov/geo/docs/reference/cenpop2020/tract/CenPop2020_Mean_TR06.txt"
CENSUS_TRACTS = "https://www2.census.gov/geo/tiger/GENZ2020/shp/cb_2020_06_tract_500k.zip"
OVERPASS = "https://overpass-api.de/api/interpreter"
# south, west, north, east
BBOX = (36.95, -123.05, 38.55, -121.45)
RAIL_QUERY = f"""
[out:json][timeout:180];
relation["type"="route"]["route"~"^(subway|light_rail|train|tram)$"]({BBOX[0]},{BBOX[1]},{BBOX[2]},{BBOX[3]});
out geom;
"""

UA = {"User-Agent": "slime-engine research script (bay area transit comparison)"}


def get(url: str, data: bytes | None = None) -> bytes:
    req = urllib.request.Request(url, data=data, headers=UA)
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return r.read()
        except Exception as e:  # network hiccups and Overpass rate limits
            if attempt == 2:
                raise
            print(f"  retrying after {e}")
            time.sleep(10 * (attempt + 1))
    raise RuntimeError("unreachable")


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    sources = {}

    print("census population ...")
    (RAW / "CenPop2020_Mean_TR06.txt").write_bytes(get(CENSUS_POP))
    sources["CenPop2020_Mean_TR06.txt"] = CENSUS_POP

    print("census tract boundaries ...")
    if not (RAW / "cb_2020_06_tract_500k.zip").exists():
        (RAW / "cb_2020_06_tract_500k.zip").write_bytes(get(CENSUS_TRACTS))
    sources["cb_2020_06_tract_500k.zip"] = CENSUS_TRACTS

    print("openstreetmap rail routes ...")
    if not (RAW / "rail_routes.json").exists():
        body = urllib.parse.urlencode({"data": RAIL_QUERY}).encode()
        (RAW / "rail_routes.json").write_bytes(get(OVERPASS, body))
    sources["rail_routes.json"] = {"url": OVERPASS, "query": RAIL_QUERY.strip(), "license": "ODbL, (c) OpenStreetMap contributors"}

    sources["fetched_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (RAW / "SOURCES.json").write_text(json.dumps(sources, indent=2))
    for f in sorted(RAW.iterdir()):
        print(f"  {f.name}: {f.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
