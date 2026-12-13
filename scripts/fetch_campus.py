"""Download Purdue West Lafayette campus data from OpenStreetMap (Overpass API).

Saves data/osm_raw.json with walkable ways, buildings, entrances, and POIs.
Run:  python scripts/fetch_campus.py
"""
import json
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "osm_raw.json"

# south, west, north, east  -- main campus plus the State St / Chauncey edge
BBOX = (40.4165, -86.9320, 40.4345, -86.9050)

QUERY = f"""
[out:json][timeout:120];
(
  way["highway"~"footway|path|pedestrian|steps|corridor|living_street|residential|service|tertiary|secondary|primary|unclassified|cycleway|track"]({BBOX[0]},{BBOX[1]},{BBOX[2]},{BBOX[3]});
  way["building"]({BBOX[0]},{BBOX[1]},{BBOX[2]},{BBOX[3]});
  relation["building"]({BBOX[0]},{BBOX[1]},{BBOX[2]},{BBOX[3]});
  node["entrance"]({BBOX[0]},{BBOX[1]},{BBOX[2]},{BBOX[3]});
  node["door"]({BBOX[0]},{BBOX[1]},{BBOX[2]},{BBOX[3]});
  nwr["shop"]({BBOX[0]},{BBOX[1]},{BBOX[2]},{BBOX[3]});
  nwr["amenity"~"library|cafe|restaurant|fast_food|university|bus_station"]({BBOX[0]},{BBOX[1]},{BBOX[2]},{BBOX[3]});
);
out body geom;
"""

ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]


def main():
    last_err = None
    for url in ENDPOINTS:
        try:
            print(f"Querying {url} ...")
            r = requests.post(url, data={"data": QUERY}, timeout=180,
                              headers={"User-Agent": "purdue-windpath/0.1"})
            r.raise_for_status()
            data = r.json()
            OUT.parent.mkdir(parents=True, exist_ok=True)
            OUT.write_text(json.dumps(data))
            kinds = {}
            for el in data["elements"]:
                kinds[el["type"]] = kinds.get(el["type"], 0) + 1
            print(f"Saved {len(data['elements'])} elements {kinds} -> {OUT}")
            return
        except Exception as e:  # try the next mirror
            last_err = e
            print(f"  failed: {e}")
    sys.exit(f"All Overpass endpoints failed: {last_err}")


if __name__ == "__main__":
    main()
