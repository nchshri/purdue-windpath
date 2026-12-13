"""Build the walking graph + per-wind-direction exposure tables.

Inputs : data/osm_raw.json, shortcuts.json
Outputs: data/graph.npz      (nodes, edges, exposure tables)
         data/graph_meta.json (edge names, hours, building list, places)

Run:  python scripts/build_graph.py
      python scripts/build_graph.py --list-buildings
"""
import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import polygonize, unary_union
from shapely.strtree import STRtree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.geo import N_DIRS, to_xy, upwind_vec  # noqa: E402

RAW = ROOT / "data" / "osm_raw.json"
SHORTCUTS = ROOT / "shortcuts.json"
OUT_NPZ = ROOT / "data" / "graph.npz"
OUT_META = ROOT / "data" / "graph_meta.json"

# Edge kinds
OUTDOOR, COVERED, INDOOR, ROAD = 0, 1, 2, 3

WALK_HW = {"footway", "path", "pedestrian", "steps", "corridor", "living_street",
           "cycleway", "track", "service", "residential", "unclassified"}
ROAD_HW = {"primary", "secondary", "tertiary", "primary_link", "secondary_link",
           "tertiary_link"}

RES = 2.0          # raster resolution (m)
MAX_RAY = 150.0    # how far upwind to look for shelter (m)
LAT_RAY = 40.0     # lateral distance for canyon detection (m)
SAMPLE_STEP = 10.0 # sample spacing along edges (m)


# ----------------------------------------------------------------------------
# OSM parsing
# ----------------------------------------------------------------------------
def building_height(tags):
    for key in ("height", "building:height"):
        if key in tags:
            try:
                return float(str(tags[key]).split()[0])
            except ValueError:
                pass
    if "building:levels" in tags:
        try:
            return float(tags["building:levels"]) * 3.5 + 2
        except ValueError:
            pass
    return 10.0


def parse_buildings(elements):
    """Return list of dicts: name, poly (projected), height, roof_only."""
    out = []
    for el in elements:
        tags = el.get("tags", {})
        if "building" not in tags:
            continue
        poly = None
        if el["type"] == "way" and "geometry" in el:
            pts = [to_xy(p["lat"], p["lon"]) for p in el["geometry"]]
            if len(pts) >= 4:
                poly = Polygon(pts)
        elif el["type"] == "relation":
            lines = [LineString([to_xy(p["lat"], p["lon"]) for p in m["geometry"]])
                     for m in el.get("members", [])
                     if m.get("role") == "outer" and m.get("geometry")]
            polys = list(polygonize(unary_union(lines))) if lines else []
            if polys:
                poly = unary_union(polys)
        if poly is None or poly.is_empty:
            continue
        if not poly.is_valid:
            poly = poly.buffer(0)
        out.append({
            "id": f"{el['type']}/{el['id']}",
            "name": tags.get("name"),
            "poly": poly,
            "height": building_height(tags),
            "roof_only": tags.get("building") == "roof",
        })
    return out


def walkable(tags):
    hw = tags.get("highway")
    if hw not in WALK_HW and hw not in ROAD_HW:
        return False
    if tags.get("foot") in ("no", "private"):
        return False
    if tags.get("access") in ("no", "private") and tags.get("foot") not in ("yes", "designated", "permissive"):
        return False
    return True


def edge_kind(tags):
    # note: layer<0 alone just means "below grade" (e.g. sunken plazas), not indoors
    if tags.get("tunnel") == "building_passage":
        return COVERED
    if tags.get("indoor") == "yes" or tags.get("highway") == "corridor" or tags.get("tunnel") == "yes":
        return INDOOR
    if tags.get("covered") == "yes":
        return COVERED
    if tags.get("highway") in ROAD_HW:
        return ROAD
    return OUTDOOR


# ----------------------------------------------------------------------------
# Graph
# ----------------------------------------------------------------------------
class GraphBuilder:
    def __init__(self):
        self.node_index = {}   # key -> idx
        self.xy = []
        self.edges = []        # (u, v, length, kind, hours_idx, name)
        self.hours = [""]      # hours strings; index 0 = always open
        self.names = [""]

    def node(self, key, x, y):
        if key not in self.node_index:
            self.node_index[key] = len(self.xy)
            self.xy.append((x, y))
        return self.node_index[key]

    def _intern(self, table, s):
        if not s:
            return 0
        try:
            return table.index(s)
        except ValueError:
            table.append(s)
            return len(table) - 1

    def edge(self, u, v, kind, length=None, hours=None, name=None):
        if u == v:
            return
        if length is None:
            (x1, y1), (x2, y2) = self.xy[u], self.xy[v]
            length = math.hypot(x2 - x1, y2 - y1)
        self.edges.append((u, v, length, kind,
                           self._intern(self.hours, hours),
                           self._intern(self.names, name)))


def build_walk_graph(elements, gb):
    for el in elements:
        if el["type"] != "way":
            continue
        tags = el.get("tags", {})
        if not walkable(tags):
            continue
        kind = edge_kind(tags)
        name = tags.get("name")
        ids = el["nodes"]
        geom = el["geometry"]
        prev = None
        for nid, p in zip(ids, geom):
            x, y = to_xy(p["lat"], p["lon"])
            cur = gb.node(("osm", nid), x, y)
            if prev is not None:
                length = None
                if kind == ROAD:  # walking on a road with no mapped sidewalk: discourage
                    (x1, y1) = gb.xy[prev]
                    length = math.hypot(x - x1, y - y1) * 1.4
                gb.edge(prev, cur, kind, length=length, name=name)
            prev = cur


def largest_component(gb):
    parent = list(range(len(gb.xy)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for u, v, *_ in gb.edges:
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[ru] = rv
    sizes = defaultdict(int)
    for i in range(len(gb.xy)):
        sizes[find(i)] += 1
    root = max(sizes, key=sizes.get)
    return {i for i in range(len(gb.xy)) if find(i) == root}


# ----------------------------------------------------------------------------
# Shortcuts (tunnels, pass-through buildings, links)
# ----------------------------------------------------------------------------
def apply_shortcuts(gb, buildings, entrances, cfg, main_nodes):
    aliases = cfg.get("aliases", {})
    by_name = {}
    for b in buildings:
        if b["name"]:
            by_name.setdefault(b["name"], b)

    def resolve(name):
        real = aliases.get(name, name)
        if real not in by_name:
            sys.exit(f"shortcuts.json: building '{name}' -> '{real}' not found in OSM. "
                     f"Run with --list-buildings to see valid names.")
        return by_name[real]

    main = np.array(sorted(main_nodes))
    main_xy = np.array([gb.xy[i] for i in main])

    def nearest_main(x, y, max_d):
        d = np.hypot(main_xy[:, 0] - x, main_xy[:, 1] - y)
        j = int(np.argmin(d))
        return (int(main[j]), float(d[j])) if d[j] <= max_d else (None, None)

    detour_default = cfg.get("detour_factor", 1.25)
    hubs = {}
    report = []

    def make_hub(b, hours):
        key = b["id"]
        if key in hubs:
            return hubs[key]
        poly = b["poly"]
        c = poly.representative_point()
        hub = gb.node(("hub", key), c.x, c.y)
        boundary = poly.exterior if poly.geom_type == "Polygon" else poly.boundary
        doors = []
        # 1) mapped entrances on this building's outline
        for (ex, ey) in entrances:
            if boundary.distance(Point(ex, ey)) <= 3.0:
                n, d = nearest_main(ex, ey, 35.0)
                if n is not None:
                    doors.append(n)
        # 2) fallback: nearby outdoor graph nodes, one per quadrant around the building
        if len(set(doors)) < 2:
            buf = poly.buffer(15.0)
            cand = defaultdict(list)
            for i, (x, y) in zip(main, main_xy):
                if buf.contains(Point(x, y)) and not poly.contains(Point(x, y)):
                    ang = math.atan2(y - c.y, x - c.x)
                    quad = int(((ang + math.pi) / (math.pi / 2))) % 4
                    cand[quad].append((poly.distance(Point(x, y)), int(i)))
            for quad in cand.values():
                doors.append(min(quad)[1])
        doors = sorted(set(doors))
        for dnode in doors:
            dx, dy = gb.xy[dnode]
            gb.edge(dnode, hub, INDOOR,
                    length=math.hypot(dx - c.x, dy - c.y) * detour_default,
                    hours=hours, name=f"Through {b['name']}")
        hubs[key] = hub
        report.append(f"  {b['name']}: {len(doors)} doors")
        return hub

    for pt in cfg.get("pass_through", []):
        make_hub(resolve(pt["building"]), pt.get("hours"))

    for t in cfg.get("tunnels", []):
        a, b = resolve(t["from"]), resolve(t["to"])
        ha, hb = make_hub(a, t.get("hours")), make_hub(b, t.get("hours"))
        (x1, y1), (x2, y2) = gb.xy[ha], gb.xy[hb]
        gb.edge(ha, hb, INDOOR,
                length=math.hypot(x2 - x1, y2 - y1) * t.get("detour_factor", detour_default),
                hours=t.get("hours"), name=f"Tunnel {a['name']} - {b['name']}")
        report.append(f"  tunnel {t['id']}: {a['name']} <-> {b['name']}")

    for ln in cfg.get("links", []):
        ax, ay = to_xy(*ln["from"])
        bx, by = to_xy(*ln["to"])
        na, _ = nearest_main(ax, ay, 40)
        nb, _ = nearest_main(bx, by, 40)
        if na is None or nb is None:
            print(f"  WARNING link {ln.get('id')}: endpoint not near any path, skipped")
            continue
        gb.edge(na, nb, COVERED if ln.get("covered", True) else OUTDOOR,
                hours=ln.get("hours"), name=ln.get("name", "Shortcut"))
        report.append(f"  link {ln.get('id')}")
    print("Shortcuts:\n" + "\n".join(report))


# ----------------------------------------------------------------------------
# Wind exposure
# ----------------------------------------------------------------------------
def rasterize(buildings, x0, y0, w, h):
    img = Image.new("I", (w, h), 0)
    draw = ImageDraw.Draw(img)
    for b in sorted(buildings, key=lambda b: b["height"]):
        if b["roof_only"]:
            continue
        polys = [b["poly"]] if b["poly"].geom_type == "Polygon" else list(b["poly"].geoms)
        for p in polys:
            pts = [((x - x0) / RES, (h - 1) - (y - y0) / RES) for x, y in p.exterior.coords]
            draw.polygon(pts, fill=int(b["height"] * 10))
    return np.array(img, dtype=np.int32)[::-1] / 10.0  # row 0 = south


def ray_hits(grid, x0, y0, px, py, ux, uy, max_d):
    """For each start point, distance + height of the first building along (ux,uy)."""
    steps = np.arange(RES, max_d + RES, RES)
    xs = px[:, None] + ux * steps[None, :]
    ys = py[:, None] + uy * steps[None, :]
    ci = np.clip(((xs - x0) / RES).astype(int), 0, grid.shape[1] - 1)
    ri = np.clip(((ys - y0) / RES).astype(int), 0, grid.shape[0] - 1)
    hts = grid[ri, ci]
    hit = hts > 0
    any_hit = hit.any(axis=1)
    first = hit.argmax(axis=1)
    dist = np.where(any_hit, steps[first], np.inf)
    height = np.where(any_hit, hts[np.arange(len(px)), first], 0.0)
    return dist, height


def compute_exposure(gb, buildings, kinds):
    xy = np.array(gb.xy)
    x0, y0 = xy.min(axis=0) - MAX_RAY - 20
    x1, y1 = xy.max(axis=0) + MAX_RAY + 20
    w, h = int((x1 - x0) / RES) + 1, int((y1 - y0) / RES) + 1
    print(f"Rasterizing buildings: {w}x{h} cells @ {RES} m")
    grid = rasterize(buildings, x0, y0, w, h)

    # sample points along each edge
    samp_x, samp_y, samp_edge = [], [], []
    for ei, (u, v, length, *_rest) in enumerate(gb.edges):
        (ax, ay), (bx, by) = gb.xy[u], gb.xy[v]
        geo_len = math.hypot(bx - ax, by - ay)
        n = max(1, int(geo_len // SAMPLE_STEP))
        for k in range(n):
            t = (k + 0.5) / n
            samp_x.append(ax + (bx - ax) * t)
            samp_y.append(ay + (by - ay) * t)
            samp_edge.append(ei)
    px, py = np.array(samp_x), np.array(samp_y)
    se = np.array(samp_edge)
    counts = np.bincount(se, minlength=len(gb.edges)).astype(float)
    print(f"{len(px)} sample points over {len(gb.edges)} edges")

    wind = np.zeros((len(gb.edges), N_DIRS), dtype=np.float32)
    rain = np.zeros((len(gb.edges), N_DIRS), dtype=np.float32)
    canyon = np.zeros((len(gb.edges), N_DIRS), dtype=np.float32)
    for s in range(N_DIRS):
        deg = s * 360 / N_DIRS
        shelter = np.zeros(len(px))
        for off in (-20, 0, 20):  # small fan upwind
            ux, uy = upwind_vec(deg + off)
            d, H = ray_hits(grid, x0, y0, px, py, ux, uy, MAX_RAY)
            H = np.maximum(H, 4.0)
            shelter += np.where(np.isfinite(d), np.exp(-d / (2.5 * H)), 0.0) / 3
        # canyon / wind-tunnel: walls close on BOTH sides here and a bit upwind
        ux, uy = upwind_vec(deg)
        lx, ly = -uy, ux
        canyon_f = np.ones(len(px))
        for back in (0.0, 15.0):  # walls must exist here AND 15 m upwind
            qx, qy = px + ux * back, py + uy * back
            dl, _ = ray_hits(grid, x0, y0, qx, qy, lx, ly, LAT_RAY)
            dr, _ = ray_hits(grid, x0, y0, qx, qy, -lx, -ly, LAT_RAY)
            narrow = np.clip(1 - (dl + dr) / (2 * LAT_RAY), 0, 1)  # open side -> inf -> 0
            canyon_f = np.minimum(canyon_f, narrow)
        accel = 1 + 0.6 * canyon_f * (1 - shelter)
        exp_w = (1 - 0.85 * shelter) * accel
        exp_r = 1 - 0.5 * shelter
        wind[:, s] = np.bincount(se, weights=exp_w, minlength=len(gb.edges)) / counts
        rain[:, s] = np.bincount(se, weights=exp_r, minlength=len(gb.edges)) / counts
        canyon[:, s] = np.bincount(se, weights=accel - 1, minlength=len(gb.edges)) / counts

    sheltered = kinds == INDOOR
    covered = kinds == COVERED
    wind[sheltered] = 0
    rain[sheltered | covered] = 0
    canyon[sheltered] = 0
    wind[covered] *= 0.7  # canopies block some wind
    return wind, rain, canyon


# ----------------------------------------------------------------------------
def collect_places(elements, buildings):
    places = []
    for b in buildings:
        if b["name"] and not b["roof_only"]:
            c = b["poly"].representative_point()
            places.append({"name": b["name"], "x": c.x, "y": c.y})
    for el in elements:
        tags = el.get("tags", {})
        if "building" in tags or not tags.get("name"):
            continue
        if not ({"shop", "amenity"} & set(tags)):
            continue
        if el["type"] == "node":
            x, y = to_xy(el["lat"], el["lon"])
        elif "bounds" in el:
            bd = el["bounds"]
            x, y = to_xy((bd["minlat"] + bd["maxlat"]) / 2, (bd["minlon"] + bd["maxlon"]) / 2)
        else:
            continue
        places.append({"name": tags["name"], "x": x, "y": y})
    seen, uniq = set(), []
    for p in sorted(places, key=lambda p: p["name"]):
        if p["name"] not in seen:
            seen.add(p["name"])
            uniq.append(p)
    return uniq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list-buildings", action="store_true")
    args = ap.parse_args()

    elements = json.loads(RAW.read_text())["elements"]
    buildings = parse_buildings(elements)
    if args.list_buildings:
        for n in sorted({b["name"] for b in buildings if b["name"]}):
            print(n)
        return
    cfg = json.loads(SHORTCUTS.read_text())
    entrances = [to_xy(el["lat"], el["lon"]) for el in elements
                 if el["type"] == "node" and ({"entrance", "door"} & set(el.get("tags", {})))]
    print(f"{len(buildings)} buildings, {len(entrances)} mapped entrances")

    gb = GraphBuilder()
    build_walk_graph(elements, gb)
    main_nodes = largest_component(gb)
    print(f"Walk graph: {len(gb.xy)} nodes, {len(gb.edges)} edges "
          f"(main component {len(main_nodes)} nodes)")
    apply_shortcuts(gb, buildings, entrances, cfg, main_nodes)

    # keep only the connected walkable network (hubs attach to it)
    keep = largest_component(gb)
    remap = {old: new for new, old in enumerate(sorted(keep))}
    gb.xy = [gb.xy[o] for o in sorted(keep)]
    gb.edges = [(remap[u], remap[v], *r) for (u, v, *r) in gb.edges if u in remap and v in remap]

    E = np.array([(u, v, l, k, hr, nm) for (u, v, l, k, hr, nm) in gb.edges], dtype=np.float64)
    kinds = E[:, 3].astype(np.int8)
    wind, rain, canyon = compute_exposure(gb, buildings, kinds)

    np.savez_compressed(
        OUT_NPZ,
        node_xy=np.array(gb.xy, dtype=np.float64),
        edge_u=E[:, 0].astype(np.int32), edge_v=E[:, 1].astype(np.int32),
        edge_len=E[:, 2].astype(np.float32), edge_kind=kinds,
        edge_hours=E[:, 4].astype(np.int16), edge_name=E[:, 5].astype(np.int32),
        wind=wind, rain=rain, canyon=canyon,
    )
    OUT_META.write_text(json.dumps({
        "hours": gb.hours,
        "names": gb.names,
        "places": collect_places(elements, buildings),
        "kinds": {"0": "outdoor", "1": "covered", "2": "indoor", "3": "road"},
    }))
    print(f"Saved {OUT_NPZ.name}: {len(gb.xy)} nodes, {len(gb.edges)} edges; "
          f"indoor={int((kinds == INDOOR).sum())} covered={int((kinds == COVERED).sum())}")


if __name__ == "__main__":
    main()
