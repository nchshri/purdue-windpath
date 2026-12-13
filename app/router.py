"""Weather-aware routing over the precomputed campus graph."""
import json
import math
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

import networkx as nx
import numpy as np

from .geo import N_DIRS, to_latlon, to_xy, upwind_vec

ROOT = Path(__file__).resolve().parents[1]
TZ = ZoneInfo("America/Indiana/Indianapolis")
WALK_SPEED = 1.35      # m/s
DOOR_PENALTY = 8.0     # metres-equivalent for each door (opening doors, stairs)
OUTDOOR, COVERED, INDOOR, ROAD = 0, 1, 2, 3
KIND_NAMES = {0: "outdoor", 1: "covered", 2: "indoor", 3: "road"}


class Campus:
    def __init__(self):
        z = np.load(ROOT / "data" / "graph.npz")
        self.xy = z["node_xy"]
        self.eu, self.ev = z["edge_u"], z["edge_v"]
        self.elen, self.ekind = z["edge_len"], z["edge_kind"]
        self.ehours, self.ename = z["edge_hours"], z["edge_name"]
        self.wind, self.rain, self.canyon = z["wind"], z["rain"], z["canyon"]
        meta = json.loads((ROOT / "data" / "graph_meta.json").read_text())
        self.hours, self.names = meta["hours"], meta["names"]
        self.places = [{"name": p["name"], "lat": round(to_latlon(p["x"], p["y"])[0], 6),
                        "lon": round(to_latlon(p["x"], p["y"])[1], 6)} for p in meta["places"]]

        self.G = nx.Graph()
        for e in range(len(self.eu)):
            u, v = int(self.eu[e]), int(self.ev[e])
            if self.G.has_edge(u, v) and self.elen[self.G[u][v]["e"]] <= self.elen[e]:
                continue
            self.G.add_edge(u, v, e=e)
        # nodes you can start/end at = touch at least one non-indoor edge
        snap = set()
        for e in range(len(self.eu)):
            if self.ekind[e] != INDOOR:
                snap.add(int(self.eu[e]))
                snap.add(int(self.ev[e]))
        self.snap_ids = np.array(sorted(snap))
        self.snap_xy = self.xy[self.snap_ids]

    # ------------------------------------------------------------------
    def nearest(self, lat, lon):
        x, y = to_xy(lat, lon)
        d = np.hypot(self.snap_xy[:, 0] - x, self.snap_xy[:, 1] - y)
        return int(self.snap_ids[int(np.argmin(d))])

    def _open_mask(self, when):
        t = when.hour * 60 + when.minute
        mask = [True]
        for s in self.hours[1:]:
            try:
                a, b = s.split("-")
                ta = int(a[:2]) * 60 + int(a[3:5])
                tb = int(b[:2]) * 60 + int(b[3:5])
                mask.append(ta <= t < tb if ta <= tb else (t >= ta or t < tb))
            except Exception:
                mask.append(True)
        return np.array(mask)

    def penalties(self, cond):
        """Per-edge wind & rain penalty per metre (direction-independent part)."""
        deg = cond["wind_dir"] % 360
        f = deg / (360 / N_DIRS)
        s0, w = int(f) % N_DIRS, f - int(f)
        s1 = (s0 + 1) % N_DIRS
        wind_exp = (1 - w) * self.wind[:, s0] + w * self.wind[:, s1]
        rain_exp = (1 - w) * self.rain[:, s0] + w * self.rain[:, s1]
        canyon = (1 - w) * self.canyon[:, s0] + w * self.canyon[:, s1]

        eff = 0.65 * cond["wind"] + 0.35 * cond["gust"]           # m/s at 10 m
        ped = eff * 0.75                                         # rough pedestrian level
        wind_level = max(0.0, ped - 2.5) / 4.0                   # 0 when calm
        cold = 1.0 + min(1.0, max(0.0, (5 - cond.get("temp", 10)) / 20))
        wind_pen = wind_exp * wind_level * cold
        rain_level = min(4.0, max(cond.get("rain_rate", 0), 1.5 * cond.get("rain_prob", 0))) * 0.6
        rain_pen = rain_exp * rain_level * (1 + 0.1 * eff / 5)
        return wind_pen, rain_pen, canyon, wind_exp

    def route(self, a, b, cond, comfort=1.0, when=None, mode="comfort", ignore_hours=False):
        when = when or datetime.now(TZ)
        open_mask = np.ones(len(self.hours), bool) if ignore_hours else self._open_mask(when)
        wind_pen, rain_pen, _, _ = self.penalties(cond)
        ux, uy = upwind_vec(cond["wind_dir"])
        xy, eu = self.xy, self.eu

        def weight(u, v, d):
            e = d["e"]
            if not open_mask[self.ehours[e]]:
                return None
            L = float(self.elen[e])
            if self.ekind[e] == INDOOR and self.ename[e] and \
                    self.names[self.ename[e]].startswith("Through"):
                L += DOOR_PENALTY / 2
            if mode == "shortest":
                return L
            dx, dy = xy[v, 0] - xy[u, 0], xy[v, 1] - xy[u, 1]
            n = math.hypot(dx, dy) or 1.0
            head = (dx * ux + dy * uy) / n          # +1 = walking straight into the wind
            wp = wind_pen[e] * (1 + 0.35 * head)
            return L * (1 + comfort * (wp + rain_pen[e]))

        try:
            path = nx.dijkstra_path(self.G, a, b, weight=weight)
        except nx.NetworkXNoPath:
            return None
        return self._describe(path, wind_pen, rain_pen, cond)

    def _describe(self, path, wind_pen, rain_pen, cond):
        segs, dist, walk_m, exposed, indoor_m, discomfort = [], 0.0, 0.0, 0.0, 0.0, 0.0
        used = []
        for u, v in zip(path, path[1:]):
            e = self.G[u][v]["e"]
            k = int(self.ekind[e])
            geo = float(math.hypot(*(self.xy[v] - self.xy[u])))
            if k == ROAD:
                geo = float(self.elen[e]) / 1.4
            dist += geo
            wp, rp = float(wind_pen[e]), float(rain_pen[e])
            discomfort += geo * (wp + rp)
            if k == INDOOR:
                indoor_m += geo
            elif wp + rp > 0.4:
                exposed += geo
            name = self.names[self.ename[e]] if self.ename[e] else ""
            if k in (INDOOR, COVERED) and name and (not used or used[-1] != name):
                used.append(name)
            la1, lo1 = to_latlon(*self.xy[u])
            la2, lo2 = to_latlon(*self.xy[v])
            segs.append({"a": [round(la1, 6), round(lo1, 6)], "b": [round(la2, 6), round(lo2, 6)],
                         "kind": KIND_NAMES[k], "wind": round(wp, 2), "rain": round(rp, 2),
                         "name": name if k in (INDOOR, COVERED) else ""})
        return {
            "segments": segs,
            "distance_m": round(dist),
            "minutes": round(dist / WALK_SPEED / 60, 1),
            "exposed_m": round(exposed),
            "indoor_m": round(indoor_m),
            "discomfort": round(discomfort),
            "shortcuts_used": used,
        }

    def windmap(self, cond):
        """Outdoor segments with their current wind exposure + wind-tunnel boost."""
        wind_pen, _, canyon, wind_exp = self.penalties(cond)
        out = []
        for e in range(len(self.eu)):
            if self.ekind[e] == INDOOR:
                continue
            la1, lo1 = to_latlon(*self.xy[self.eu[e]])
            la2, lo2 = to_latlon(*self.xy[self.ev[e]])
            out.append([round(la1, 5), round(lo1, 5), round(la2, 5), round(lo2, 5),
                        round(float(wind_exp[e]), 2), round(float(canyon[e]), 2)])
        return out


@lru_cache(maxsize=1)
def campus():
    return Campus()
