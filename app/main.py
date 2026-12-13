"""FastAPI server.  Run:  python -m uvicorn app.main:app --reload  then open http://localhost:8000"""
import json
import unicodedata
from collections import OrderedDict
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .geo import DIR_NAMES, sector_of
from .router import TZ, campus
from .weather import get_weather

ROOT = Path(__file__).resolve().parents[1]
app = FastAPI(title="Purdue WindPath")
_route_cache: "OrderedDict[tuple, dict]" = OrderedDict()


def conditions(wind_dir, wind, gust, rain, temp):
    """Live conditions, with any manual overrides (for 'what if' testing)."""
    w = get_weather()["routing"].copy()
    if wind_dir is not None: w["wind_dir"] = wind_dir
    if wind is not None: w["wind"] = wind
    if gust is not None: w["gust"] = gust
    elif wind is not None: w["gust"] = max(w["gust"], wind * 1.4)
    if rain is not None:
        w["rain_rate"], w["rain_prob"] = rain, 1.0 if rain >= 0.2 else 0.0
    if temp is not None: w["temp"] = temp
    return w


@app.get("/api/weather")
def weather():
    w = get_weather()
    w["routing"]["sector"] = DIR_NAMES[sector_of(w["routing"]["wind_dir"])]
    return w


def _norm(s):
    s = unicodedata.normalize("NFKD", s)
    return " ".join("".join(ch for ch in s if not unicodedata.combining(ch)).lower().split())


@app.get("/api/places")
def places():
    """Places + search nicknames (aliases.json and the short names in shortcuts.json)."""
    nick = {}
    try:
        for name, al in json.loads((ROOT / "aliases.json").read_text(encoding="utf-8")).items():
            if not name.startswith("_"):
                nick.setdefault(_norm(name), []).extend(al)
        for short, name in json.loads((ROOT / "shortcuts.json").read_text(encoding="utf-8"))["aliases"].items():
            nick.setdefault(_norm(name), []).append(short)
    except (OSError, ValueError, KeyError):
        pass
    out = []
    for p in campus().places:
        al = nick.get(_norm(p["name"]), [])
        out.append({**p, "aliases": sorted(set(al), key=al.index)})
    return out


@app.get("/api/route")
def route(frm: str = Query(..., alias="from"), to: str = Query(...),
          comfort: float = 1.0, at: str | None = None, ignore_hours: bool = False,
          wind_dir: float | None = None, wind: float | None = None, gust: float | None = None,
          rain: float | None = None, temp: float | None = None):
    c = campus()
    try:
        a = c.nearest(*map(float, frm.split(",")))
        b = c.nearest(*map(float, to.split(",")))
    except ValueError:
        raise HTTPException(400, "from/to must be 'lat,lon'")
    cond = conditions(wind_dir, wind, gust, rain, temp)
    when = datetime.now(TZ)
    if at:
        hh, mm = map(int, at.split(":"))
        when = when.replace(hour=hh, minute=mm)

    key = (a, b, round(comfort, 2), ignore_hours, when.hour, when.minute // 15,
           round(cond["wind_dir"] / 5), round(cond["wind"], 1), round(cond["gust"], 1),
           round(cond["rain_rate"], 1), round(cond["rain_prob"], 1), round(cond["temp"]))
    if key in _route_cache:
        _route_cache.move_to_end(key)
        return _route_cache[key]

    best = c.route(a, b, cond, comfort=comfort, when=when, ignore_hours=ignore_hours)
    short = c.route(a, b, cond, when=when, mode="shortest")
    if best is None:
        raise HTTPException(404, "No walkable route found")
    # Would a closed building have helped? Tell the user instead of silently routing around it.
    closed = None
    if not ignore_hours:
        alt = c.route(a, b, cond, comfort=comfort, when=when, ignore_hours=True)
        if alt and alt["discomfort"] < best["discomfort"] * 0.95:
            missed = [s for s in alt["shortcuts_used"] if s not in best["shortcuts_used"]]
            if missed:
                closed = {"shortcuts": missed, "minutes": alt["minutes"],
                          "discomfort_saved_pct": round(100 * (1 - alt["discomfort"] / max(best["discomfort"], 1)))}
    res = {"conditions": cond, "best": best, "shortest": short, "closed_now": closed,
           "time_used": when.strftime("%H:%M")}
    _route_cache[key] = res
    if len(_route_cache) > 500:
        _route_cache.popitem(last=False)
    return res


@app.get("/api/windmap")
def windmap(wind_dir: float | None = None, wind: float | None = None):
    return campus().windmap(conditions(wind_dir, wind, None, None, None))


@app.get("/")
def index():
    return FileResponse(ROOT / "web" / "index.html")


app.mount("/web", StaticFiles(directory=ROOT / "web"), name="web")
