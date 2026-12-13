"""Live weather for campus (Open-Meteo, cached) + ML nowcast for the next hour."""
import threading
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests

from .features import HOURLY_VARS, make_features

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "data" / "nowcast_model.joblib"
LAT, LON = 40.4259, -86.9150
CACHE_SECONDS = 600

_lock = threading.Lock()
_cache = {"t": 0.0, "data": None}
_bundle = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None


def _fetch():
    r = requests.get("https://api.open-meteo.com/v1/forecast", params={
        "latitude": LAT, "longitude": LON,
        "hourly": ",".join(HOURLY_VARS),
        "current": "wind_speed_10m,wind_gusts_10m,wind_direction_10m,precipitation,"
                   "temperature_2m,apparent_temperature,weather_code",
        "past_hours": 6, "forecast_hours": 3,
        "wind_speed_unit": "ms", "timezone": "UTC",
    }, timeout=20)
    r.raise_for_status()
    return r.json()


def _nowcast(j):
    """Run the ML model on the last few observed hours; blend with the NWP forecast."""
    h = pd.DataFrame(j["hourly"])
    h["time"] = pd.to_datetime(h["time"], utc=True)
    h = h.set_index("time").interpolate(limit=3)
    now = pd.Timestamp.now(tz="UTC").floor("h")
    past = h[h.index <= now]
    nxt = h[h.index == now + pd.Timedelta(hours=1)]
    nwp = None
    if len(nxt):
        row = nxt.iloc[0]
        nwp = {"wind": float(row.wind_speed_10m), "gust": float(row.wind_gusts_10m),
               "rain_mm": float(row.precipitation), "dir": float(row.wind_direction_10m)}
    ml = None
    if _bundle is not None and len(past) >= 4:
        feats = make_features(past).iloc[[-1]][_bundle["features"]]
        if feats.notna().all(axis=1).iloc[0]:
            m = _bundle["models"]
            ml = {"wind": float(m["wind_next"].predict(feats)[0]),
                  "gust": float(m["gust_next"].predict(feats)[0]),
                  "rain_prob": float(m["rain_next"].predict_proba(feats)[0, 1])}
    return ml, nwp


def get_weather(force=False):
    with _lock:
        if not force and _cache["data"] and time.time() - _cache["t"] < CACHE_SECONDS:
            return _cache["data"]
        j = _fetch()
        cur = j["current"]
        ml, nwp = _nowcast(j)
        # Conditions used for routing = worst-ish of now and the next ~hour (you'll be walking in it).
        wind, gust = cur["wind_speed_10m"], cur["wind_gusts_10m"]
        rain_rate = cur["precipitation"]
        rain_prob = 1.0 if rain_rate >= 0.2 else 0.0
        if ml and nwp:
            wind = max(wind, 0.5 * ml["wind"] + 0.5 * nwp["wind"])
            gust = max(gust, 0.5 * ml["gust"] + 0.5 * nwp["gust"])
            rain_prob = max(rain_prob, ml["rain_prob"], 1.0 if nwp["rain_mm"] >= 0.2 else 0.0)
            rain_rate = max(rain_rate, nwp["rain_mm"])
        elif ml:
            wind, gust = max(wind, ml["wind"]), max(gust, ml["gust"])
            rain_prob = max(rain_prob, ml["rain_prob"])
        data = {
            "fetched_at": int(time.time()),
            "current": cur,
            "nowcast_ml": ml,
            "forecast_next_hour": nwp,
            "routing": {
                "wind_dir": float(cur["wind_direction_10m"]),
                "wind": round(float(wind), 2),
                "gust": round(float(gust), 2),
                "rain_rate": round(float(rain_rate), 2),
                "rain_prob": round(float(rain_prob), 3),
                "temp": float(cur["temperature_2m"]),
            },
        }
        _cache.update(t=time.time(), data=data)
        return data
