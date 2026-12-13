"""Feature engineering shared by training (scripts/train_model.py) and live inference (app/weather.py).

Input: an hourly DataFrame indexed by UTC timestamp with columns
  wind_speed_10m (m/s), wind_gusts_10m (m/s), wind_direction_10m (deg),
  precipitation (mm), temperature_2m (C), relative_humidity_2m (%),
  pressure_msl (hPa), cloud_cover (%)
"""
import numpy as np
import pandas as pd

HOURLY_VARS = ["wind_speed_10m", "wind_gusts_10m", "wind_direction_10m", "precipitation",
               "temperature_2m", "relative_humidity_2m", "pressure_msl", "cloud_cover"]
LAGS = (1, 2, 3)
LAGGED = ["wind_speed_10m", "wind_gusts_10m", "precipitation", "pressure_msl"]

TARGETS = {
    "wind_next": "wind_speed_10m",
    "gust_next": "wind_gusts_10m",
    "rain_next": "precipitation",  # classifier: >= RAIN_MM
}
RAIN_MM = 0.2


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=df.index)
    for c in HOURLY_VARS:
        if c != "wind_direction_10m":
            f[c] = df[c]
    rad = np.radians(df["wind_direction_10m"])
    f["dir_sin"], f["dir_cos"] = np.sin(rad), np.cos(rad)
    # wind vector components carry direction+speed jointly
    f["u"], f["v"] = df["wind_speed_10m"] * f["dir_sin"], df["wind_speed_10m"] * f["dir_cos"]
    for c in LAGGED:
        for lag in LAGS:
            f[f"{c}_lag{lag}"] = df[c].shift(lag)
    f["pressure_tend3"] = df["pressure_msl"] - df["pressure_msl"].shift(3)
    f["gust_factor"] = df["wind_gusts_10m"] / df["wind_speed_10m"].clip(lower=0.5)
    f["precip_3h"] = df["precipitation"].rolling(3).sum()
    idx = df.index
    # local solar-ish hour for diurnal mixing (Indiana ~ UTC-5)
    hour = (idx.hour - 5) % 24
    f["hour_sin"], f["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    doy = idx.dayofyear
    f["doy_sin"], f["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    return f


def make_targets(df: pd.DataFrame) -> pd.DataFrame:
    t = pd.DataFrame(index=df.index)
    t["wind_next"] = df["wind_speed_10m"].shift(-1)
    t["gust_next"] = df["wind_gusts_10m"].shift(-1)
    t["rain_next"] = (df["precipitation"].shift(-1) >= RAIN_MM).astype(float)
    t.loc[df["precipitation"].shift(-1).isna(), "rain_next"] = np.nan
    return t
