"""Train the next-hour weather nowcast model for Purdue's campus.

1. Downloads ~12 years of hourly weather for West Lafayette from the Open-Meteo
   historical archive (free, no key). Cached in data/weather_history.csv.
2. Trains gradient-boosted models predicting, one hour ahead:
     - sustained wind speed, wind gusts  (regression)
     - probability of rain >= 0.2 mm     (classification)
3. Reports skill vs. a "persistence" baseline (next hour = this hour) on the
   most recent 2 years, which were held out of training.
4. Saves data/nowcast_model.joblib

Run:  python scripts/train_model.py            (use cached history if present)
      python scripts/train_model.py --refresh  (re-download history)
"""
import argparse
import sys
from datetime import date, timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import brier_score_loss, mean_absolute_error, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.features import HOURLY_VARS, make_features, make_targets  # noqa: E402

LAT, LON = 40.4259, -86.9150
HIST = ROOT / "data" / "weather_history.csv"
MODEL = ROOT / "data" / "nowcast_model.joblib"
START = date(2014, 1, 1)


def download():
    end = date.today() - timedelta(days=7)  # archive lags real time by a few days
    print(f"Downloading hourly history {START} .. {end} from Open-Meteo archive ...")
    r = requests.get("https://archive-api.open-meteo.com/v1/archive", params={
        "latitude": LAT, "longitude": LON,
        "start_date": START.isoformat(), "end_date": end.isoformat(),
        "hourly": ",".join(HOURLY_VARS),
        "wind_speed_unit": "ms", "timezone": "UTC",
    }, timeout=300)
    r.raise_for_status()
    h = r.json()["hourly"]
    df = pd.DataFrame(h)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.set_index("time")
    df.to_csv(HIST)
    print(f"  {len(df)} hours saved -> {HIST}")
    return df


def load(refresh):
    if HIST.exists() and not refresh:
        df = pd.read_csv(HIST, index_col=0, parse_dates=True)
        df.index = pd.to_datetime(df.index, utc=True)
        return df
    return download()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()

    df = load(args.refresh).interpolate(limit=3)
    X, Y = make_features(df), make_targets(df)
    ok = X.notna().all(axis=1) & Y.notna().all(axis=1)
    X, Y = X[ok], Y[ok]
    split = X.index.max() - pd.Timedelta(days=730)
    tr, te = X.index <= split, X.index > split
    print(f"Train {tr.sum()} h (to {split.date()}), test {te.sum()} h")

    models = {}
    for name, col in (("wind_next", "wind_speed_10m"), ("gust_next", "wind_gusts_10m")):
        m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.06,
                                          max_leaf_nodes=48, random_state=0)
        m.fit(X[tr], Y.loc[tr, name])
        pred = m.predict(X[te])
        mae = mean_absolute_error(Y.loc[te, name], pred)
        base = mean_absolute_error(Y.loc[te, name], X.loc[te, col])
        print(f"  {name:10s} MAE {mae:.3f} m/s   persistence {base:.3f} m/s   "
              f"improvement {100 * (1 - mae / base):.1f}%")
        models[name] = m

    clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.06,
                                         max_leaf_nodes=48, random_state=0)
    clf.fit(X[tr], Y.loc[tr, "rain_next"])
    p = clf.predict_proba(X[te])[:, 1]
    y = Y.loc[te, "rain_next"]
    persist = (X.loc[te, "precipitation"] >= 0.2).astype(float)
    print(f"  rain_next  AUC {roc_auc_score(y, p):.3f}   Brier {brier_score_loss(y, p):.4f}   "
          f"persistence Brier {brier_score_loss(y, persist):.4f}")
    models["rain_next"] = clf

    joblib.dump({"models": models, "features": list(X.columns),
                 "trained_through": str(X.index.max())}, MODEL)
    print(f"Saved -> {MODEL}")


if __name__ == "__main__":
    main()
