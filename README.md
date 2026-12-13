# Purdue WindPath

Walking directions around Purdue's West Lafayette campus that avoid wind and rain.

## Run it

```
pip install -r requirements.txt
python -m uvicorn app.main:app --port 8000
```
Open http://localhost:8000

## Rebuild the data (only needed after changing shortcuts or refreshing the map)

```
python scripts/fetch_campus.py     # campus paths/buildings from OpenStreetMap -> data/osm_raw.json
python scripts/build_graph.py      # walking graph + wind exposure tables     -> data/graph.npz
python scripts/train_model.py      # weather nowcast model                      -> data/nowcast_model.joblib
```
Restart the server afterwards.

## How it works

| Piece | File | What it does |
|---|---|---|
| Map data | `scripts/fetch_campus.py` | Footpaths, buildings (with heights where known), entrances, covered/tunnel paths |
| Shortcuts | `shortcuts.json` | Hand-curated tunnels (Rawls-Krannert, PMU-Stewart), walk-through buildings (Stewart, PMU, ...), opening hours |
| Wind exposure | `scripts/build_graph.py` | For each of 16 wind directions, ray-casts upwind against a 2 m building raster: **shelter** (how close the upwind building is relative to its height) and **wind tunnels** (buildings on both sides, narrow gap, lined up with the wind = Venturi speed-up). Precomputed once, so a route only needs table lookups |
| Weather ML | `scripts/train_model.py`, `app/features.py` | Gradient-boosted models trained on hourly West Lafayette weather from 2014 onward. Predict next-hour wind, gusts, and rain chance. Held-out skill vs. "same as now": gusts -33% error, rain AUC 0.94 |
| Live weather | `app/weather.py` | Open-Meteo current conditions + ML nowcast, blended with the forecast, cached 10 min |
| Routing | `app/router.py` | Dijkstra. Cost per segment = length x (1 + comfort x (wind penalty + rain penalty)). Walking into a headwind costs more than a tailwind; cold makes wind worse; indoor/tunnel segments have zero weather cost and are skipped when the building is closed |
| Web app | `web/index.html` | MapLibre vector map (OpenFreeMap Positron style, no API key), campus building labels, 3D buildings, wind-exposure layer, nickname/typo-tolerant search (`aliases.json`), comfort slider, building hours, what-if weather |

## Adding shortcuts

Edit `shortcuts.json`, then re-run `python scripts/build_graph.py`.
- Use `python scripts/build_graph.py --list-buildings` for exact building names (PMU is "Purdue Student Union" in OpenStreetMap).
- `tunnels`: building-to-building indoor connections.
- `pass_through`: buildings you can cut through.
- `links`: any sheltered connection between two `[lat, lon]` points (breezeways, covered walks).
- Hours are local time, e.g. `"07:00-23:00"`. **The hours currently in the file are placeholders; please correct them.**

## Known limits / next steps
- Wind model is a geometric heuristic (not CFD). Tune against reality: walk known windy spots and adjust constants in `build_graph.py` (`2.5 * H` shelter decay, `0.6` tunnel boost).
- Training data is gridded reanalysis, not a campus sensor. Next: add Purdue Airport (KLAF) station observations, and/or your own wind-meter readings at specific spots to learn per-location corrections.
- Building heights default to 10 m where OSM lacks them.
- Mobile app: the API is already separate from the UI, so a React Native/Expo or PWA client can reuse `/api/route`, `/api/weather`, `/api/windmap` unchanged.

