# F1 Barcelona GP Predictor (2-Stage Model)

Predicts the **2026 Spanish Grand Prix (Circuit de Barcelona-Catalunya, June 14)** in two stages:

1. **Stage 1 - Qualifying model**: GradientBoostingRegressor predicts each driver's
   qualifying position, using current-season form, team form, and historical
   performance at this circuit.
2. **Stage 2 - Race model**: GradientBoostingRegressor predicts each driver's
   race finishing position, using the **predicted grid from Stage 1** as a
   feature, plus season form, track history, and weather.

All data is pulled live via the [FastF1](https://docs.fastf1.dev/) library
(Ergast + official F1 timing data). FastF1 itself
does not need an API key, but a free **OpenWeatherMap** key is used for the
race-day weather forecast.

## Folder structure

```
f1-barcelona-predictor/
├── config.py                  # season/round/circuit settings + API key
├── requirements.txt
├── cache/                      # FastF1 cache (auto-populated)
├── data/
│   ├── raw/                    # raw session pulls (parquet)
│   └── processed/              # feature tables
├── models/                      # trained model files (.pkl)
└── src/
    ├── data_fetcher.py          # FastF1 session/result pulls
    ├── feature_engineering.py    # form, track-history, weather features
    ├── weather.py                # OpenWeatherMap forecast
    ├── train_qualifying.py       # Stage 1 training + MAE eval
    ├── train_race.py             # Stage 2 training + MAE eval
    └── predict.py                # end-to-end pipeline -> final prediction
```

## Setup

```bash
pip install -r requirements.txt
```

Edit `config.py`:
- `WEATHER_API_KEY` — your OpenWeatherMap key
- `CURRENT_YEAR`, `TARGET_ROUND` — set `TARGET_ROUND` to the round number of
  the 2026 Spanish GP once you confirm it from the season calendar
  (`src/data_fetcher.get_event_schedule(2026)` will print it for you).

## Run order

```bash
python -m src.train_qualifying    # trains Stage 1, prints MAE
python -m src.train_race          # trains Stage 2, prints MAE
python -m src.predict              # full pipeline: grid + race winner prediction
```

## Features used

**Qualifying model**
- Driver avg/best qualifying position over last N races (current season)
- Driver avg championship points over last N races
- Team-mate-pair avg qualifying position (team form)
- Driver's historical qualifying position at Barcelona-Catalunya (last 5 yrs)
- Driver's historical best lap delta to pole at this circuit
- Current championship standing (points, position)

**Race model**
- Predicted grid position (from Stage 1)
- Grid to finish historical delta for this driver at Barcelona-Catalunya
- Driver/team avg race finish over last N races (current season)
- Team season points share
- Historical race finishing position at this circuit
- Weather: rain probability, air temp, track temp, wind — used as
  multiplier features since wet races increase position-change variance
  (drivers with strong wet-weather history at this track get a feature flag)

## Notes / honesty about limitations

- Sample sizes are small (one season + ~5 years of one circuit), so this is
  a *simple* baseline — gradient boosting
  with shallow trees, not a deep model.
- DNFs are encoded as finishing position = 21 (last+1) rather than dropped,
  so the model learns DNF risk implicitly but this caps MAE interpretation.
- Driver line-up changes (new rookies, mid-season swaps) have no current-season
  history; `feature_engineering.py` falls back to team-average values for these.
