"""
End-to-end pipeline for the Barcelona GP prediction:

1. Load Stage 1 qualifying model, predict quali order, grid.
2. Use that predicted grid as input to Stage 2 race model, predicted
   race finishing order, winner.

Run:
    python -m src.predict
"""

import os
import joblib
import pandas as pd

from config import CURRENT_YEAR, QUALI_MODEL_PATH, RACE_MODEL_PATH
from src import data_fetcher as df_
from src import weather as weather_
from src.feature_engineering import (
    build_qualifying_features, QUALI_FEATURE_COLS,
    build_race_features, RACE_FEATURE_COLS,
)
from src.train_qualifying import train as train_quali, _target_round
from src.train_race import train as train_race


def load_or_train(path, train_fn):
    if os.path.exists(path):
        return joblib.load(path)
    print(f"No saved model at {path}, training now...")
    model, _ = train_fn()
    return model


def predict():
    target_round = _target_round()
    print(f"Target round: {target_round} (year {CURRENT_YEAR})")

    driver_list = df_.get_driver_team_map(CURRENT_YEAR, target_round)

    # Stage 1: Qualifying
    quali_model = load_or_train(QUALI_MODEL_PATH, train_quali)
    quali_feats = build_qualifying_features(CURRENT_YEAR, target_round, driver_list=driver_list)
    quali_feats["predicted_quali_score"] = quali_model.predict(quali_feats[QUALI_FEATURE_COLS])

    # Lower score = better (closer to pole). Rank to get an integer grid.
    quali_feats = quali_feats.sort_values("predicted_quali_score").reset_index(drop=True)
    quali_feats["predicted_grid"] = range(1, len(quali_feats) + 1)

    grid_positions = dict(zip(quali_feats["Driver"], quali_feats["predicted_grid"]))

    print("\n Predicted Qualifying Order / Starting Grid ")
    print(quali_feats[["predicted_grid", "Driver", "Team", "predicted_quali_score"]]
          .to_string(index=False))

    # Stage 2: Race 
    race_model = load_or_train(RACE_MODEL_PATH, train_race)
    race_feats = build_race_features(CURRENT_YEAR, target_round, grid_positions, driver_list=driver_list)
    race_feats["predicted_race_score"] = race_model.predict(race_feats[RACE_FEATURE_COLS])

    race_feats = race_feats.sort_values("predicted_race_score").reset_index(drop=True)
    race_feats["predicted_finish"] = range(1, len(race_feats) + 1)

    print("\n Predicted Race Result ")
    print(race_feats[["predicted_finish", "Driver", "Team", "grid_position",
                       "predicted_race_score"]].to_string(index=False))

    winner = race_feats.iloc[0]
    print(f"\nPredicted winner: {winner['Driver']} ({winner['Team']}), "
          f"starting P{int(winner['grid_position'])}")

    w = weather_.get_race_weather()
    print(f"\nWeather used (source: {w['source']}): "
          f"air {w['air_temp']:.1f}C, track {w['track_temp']:.1f}C, "
          f"rain prob {w['rain_probability']*100:.0f}%, "
          f"wind {w['wind_speed']:.1f} m/s")

    out_path = "data/processed/barcelona_2026_prediction.csv"
    os.makedirs("data/processed", exist_ok=True)
    race_feats.merge(
        quali_feats[["Driver", "predicted_grid"]], on="Driver", how="left", suffixes=("", "_q")
    ).to_csv(out_path, index=False)
    print(f"\nSaved full prediction table : {out_path}")

    return quali_feats, race_feats


if __name__ == "__main__":
    predict()
