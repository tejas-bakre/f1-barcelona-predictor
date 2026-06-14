"""
Stage 2: Gradient Boosting model predicting each driver's race finishing
position for the upcoming Barcelona GP.
"""

import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import joblib
import os

from config import CURRENT_YEAR, RACE_MODEL_PATH, MODELS_DIR
from src import data_fetcher as df_
from src.feature_engineering import build_race_features, RACE_FEATURE_COLS


def _target_round():
    import config
    if config.TARGET_ROUND:
        return config.TARGET_ROUND
    return df_.get_target_round(CURRENT_YEAR)


def build_training_set(year, target_round):
    rounds = df_.get_completed_rounds(year, target_round)
    rows = []
    for r in rounds:
        if r < 2:
            continue
        try:
            actual_r = df_.get_session_results(year, r, "R")
        except Exception:
            continue
        if actual_r.empty:
            continue

        driver_list = dict(zip(actual_r["Driver"], actual_r["Team"]))
        grid_positions = dict(zip(actual_r["Driver"], actual_r["GridPosition"]))

        feats = build_race_features(year, r, grid_positions, driver_list=driver_list)
        feats = feats.merge(actual_r[["Driver", "Position"]], on="Driver", how="inner")
        feats = feats.rename(columns={"Position": "target_race_position"})
        feats["Round"] = r
        rows.append(feats)

    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def train(year=CURRENT_YEAR, target_round=None):
    if target_round is None:
        target_round = _target_round()

    data = build_training_set(year, target_round)
    if data.empty or len(data) < 10:
        raise RuntimeError(
            "Not enough historical rounds completed yet to train the race "
            "model. Run again after more races have happened, or lower "
            "N_RECENT_RACES in config.py."
        )

    X = data[RACE_FEATURE_COLS]
    y = data["target_race_position"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = GradientBoostingRegressor(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.05,
        random_state=42,
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    print(f"[Race model] rows={len(data)} | Holdout MAE = {mae:.3f} positions")

    importance = sorted(zip(RACE_FEATURE_COLS, model.feature_importances_),
                         key=lambda x: -x[1])
    print("Feature importances:")
    for name, val in importance:
        print(f"  {name:25s} {val:.3f}")

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(model, RACE_MODEL_PATH)
    print(f"Saved model -> {RACE_MODEL_PATH}")
    return model, mae


if __name__ == "__main__":
    train()
