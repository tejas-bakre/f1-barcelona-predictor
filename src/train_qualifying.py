"""
Stage 1: Gradient Boosting model predicting each driver's qualifying
position for the upcoming Barcelona GP.
"""

import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import joblib
import os

from config import CURRENT_YEAR, QUALI_MODEL_PATH, MODELS_DIR
from src import data_fetcher as df_
from src.feature_engineering import build_qualifying_features, QUALI_FEATURE_COLS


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
            continue  # need at least 1 prior round for "form"
        try:
            actual_q = df_.get_session_results(year, r, "Q")
        except Exception:
            continue
        if actual_q.empty:
            continue

        driver_list = dict(zip(actual_q["Driver"], actual_q["Team"]))
        feats = build_qualifying_features(year, r, driver_list=driver_list)
        feats = feats.merge(actual_q[["Driver", "Position"]], on="Driver", how="inner")
        feats = feats.rename(columns={"Position": "target_quali_position"})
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
            "Not enough historical rounds completed yet to train the "
            "qualifying model. Run again after more races have happened, "
            "or lower N_RECENT_RACES in config.py."
        )

    X = data[QUALI_FEATURE_COLS]
    y = data["target_quali_position"]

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
    print(f"[Qualifying model] rows={len(data)} | Holdout MAE = {mae:.3f} positions")

    # Feature importance for transparency
    importance = sorted(zip(QUALI_FEATURE_COLS, model.feature_importances_),
                         key=lambda x: -x[1])
    print("Feature importances:")
    for name, val in importance:
        print(f"  {name:25s} {val:.3f}")

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(model, QUALI_MODEL_PATH)
    print(f"Saved model : {QUALI_MODEL_PATH}")
    return model, mae


if __name__ == "__main__":
    train()
