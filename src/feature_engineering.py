"""
Builds feature tables for the qualifying model (Stage 1) and race model
(Stage 2).
"""

import pandas as pd
import numpy as np

from config import N_RECENT_RACES, CURRENT_YEAR, HISTORY_YEARS
from src import data_fetcher as df_


# Helper aggregations

def _form_table(recent_results: dict, value_col: str, group_col: str = "Driver"):
    if not recent_results:
        return pd.DataFrame(columns=[group_col, f"avg_{value_col}"])
    frames = []
    for r, df in recent_results.items():
        if df is None or df.empty:
            continue
        frames.append(df[[group_col, value_col]])
    if not frames:
        return pd.DataFrame(columns=[group_col, f"avg_{value_col}"])
    all_df = pd.concat(frames)
    agg = all_df.groupby(group_col)[value_col].mean().reset_index()
    agg = agg.rename(columns={value_col: f"avg_{value_col}"})
    return agg


def _track_history_table(track_results: dict, value_col: str, group_col: str = "Driver"):
    frames = []
    for y, df in track_results.items():
        if df is None or df.empty:
            continue
        frames.append(df[[group_col, value_col]])
    if not frames:
        return pd.DataFrame(columns=[group_col, f"track_{value_col}"])
    all_df = pd.concat(frames)
    agg = all_df.groupby(group_col)[value_col].mean().reset_index()
    agg = agg.rename(columns={value_col: f"track_{value_col}"})
    return agg


def _grid_to_finish_delta_table(track_results: dict):
    frames = []
    for y, df in track_results.items():
        if df is None or df.empty or "GridPosition" not in df.columns:
            continue
        tmp = df[["Driver", "GridPosition", "Position"]].copy()
        tmp["delta"] = tmp["GridPosition"] - tmp["Position"]
        frames.append(tmp[["Driver", "delta"]])
    if not frames:
        return pd.DataFrame(columns=["Driver", "track_grid_to_finish_delta"])
    all_df = pd.concat(frames)
    agg = all_df.groupby("Driver")["delta"].mean().reset_index()
    agg = agg.rename(columns={"delta": "track_grid_to_finish_delta"})
    return agg


# Stage 1: Qualifying features

def build_qualifying_features(year, round_num, driver_list=None):
    recent_q = df_.get_recent_results(year, round_num, "Q", N_RECENT_RACES)
    standings = df_.get_current_standings(year, round_num)
    track_q = df_.get_track_history(HISTORY_YEARS, "Q")

    driver_quali_form = _form_table(recent_q, "Position").rename(
        columns={"avg_Position": "driver_avg_quali_pos"})
    driver_time_form = _form_table(recent_q, "BestQualiTime").rename(
        columns={"avg_BestQualiTime": "driver_avg_quali_time"})
    track_quali_pos = _track_history_table(track_q, "Position").rename(
        columns={"track_Position": "track_avg_quali_pos"})

    if driver_list is None:
        driver_list = df_.get_driver_team_map(year, round_num)
    drivers = pd.DataFrame({"Driver": list(driver_list.keys())})
    drivers["Team"] = drivers["Driver"].map(driver_list)

    # Team-level qualifying form (avg of both cars) - recent_q already has Team
    team_quali_form = _form_table(recent_q, "Position", group_col="Team").rename(
        columns={"avg_Position": "team_avg_quali_pos"})

    feats = drivers.merge(driver_quali_form, on="Driver", how="left")
    feats = feats.merge(driver_time_form, on="Driver", how="left")
    feats = feats.merge(track_quali_pos, on="Driver", how="left")
    feats = feats.merge(team_quali_form, on="Team", how="left")
    feats = feats.merge(standings[["Driver", "Points", "StandingPosition"]], on="Driver", how="left")
    feats = feats.rename(columns={"Points": "standings_points", "StandingPosition": "standings_position"})

    fill_defaults = {
        "driver_avg_quali_pos": feats["driver_avg_quali_pos"].median() if feats["driver_avg_quali_pos"].notna().any() else 10,
        "driver_avg_quali_time": feats["driver_avg_quali_time"].median() if feats["driver_avg_quali_time"].notna().any() else 90.0,
        "track_avg_quali_pos": feats["track_avg_quali_pos"].median() if feats["track_avg_quali_pos"].notna().any() else 10,
        "team_avg_quali_pos": feats["team_avg_quali_pos"].median() if feats["team_avg_quali_pos"].notna().any() else 10,
        "standings_points": 0,
        "standings_position": feats["standings_position"].max() + 1 if feats["standings_position"].notna().any() else 20,
    }
    feats = feats.fillna(fill_defaults)

    return feats


QUALI_FEATURE_COLS = [
    "driver_avg_quali_pos", "driver_avg_quali_time", "track_avg_quali_pos",
    "team_avg_quali_pos", "standings_points", "standings_position",
]


# Stage 2: Race features

def build_race_features(year, round_num, grid_positions: dict, driver_list=None):
    from src import weather as weather_

    recent_r = df_.get_recent_results(year, round_num, "R", N_RECENT_RACES)
    standings = df_.get_current_standings(year, round_num)
    track_r = df_.get_track_history(HISTORY_YEARS, "R")

    driver_race_form = _form_table(recent_r, "Position").rename(
        columns={"avg_Position": "driver_avg_race_pos"})
    track_race_pos = _track_history_table(track_r, "Position").rename(
        columns={"track_Position": "track_avg_race_pos"})
    track_delta = _grid_to_finish_delta_table(track_r)

    if driver_list is None:
        driver_list = df_.get_driver_team_map(year, round_num)
    drivers = pd.DataFrame({"Driver": list(driver_list.keys())})
    drivers["Team"] = drivers["Driver"].map(driver_list)
    drivers["grid_position"] = drivers["Driver"].map(grid_positions)

    team_race_form = _form_table(recent_r, "Position", group_col="Team").rename(
        columns={"avg_Position": "team_avg_race_pos"})

    feats = drivers.merge(driver_race_form, on="Driver", how="left")
    feats = feats.merge(track_race_pos, on="Driver", how="left")
    feats = feats.merge(track_delta, on="Driver", how="left")
    feats = feats.merge(team_race_form, on="Team", how="left")
    feats = feats.merge(standings[["Driver", "Points", "StandingPosition"]], on="Driver", how="left")
    feats = feats.rename(columns={"Points": "standings_points", "StandingPosition": "standings_position"})

    fill_defaults = {
        "driver_avg_race_pos": feats["driver_avg_race_pos"].median() if feats["driver_avg_race_pos"].notna().any() else 10,
        "track_avg_race_pos": feats["track_avg_race_pos"].median() if feats["track_avg_race_pos"].notna().any() else 10,
        "track_grid_to_finish_delta": 0.0,
        "team_avg_race_pos": feats["team_avg_race_pos"].median() if feats["team_avg_race_pos"].notna().any() else 10,
        "standings_points": 0,
        "standings_position": feats["standings_position"].max() + 1 if feats["standings_position"].notna().any() else 20,
        "grid_position": feats["grid_position"].median() if feats["grid_position"].notna().any() else 10,
    }
    feats = feats.fillna(fill_defaults)

    
    w = weather_.get_race_weather()
    feats["rain_probability"] = w["rain_probability"]
    feats["air_temp"] = w["air_temp"]
    feats["track_temp"] = w["track_temp"]
    feats["wind_speed"] = w["wind_speed"]

    return feats


RACE_FEATURE_COLS = [
    "grid_position", "driver_avg_race_pos", "track_avg_race_pos",
    "track_grid_to_finish_delta", "team_avg_race_pos",
    "standings_points", "standings_position",
    "rain_probability", "air_temp", "track_temp", "wind_speed",
]
