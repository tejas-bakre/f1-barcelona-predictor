"""
All raw data access goes through this module via the FastF1 library.
FastF1 pulls real session/timing data and caches it
locally so repeated runs are fast.
"""

import os
import pandas as pd
import fastf1

from config import CACHE_DIR, CURRENT_YEAR, EVENT_NAME_KEYWORD, \
    CIRCUIT_NAME_KEYWORD, DNF_POSITION

os.makedirs(CACHE_DIR, exist_ok=True)
fastf1.Cache.enable_cache(CACHE_DIR)


def get_event_schedule(year):
    return fastf1.get_event_schedule(year)


def get_target_round(year=CURRENT_YEAR, keyword=EVENT_NAME_KEYWORD):
    schedule = get_event_schedule(year)
    match = schedule[schedule["EventName"].str.contains(keyword, case=False, na=False)]
    if match.empty:
        raise ValueError(f"No event matching '{keyword}' found in {year} schedule")
    return int(match.iloc[0]["RoundNumber"])


def get_completed_rounds(year, before_round):
    schedule = get_event_schedule(year)
    rounds = schedule[(schedule["RoundNumber"] > 0) &
                       (schedule["RoundNumber"] < before_round)]["RoundNumber"].tolist()
    return rounds


def load_session(year, round_num, session_code):
    """session_code: 'Q' (qualifying), 'R' (race), 'FP1'/'FP2'/'FP3'."""
    session = fastf1.get_session(year, round_num, session_code)
    session.load(laps=False, telemetry=False, weather=True, messages=False)
    return session


def get_session_results(year, round_num, session_code):
    session = load_session(year, round_num, session_code)
    results = session.results.copy()

    df = pd.DataFrame()
    df["Driver"] = results["Abbreviation"]
    df["Team"] = results["TeamName"]
    df["Position"] = pd.to_numeric(results["Position"], errors="coerce")

    if session_code == "R":
        df["GridPosition"] = pd.to_numeric(results["GridPosition"], errors="coerce")
        df["Points"] = pd.to_numeric(results["Points"], errors="coerce").fillna(0)
        df["Status"] = results["Status"]
        # DNF / DNS / DSQ : fill position with DNF_POSITION
        finished_mask = df["Status"].str.contains("Finished|\\+", case=False, na=False)
        df.loc[~finished_mask & df["Position"].isna(), "Position"] = DNF_POSITION
        df["Position"] = df["Position"].fillna(DNF_POSITION)

    if session_code == "Q":
        # Best of Q1/Q2/Q3 as seconds
        for col in ["Q1", "Q2", "Q3"]:
            if col in results.columns:
                df[col] = results[col].dt.total_seconds()
        time_cols = [c for c in ["Q1", "Q2", "Q3"] if c in df.columns]
        df["BestQualiTime"] = df[time_cols].min(axis=1)
        # Drivers who didn't set a time (e.g. crashed in Q1): fill with
        # session max + penalty so they're treated as "slow", not missing
        if df["BestQualiTime"].notna().any():
            fill_val = df["BestQualiTime"].max() + 1.0
            df["BestQualiTime"] = df["BestQualiTime"].fillna(fill_val)
        df["Position"] = df["Position"].fillna(df["Position"].max() + 1 if df["Position"].notna().any() else 20)

    df["Year"] = year
    df["Round"] = round_num
    return df.reset_index(drop=True)


def get_driver_team_map(year, round_num):
    rounds = get_completed_rounds(year, round_num)
    if not rounds:
        raise ValueError("No completed rounds available to determine the current driver lineup")
    last_round = max(rounds)
    df = get_session_results(year, last_round, "R")
    return dict(zip(df["Driver"], df["Team"]))


def get_current_standings(year, upto_round):
    rounds = get_completed_rounds(year, upto_round)
    if not rounds:
        return pd.DataFrame(columns=["Driver", "Team", "Points", "StandingPosition"])

    totals = {}
    teams = {}
    for r in rounds:
        try:
            res = get_session_results(year, r, "R")
        except Exception:
            continue
        for _, row in res.iterrows():
            totals[row["Driver"]] = totals.get(row["Driver"], 0) + row["Points"]
            teams[row["Driver"]] = row["Team"]

    standings = pd.DataFrame({
        "Driver": list(totals.keys()),
        "Team": [teams[d] for d in totals.keys()],
        "Points": list(totals.values()),
    })
    standings = standings.sort_values("Points", ascending=False).reset_index(drop=True)
    standings["StandingPosition"] = standings.index + 1
    return standings


def get_recent_results(year, upto_round, session_code, n_races):
    rounds = get_completed_rounds(year, upto_round)
    rounds = rounds[-n_races:]
    out = {}
    for r in rounds:
        try:
            out[r] = get_session_results(year, r, session_code)
        except Exception:
            continue
    return out


def get_track_history(years, session_code, circuit_keyword=CIRCUIT_NAME_KEYWORD):
    out = {}
    for y in years:
        try:
            schedule = get_event_schedule(y)
            match = schedule[schedule["EventName"].str.contains(circuit_keyword, case=False, na=False)]
            if match.empty:
                out[y] = None
                continue
            round_num = int(match.iloc[0]["RoundNumber"])
            out[y] = get_session_results(y, round_num, session_code)
        except Exception:
            out[y] = None
    return out
