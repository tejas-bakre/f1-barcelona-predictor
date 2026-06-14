# Season / event
CURRENT_YEAR = 2026
# NOTE: In 2026 the calendar has TWO Spanish events:
#   Round 7  "Barcelona Grand Prix" (Circuit de Barcelona-Catalunya) - June 14
#   Round 14 "Spanish Grand Prix"   (Madrid)                          - Sept 13
# This project targets round 7 (Barcelona).
EVENT_NAME_KEYWORD = "Barcelona"   # used to find THIS race in the 2026 schedule
TARGET_ROUND = 7                    # Barcelona Grand Prix, 2026-06-14

# Circuit history 
# Pre-2026 seasons called the Barcelona-Catalunya race the "Spanish Grand Prix",
# so the historical lookup keyword is different from the 2026 event keyword.
CIRCUIT_NAME_KEYWORD = "Spain"          # matches "Spanish Grand Prix" in 2021-2025
HISTORY_YEARS = [2021, 2022, 2023, 2024, 2025]

# Form window
N_RECENT_RACES = 5   # number of most recent current-season races used for "form"

# DNF handling
DNF_POSITION = 21    # treat DNF/DNS/DSQ as finishing position 21 (grid is max 20)

# Weather (OpenWeatherMap)
WEATHER_API_KEY = "9ac334c6e6b491dc130517dad525de04"
WEATHER_LAT = 41.57   # Circuit de Barcelona-Catalunya
WEATHER_LON = 2.26
RACE_DATE = "2026-06-14"
RACE_LOCAL_HOUR = 13  # approx local race start hour (24h), for forecast slot pick

# Paths
CACHE_DIR = "cache"
RAW_DIR = "data/raw"
PROCESSED_DIR = "data/processed"
MODELS_DIR = "models"

QUALI_MODEL_PATH = f"{MODELS_DIR}/qualifying_model.pkl"
RACE_MODEL_PATH = f"{MODELS_DIR}/race_model.pkl"
