"""
Race-day weather forecast via OpenWeatherMap
If the key is missing/invalid or the
race date is too far out for the free forecast endpoint (>5 days), falls
back to climatological defaults for Barcelona in mid-June.
"""

import requests
import datetime as dt

from config import WEATHER_API_KEY, WEATHER_LAT, WEATHER_LON, RACE_DATE, RACE_LOCAL_HOUR

# Mid-June Barcelona climatology fallback (approx historical averages)
FALLBACK_WEATHER = {
    "air_temp": 24.0,
    "track_temp": 38.0,
    "humidity": 55.0,
    "wind_speed": 3.0,
    "rain_probability": 0.15,
    "source": "climatology_fallback",
}


def get_race_weather():
    if not WEATHER_API_KEY or WEATHER_API_KEY == "YOUR_OPENWEATHERMAP_API_KEY":
        return FALLBACK_WEATHER

    try:
        url = "https://api.openweathermap.org/data/2.5/forecast"
        params = {
            "lat": WEATHER_LAT,
            "lon": WEATHER_LON,
            "appid": WEATHER_API_KEY,
            "units": "metric",
        }
        resp = requests.get(url, params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()

        target_date = dt.datetime.strptime(RACE_DATE, "%Y-%m-%d").date()
        best_slot = None
        best_diff = None
        for slot in data.get("list", []):
            slot_dt = dt.datetime.strptime(slot["dt_txt"], "%Y-%m-%d %H:%M:%S")
            if slot_dt.date() != target_date:
                continue
            diff = abs(slot_dt.hour - RACE_LOCAL_HOUR)
            if best_diff is None or diff < best_diff:
                best_diff = diff
                best_slot = slot

        if best_slot is None:
            return FALLBACK_WEATHER

        air_temp = best_slot["main"]["temp"]
        humidity = best_slot["main"]["humidity"]
        wind_speed = best_slot["wind"]["speed"]
        # rough rain probability from "pop" field (probability of precipitation)
        rain_probability = best_slot.get("pop", FALLBACK_WEATHER["rain_probability"])
        # crude track temp estimate: ambient + sun-loading offset, reduced if rain likely
        offset = 14.0 * (1 - rain_probability)
        track_temp = air_temp + offset

        return {
            "air_temp": air_temp,
            "track_temp": track_temp,
            "humidity": humidity,
            "wind_speed": wind_speed,
            "rain_probability": rain_probability,
            "source": "openweathermap_forecast",
        }
    except Exception:
        return FALLBACK_WEATHER
