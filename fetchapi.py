import os , requests
from datetime import datetime, timezone
import pandas as pd
from dotenv import load_dotenv
import time
from feature import convertingPM25

load_dotenv()

AQICN_KEY = os.getenv("AQICN_KEY")
OPENWEATHER_KEY = os.getenv("OPEN_WEATHER_API")
latitude = 24.8608
longitude = 67.0104
city_name = "karachi"

def get_data(url, params, retries=3):
    for attempt in range(retries):
        response = requests.get(url, params=params, timeout=30)
        if response.status_code==429 and attempt < retries-1:
            time.sleep(10*(attempt+1))
            continue
        response.raise_for_status()
        return response.json()
    raise RuntimeError(f"Request to {url} failed after {retries} attempts")

def get_openweather_weather():
    api_link = "https://api.openweathermap.org/data/2.5/weather"
    parameter = {"lat": latitude, "lon": longitude, "appid": OPENWEATHER_KEY, "units" : "metric"}
    return get_data(api_link, parameter)
def get_openweather_airquality():
    api_link = "https://api.openweathermap.org/data/2.5/air_pollution"
    parameter = {"lat": latitude,"lon":longitude,"appid":OPENWEATHER_KEY}
    return get_data(api_link,parameter)

def get_aqicn_airquality():
    api_link = f"https://api.waqi.info/feed/geo:{latitude};{longitude}/"
    result = get_data(api_link, {"token":AQICN_KEY})
    if result.get("status") != "ok":
        raise ValueError("AQICN data not reachable")
    return result

def get_openmeteo():
    """Third source: UV index and rain Probabliilty for current time."""
    api_link = "https://api.open-meteo.com/v1/forecast"
    parameter = {"latitude": latitude, "longitude":longitude, "hourly": "uv_index,precipitation_probability", "forecast_days": 1,"timezone":"UTC"}
    data = get_data(api_link,parameter)
    hourly = data["hourly"]
    now = pd.Timestamp.now(tz="UTC").floor("h").strftime("%Y-%m-%dT%H:00")
    index = hourly["time"].index(now)
    return {"uv_index": hourly["uv_index"][index], "rain_probab": hourly["precipitation_probability"][index]}


def fetch_recent_hours(hours=24):
    end = pd.Timestamp.now(tz="UTC").floor("h")
    start = end - pd.Timedelta(hours=hours)

    # 1. Weather from Open-Meteo (past 2 days covers up to 48h cleanly)
    om_params = {
        "latitude": latitude,
        "longitude": longitude,
        "past_days": 2,
        "forecast_days": 1,
        "timezone": "UTC",
        "wind_speed_unit": "ms",
        "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m,precipitation,uv_index,precipitation_probability",
    }
    om_json = get_data("https://api.open-meteo.com/v1/forecast", om_params).get("hourly", {})
    df_w = pd.DataFrame({
        "timestamp": pd.to_datetime(om_json["time"], utc=True),
        "weather": om_json["temperature_2m"],
        "humidity": om_json["relative_humidity_2m"],
        "wind_speed": om_json["wind_speed_10m"],
        "wind_degree": om_json["wind_direction_10m"],
        "precipitation": om_json["precipitation"],
        "rain_probability": om_json["precipitation_probability"],
        "uv_index": om_json["uv_index"],
    })
    df_w = df_w[(df_w["timestamp"] >= start) & (df_w["timestamp"] < end)].copy()

    # 2. Historical AQI from OpenWeather
    aq_params = {
        "lat": latitude,
        "lon": longitude,
        "appid": OPENWEATHER_KEY,
        "start": int(start.timestamp()),
        "end": int(end.timestamp()),
    }
    aq_records = get_data("https://api.openweathermap.org/data/2.5/air_pollution/history", aq_params).get("list", [])
    aq_rows = [
        {
            "timestamp": pd.to_datetime(r["dt"], unit="s", utc=True).floor("h"),
            "openweather_aqi": convertingPM25(r["components"]["pm2_5"]),
        }
        for r in aq_records
    ]
    df_aq = pd.DataFrame(aq_rows).drop_duplicates(subset="timestamp") if aq_rows else pd.DataFrame(columns=["timestamp", "openweather_aqi"])

    merged = pd.merge(df_w, df_aq, on="timestamp", how="left")
    merged["aqicn_aqi"] = float("nan")
    merged["fused_aqi"] = merged["openweather_aqi"]
    return merged