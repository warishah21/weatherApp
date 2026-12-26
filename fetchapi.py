import os , requests
from datetime import datetime, timezone
import pandas as pd
from dotenv import load_dotenv
import time

load_dotenv()
AQICN_KEY = os.getenv("AQICN_KEY")
OPENWEATHER_KEY = os.getenv("OPEN_WEATHER_API")
latitude = 24.8608
longitude = 67.0104
city_name = "karachi"

def get_data(url, params, retries=3):
    for attempt in range(retries):
        response = requests.get(url, params, timeout=15)
        if response.status_code==429 and attempt < retries-1:
            time.sleep(10*(attempt+1))
            continue
        response.raise_for_status()
        return response.json()
def get_openweather_weather():
    api_link = "https://api.openweathermap.org/data/2.5/weather"
    parameter = {"lat": latitude, "lon": longitude, "appid": OPENWEATHER_KEY, "units" : "metric"}
    return get_data(api_link, parameter)
# def get_openweather_airquality():
#     api_link = "https://api.openweathermap.org/data/2.5/air_pollution"
#     parameter = {"lat": latitude,"lon":longitude,"appid":OPENWEATHER_KEY}
#     return get_data(api_link,parameter)
def get_openmeteo_airquality():
    api_link = "https://air-quality-api.open-meteo.com/v1/air-quality"
    parameter = {"latitude": latitude, "longitude": longitude, "hourly": "pm2_5",
                 "forecast_days": 1, "timezone": "UTC"}
    hourly = get_data(api_link, parameter)["hourly"]
    now = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:00")
    pm25 = hourly["pm2_5"][hourly["time"].index(now)]
    return {"list": [{"components": {"pm2_5": pm25}}]}

def get_aqicn_airquality():
    api_link = f"https://api.waqi.info/feed/{city_name}/"
    result = get_data(api_link, {"token":AQICN_KEY})
    if result.get("status") != "ok":
        raise ValueError("AQICN data not reachable")
    return result

def get_openmeteo():
    api_link = "https://api.open-meteo.com/v1/forecast"
    parameter = {"latitude": latitude, "longitude": longitude, "forecast_days": 1, "timezone": "UTC","wind_speed_unit": "ms","hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m,precipitation,""uv_index,precipitation_probability"}
    data = get_data(api_link, parameter)
    hourly = data["hourly"]
    now = pd.Timestamp.now(tz="UTC").floor("h").strftime("%Y-%m-%dT%H:00")
    index = hourly["time"].index(now)
    return {"temp": hourly["temperature_2m"][index], "humidity": hourly["relative_humidity_2m"][index],
            "wind_speed": hourly["wind_speed_10m"][index], "wind_degree": hourly["wind_direction_10m"][index],
            "precipitation": hourly["precipitation"][index], "uv_index": hourly["uv_index"][index],
            "rain_probab": hourly["precipitation_probability"][index]}