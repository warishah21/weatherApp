import time
import pandas as pd
import hopsworks
from dotenv import load_dotenv
from fetchapi import get_openweather_weather, get_openweather_airquality, get_aqicn_airquality, get_openmeteo
from feature import add_data_to_row, cleaning_data,adding_features
import os
load_dotenv()

Cols = ["hour","day","month","weekday"]

def get_featurestore():
    project = hopsworks.login(api_key_value=os.getenv("API_KEY_HOPSWORKS"))
    return project.get_feature_store()


#raw:Fused row observation,one hour per row , features="Cleaned row with timestamp and derived features"
def get_featureGroup(feature_store):
    raw_features = feature_store.get_or_create_feature_group(name="raw_observations",version=2,primary_key=["timestamp"],event_time="timestamp",time_travel_format="HUDI")
    features = feature_store.get_or_create_feature_group(name="weather_features",version=2,primary_key=["timestamp"],event_time="timestamp",time_travel_format="HUDI")
    return raw_features,features

def to_epoch_ms(series):
    # If already numeric (e.g., read back from v2 feature store), keep as int64
    if pd.api.types.is_integer_dtype(series):
        return series.astype("int64")
    return (pd.to_datetime(series, utc=True).astype("int64") // 10**6).astype("int64")

def type_fix(data):
    data = data.copy()
    for c in data.columns:
        if c == "timestamp":
            data[c] = to_epoch_ms(data[c])
        elif c in Cols: 
            data[c] = pd.to_numeric(data[c], errors="coerce").astype("Int64")
        elif pd.api.types.is_bool_dtype(data[c]) or pd.api.types.is_datetime64_any_dtype(data[c]):
            continue
        else:
            try:
                data[c] = pd.to_numeric(data[c]).astype("float64")
            except (ValueError, TypeError):
                pass
    return data    

def match_database_schema(feature_group, data):
    data = type_fix(data)
    for f in feature_group.columns:
        if f.name in data.columns:
            if f.type == "timestamp":
                data[f.name] = pd.to_datetime(data[f.name], utc=True)
            elif f.type == "double":
                data[f.name] = pd.to_numeric(data[f.name], errors="coerce").astype("float64")
            elif f.type == "float":
                data[f.name] = pd.to_numeric(data[f.name], errors="coerce").astype("float32")
            elif f.type == "bigint":
                data[f.name] = pd.to_numeric(data[f.name], errors="coerce").astype("int64" if f.name == "timestamp" else "Int64")
            elif f.type == "int":
                data[f.name] = pd.to_numeric(data[f.name], errors="coerce").astype("Int32")
    return data

def safe(fn, name):
    """A failed source returns None; the fusion and imputation steps handle the gap."""
    try:
        return fn()
    except Exception as e:
        print(f"{name} failed: {e}")
        return None


def insert_with_retry(feature_group, df, tries=3):
    """Retry on Hopsworks connection or job errors (Kafka timeouts, failed materialization)."""
    for attempt in range(tries):
        try:
            return feature_group.insert(match_database_schema(feature_group, df), wait=True)
        except Exception as e:
            print(f"Insert into {feature_group.name} failed (attempt {attempt + 1}/{tries}): {e}")
            if attempt == tries - 1:
                raise
            time.sleep(30 * (attempt + 1))


def run():
    feature_Store = get_featurestore()
    raw_Features, features = get_featureGroup(feature_Store)

    weather = safe(get_openweather_weather, "OpenWeather weather")
    openweather_aq = safe(get_openweather_airquality, "OpenWeather air quality")
    aqicn_data = safe(get_aqicn_airquality, "AQICN")
    openmeteo_data = safe(get_openmeteo, "Open-Meteo")

    if all(src is None for src in (weather, openweather_aq, aqicn_data, openmeteo_data)):
        raise RuntimeError("All data sources failed, nothing to store this hour")

    data = pd.DataFrame([add_data_to_row(weather, openweather_aq, aqicn_data, openmeteo_data)])
    insert_with_retry(raw_Features, data)

    try:
        history = raw_Features.read()
        history["timestamp"] = pd.to_datetime(history["timestamp"], unit="ms", utc=True)
        cutoff = pd.to_datetime(data["timestamp"].iloc[0], utc=True) - pd.Timedelta(hours=48)
        history = history[history["timestamp"] >= cutoff]
    except Exception as e:
        print(f"Could not read history, using the new row only: {e}")
        history = data
    df = adding_features(cleaning_data(history))
    insert_with_retry(features, df.tail(1).copy())


if __name__ == "__main__":
    run()


