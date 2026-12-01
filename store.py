import pandas as pd
import hopsworks
from dotenv import load_dotenv
from fetchapi import get_openweather_weather, get_openweather_airquality, get_aqicn_airquality, get_openmeteo
from feature import add_data_to_row, cleaning_data,adding_features
import os
import time
from fetchapi import fetch_recent_hours
load_dotenv()

Cols = ["hour","day","month","weekday"]

def get_featurestore():
    project = hopsworks.login(api_key_value=os.getenv("API_KEY_HOPSWORKS"))
    return project.get_feature_store()


#raw:Fused row observation,one hour per row , features="Cleaned row with timestamp and derived features"
def get_featureGroup(feature_store):
    raw_features = feature_store.get_or_create_feature_group(name="raw_observations",version=1,primary_key=["timestamp"],event_time="timestamp",time_travel_format="HUDI")
    features = feature_store.get_or_create_feature_group(name="weather_features",version=1,primary_key=["timestamp"],event_time="timestamp",time_travel_format="HUDI")
    return raw_features,features

def type_fix(data):
    data = data.copy()
    for c in data.columns:
        if c == "timestamp":
            data[c] = pd.to_datetime(data[c], utc=True).dt.tz_localize(None)
        elif c in Cols:
            data[c] = pd.to_numeric(data[c], errors="coerce").fillna(0).astype("int64")
        elif pd.api.types.is_bool_dtype(data[c]):
            data[c] = data[c].fillna(False).astype("bool")
        elif pd.api.types.is_datetime64_any_dtype(data[c]):
            continue
        else:
            data[c] = pd.to_numeric(data[c], errors="coerce").astype("float64")
    return data

def match_database_schema(feature_group, data):
    data = type_fix(data)
    for f in feature_group.features:
        if f.name in data.columns:
            if f.type == "timestamp":
                data[f.name] = pd.to_datetime(data[f.name], utc=True).dt.tz_localize(None)
            elif f.type == "double":
                data[f.name] = pd.to_numeric(data[f.name], errors="coerce").astype("float64")
            elif f.type == "float":
                data[f.name] = pd.to_numeric(data[f.name], errors="coerce").astype("float32")
            elif f.type == "bigint":
                if f.name == "timestamp":
                    ts = pd.to_datetime(data[f.name], utc=True)
                    data[f.name] = (ts.astype("int64") // 10**6).astype("int64")
                else:
                    data[f.name] = pd.to_numeric(data[f.name], errors="coerce").astype("Int64")
            elif f.type == "int":
                data[f.name] = pd.to_numeric(data[f.name], errors="coerce").astype("Int32")
    return data

#A failed source returns None; the fusion and imputation steps handle the gap.
def safe(fn, name):
    try:
        return fn()
    except Exception as e:
        print(f"{name} failed: {e}")
        return None

#Retry on Hopsworks connection or job errors (Kafka timeouts, failed materialization).
def insert_with_retry(feature_group, df, tries=4, chunk_size=300):
    if df is None or df.empty:
        return

    prepared = match_database_schema(feature_group, df)

    try:
        existing = feature_group.select(["timestamp"]).read()
        if not existing.empty:
            if pd.api.types.is_integer_dtype(prepared["timestamp"]):
                existing_ts = set(pd.to_numeric(existing["timestamp"], errors="coerce").dropna().astype("int64"))
            else:
                existing_ts = set(pd.to_datetime(existing["timestamp"], utc=True).dt.tz_localize(None))
            prepared = prepared[~prepared["timestamp"].isin(existing_ts)].copy()
    except Exception as e:
        print(f"Skipping existing timestamp check for {feature_group.name}: {e}")

    if prepared.empty:
        print(f"No new timestamps to insert into {feature_group.name}.")
        return

    total_rows = len(prepared)
    for start in range(0, total_rows, chunk_size):
        chunk = prepared.iloc[start : start + chunk_size].copy()
        for attempt in range(tries):
            try:
                print(f"Inserting rows {start}..{start + len(chunk)} into {feature_group.name} (attempt {attempt + 1}/{tries})")
                feature_group.insert(chunk, wait=True)
                break
            except Exception as e:
                print(f"Insert into {feature_group.name} failed (attempt {attempt + 1}/{tries}): {e}")
                if attempt == tries - 1:
                    raise
                time.sleep(20 * (attempt + 1))
                
def run():
    feature_Store = get_featurestore()

    raw_Features, features = get_featureGroup(feature_Store)
    weather = safe(get_openweather_weather, "OpenWeather tempersture")
    openweather_aq = safe(get_openweather_airquality, "OpenWeather air quality")
    aqicn_data = safe(get_aqicn_airquality, "AQICN")
    openmeteo_data = safe(get_openmeteo, "Open-Meteo")

    if all(src is None for src in (weather, openweather_aq, aqicn_data, openmeteo_data)):
        raise RuntimeError("All data sources failed, nothing to store this hour")


    current_data = pd.DataFrame([add_data_to_row(weather,openweather_aq,aqicn_data,openmeteo_data)])
    insert_with_retry(raw_Features, current_data)

    try:
        history = raw_Features.read()
        history["timestamp"] = pd.to_datetime(history["timestamp"], utc=True)
    except Exception as e:
        print(f"Could not read existing history ({e}), starting fresh window.")
        history = pd.DataFrame(columns=current_data.columns)

    recent_fill = safe(lambda: fetch_recent_hours(hours=24), "Recent 24h self-heal")
    if recent_fill is not None and not recent_fill.empty:
        existing_ts = set(history["timestamp"].dt.floor("h")) if not history.empty else set()
        missing_rows = recent_fill[~recent_fill["timestamp"].isin(existing_ts)].copy()
        if not missing_rows.empty:
            print(f"Backfilling {len(missing_rows)} missed hour(s) into raw_observations...")
            raw_to_insert = pd.concat([missing_rows, current_data], ignore_index=True).drop_duplicates("timestamp", keep="last")
        else:
            raw_to_insert = current_data
    else:
        raw_to_insert = current_data

    insert_with_retry(raw_Features, raw_to_insert)

    # 3. Build features over the last 72 hours and insert newly generated rows
    combined = pd.concat([history, raw_to_insert], ignore_index=True)
    combined["timestamp"] = pd.to_datetime(combined["timestamp"], utc=True)
    cutoff = current_data["timestamp"].iloc[0] - pd.Timedelta(hours=72)
    combined = combined[combined["timestamp"] >= cutoff].sort_values("timestamp")

    df_feat = adding_features(cleaning_data(combined))
    # Backfill initial NaNs in diff3 so Hudi doesn't choke on leading nulls
    df_feat = df_feat.bfill().ffill()

    # Insert all rows from this run (current hour + any healed hours)
    healed_ts = set(raw_to_insert["timestamp"].dt.floor("h"))
    feat_to_insert = df_feat[df_feat["timestamp"].dt.floor("h").isin(healed_ts)].copy()
    insert_with_retry(features, feat_to_insert)
    print(f"Successfully stored {len(feat_to_insert)} row(s) up to {current_data['timestamp'].iloc[0]}.")


if __name__ == "__main__":
    run()


