import hopsworks
import pandas as pd
import os
from dotenv import load_dotenv
import numpy as np

load_dotenv()
target_Features = ["weather","humidity","wind_speed","wind_degree","precipitation","rain_probability","uv_index","fused_aqi"]
cache_file = "cache_weather_featires.pkl"

def load_Data() -> pd.DataFrame:
    use_cache = os.getenv("USE_CACHE") == "1"
    if use_cache and os.path.exists(cache_file):
        return pd.read_pickle(cache_file)
    
    project = hopsworks.login(api_key_value=os.getenv("API_KEY_HOPSWORKS"))
    fs = project.get_feature_store()
    fg = fs.get_feature_group(name="weather_features",version=2)
    df = fg.read()

    if pd.api.types.is_numeric_dtype(df["timestamp"]):
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    else:
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values("timestamp").reset_index(drop=True)
    if use_cache:
        df.to_pickle(cache_file)
    return df
    
def add_targets(df: pd.DataFrame) -> pd.DataFrame:
    for f in target_Features:
        future = df[["timestamp", f]].copy()
        future["timestamp"] = future["timestamp"] - pd.Timedelta(hours=24)
        future = future.rename(columns={f: f"target_{f}"})
        df = df.merge(future, on="timestamp", how="left")
    return df

def split_data(df: pd.DataFrame):
    required = [f"target_{f}" for f in target_Features]
    required += [c for c in df.columns if c.endswith("_diff3")]

    cutoff = df["timestamp"].max() - pd.Timedelta(hours=24)
    df_forecast = df[df["timestamp"] > cutoff].copy().reset_index(drop=True)
    df_training = (df[df["timestamp"] <= cutoff].dropna(subset=required).reset_index(drop=True))

    # 80/20 split by time, with a 24h gap so train targets never reach validation
    split_index = int(len(df_training) * 0.8)
    train_end = df_training.iloc[split_index]["timestamp"]
    validation_start = train_end + pd.Timedelta(hours=24)

    train_split = df_training[df_training["timestamp"] <= train_end].copy().reset_index(drop=True)
    validation_split = df_training[df_training["timestamp"] >= validation_start].copy().reset_index(drop=True)
    return train_split, validation_split, df_forecast

def get_feature_columns(df: pd.DataFrame) -> list:
    skip = {"timestamp", "aqicn_aqi", "openweather_aqi"}
    return [c for c in df.columns if c not in skip and not c.startswith("target_")]
        
def data_preparation():
    df = add_targets(load_Data())
    return split_data(df)

def prepare_All():
    df = add_targets(load_Data())
    train_split,validation_split,df_forecast = split_data(df)
    return train_split, validation_split,df_forecast,df


def to_Navie_utc(ts):
    if isinstance(ts, pd.DataFrame):
        ts = ts.iloc[:, 0]
    return pd.DatetimeIndex(pd.to_datetime(ts, utc=True)).tz_localize(None)


def hourly_frame(df_all: pd.DataFrame) -> pd.DataFrame:
    d = df_all.drop_duplicates("timestamp").sort_values("timestamp")
    d= d.set_index(to_Navie_utc(d["timestamp"]))[target_Features].copy()
    d["wind_sin"] = np.sin(np.radians(d["wind_degree"]))
    d["wind_cos"] = np.cos(np.radians(d["wind_degree"]))
    d = d.reindex(pd.date_range(d.index.min(),d.index.max(),freq="h"))
    return d.interpolate(limit_direction="both")
if __name__ == "__main__":
    train_split, validation_split, df_forecast = data_preparation()
    print("Train size:", len(train_split))
    print("Train date range:", train_split["timestamp"].min(), "->", train_split["timestamp"].max())
    print("Validation size:", len(validation_split))
    print("Validation date range:", validation_split["timestamp"].min(), "->", validation_split["timestamp"].max())
    print("Gap between train and validation:", validation_split["timestamp"].min() - train_split["timestamp"].max())
    print("Forecast rows (no targets yet):", len(df_forecast))