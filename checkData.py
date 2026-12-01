import os
import pandas as pd
import hopsworks
from dotenv import load_dotenv

load_dotenv()
project = hopsworks.login(api_key_value=os.getenv("API_KEY_HOPSWORKS"))
feature_Store = project.get_feature_store()
df = feature_Store.get_feature_group("weather_features", version=1).read()
df= df.sort_values("timestamp")

print("rows:", len(df), "|", df.timestamp.min(), "->",df.timestamp.max())
gaps = df.timestamp.diff().dt.total_seconds().div(3600)
print("missing hours = ", int((gaps[gaps>1]-1).sum()))
print("imputed rows =", int(df.is_missing.sum()))
print(df.isna().sum()[lambda s:s>0])
print(df[["weather","humidity","uv_index","fused_aqi"]].describe().loc[["min","max"]])
print("duplicate timestamps:", int(df.timestamp.duplicated().sum()))