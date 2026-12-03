import hopsworks
import pandas as pd

project = hopsworks.login()
fs = project.get_feature_store()

fg = fs.get_feature_group(name="weather_features",version=2)
df = fg.read()

df["timestamp"] = pd.to_datetime(df["timestamp"],unit="ms",utc=True)
df = df.sort_values("timestamp").reset_index(drop=True)

target_Features = ["weather","humidity","wind_speed","wind_degree","precipitation","rain_probability","uv_index","fused_aqi"]

for f in target_Features:
    df_future = df[["timestamp",f]].copy()
    df_future["timestamp"]= df_future["timestamp"]-pd.Timedelta(hours=24)
    df_future = df_future.rename(columns={f: f"target_{f}"})
    df = df.merge(df_future, on="timestamp",how="left")

required_features =[]
for f in target_Features:
    required_features.append(f"target_{f}")

for c in df.columns:
    if c.startswith("diff3_"):
        required_features.append(c)
#timeboundary that seperates training data wothj the forecast window
cutoff_time=df["timestamp"].max()-pd.Timedelta(hours=24)
df_forecast = df[df["timestamp"]>cutoff_time].copy().reset_index(drop=True)
df_training = (df[df["timestamp"]<=cutoff_time].dropna(subset=required_features).reset_index(drop=True))
#80 percent split
split_index=int(len(df_training)*0.8)
train_timeend = df_training.iloc[split_index]["timestamp"]
#leaving 24 hour gap
validation_start=train_timeend +pd.Timedelta(hours=24)
train_split = df_training[df_training["timestamp"] <= train_timeend].copy().reset_index(drop=True)
validation_split = df_training[df_training["timestamp"]>=validation_start].copy().reset_index(drop=True)
print("Train size",len(train_split))
print("Train date rane:",train_split["timestamp"].min(),"->",train_split["timestamp"].max())
print("gap rows",len(df_training)-len(train_split)-len(validation_split))
print("Validation Size:", len(validation_split))
print("Validation date range",validation_split["timestamp"].min(),"->",validation_split["timestamp"].max())