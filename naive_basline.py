import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from data_preparation import data_preparation


target_features =["weather","humidity","wind_speed","wind_degree","precipitation","rain_probability","uv_index","fused_aqi"]

def circular_metrics(actual: pd.Series, predicted: pd.Series) -> dict:
    err = (actual - predicted + 180) % 360 - 180
    rad = np.deg2rad(actual)
    mean_deg = np.rad2deg(np.arctan2(np.sin(rad).mean(), np.cos(rad).mean())) % 360
    dev = (actual - mean_deg + 180) % 360 - 180

    return {"mae": float(err.abs().mean()),"rmse": float(np.sqrt((err ** 2).mean())),"r2": float(1 - (err ** 2).sum() / (dev ** 2).sum()), }

def analysisNaiveBaseline(validation_split: pd.DataFrame) -> pd.DataFrame:
    results=[]
    for c in target_features:
        df_evaluate = validation_split[[c,f"target_{c}"]].dropna().copy()
        y_actual=df_evaluate[f"target_{c}"].astype(float)
        y_predict = df_evaluate[c].astype(float)
        if c == "wind_degree":
            metrics = circular_metrics(y_actual, y_predict)
        else:
            metrics = {"mae": mean_absolute_error(y_actual, y_predict),"rmse": float(np.sqrt(mean_squared_error(y_actual, y_predict))),"r2": r2_score(y_actual, y_predict)}
        results.append({"feature": c, "n_samples": len(df_evaluate), **metrics})
    return pd.DataFrame(results)

if __name__ == "__main__":
    _, validation_split, _ = data_preparation()
    df_metrics = analysisNaiveBaseline(validation_split)
    print(df_metrics.round(3).to_string(index=False))
    df_metrics.to_csv("data/results/baseline_results.csv", index=False)