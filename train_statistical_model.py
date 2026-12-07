import os
import time
import numpy as np
import joblib
import pandas as pd
from data_preparation import prepare_All,hourly_frame,to_Navie_utc
from train_model import score, RANGES
import warnings

target_Features = ["weather","humidity","wind_speed","wind_degree","precipitation","rain_probability","uv_index","fused_aqi"]
order = (1,0,1)
seasonal_order = (1,0,0,24)
warnings.filterwarnings("ignore")

def sarimax_predicition(series: pd.Series,train_end: pd.Timestamp,origins)->dict:
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    train = series[:train_end]
    results = SARIMAX(train,order=order,seasonal_order=seasonal_order,trend="c",enforce_stationarity=False,enforce_invertibility=False).fit(disp=False,maxiter = 60)
    firstNew=train_end+pd.Timedelta(hours=1)
    out = {}
    for t in origins:
        extended = results.extend(series[firstNew:t])
        out[t]=float(extended.forecast(24).iloc[-1])
    return out,np.asarray(results.params,dtype=float)

def predict_target(target,frame,train_end,origins):
    if target == "wind_degree":
        sin_p,sin_params=sarimax_predicition(frame["wind_sin"],train_end,origins)
        cos_p,cos_params=sarimax_predicition(frame["wind_cos"],train_end,origins)
        predict = np.array([np.degrees(np.arctan2(sin_p[t],cos_p[t]))%360 for t in origins])
        return predict, {"sin":sin_params, "cos":cos_params}
    predicts , params = sarimax_predicition(frame[target],train_end,origins)
    predict = np.array([predicts[t] for t in origins])
    lo , hi = RANGES.get(target,(None,None))
    predict = np.clip(predict,lo,hi) if (lo is not None or hi is not None) else predict
    return predict, {"value":params}

def run(train_split, validation_split, df_all, save_models=True):
    frame = hourly_frame(df_all)
    train_end = to_Navie_utc(train_split["timestamp"]).max()
    origins = list(to_Navie_utc(validation_split["timestamp"]))

    if save_models:
        os.makedirs("models", exist_ok=True)
    rows = []
    for target in target_Features:
        start = time.time()
        y_true = validation_split[f"target_{target}"]
        try:
            pred, params = predict_target(target, frame, train_end, origins)
            if not np.isfinite(pred).all():
                raise ValueError("non-finite forecast")
            if save_models: 
                joblib.dump({"kind": "sarimax", "target": target, "order": order, "seasonal_order": seasonal_order, "trend": "c","params": params, "horizon": 24},f"models/{target}_sarimax.joblib")
            rows.append({"feature": target, "model": "sarimax", "n_samples": len(y_true),**score(target, y_true, pred), "note": ""})
        except Exception as e: 
            print(f" {target}: SARIMAX failed ({e})")
            rows.append({"feature": target, "model": "sarimax", "n_samples": len(y_true),"mae": np.nan, "rmse": np.nan, "r2": np.nan, "note": f"failed: {e}"[:80]})
        print(f" {target}: done in {time.time() - start:.0f}s")
    return pd.DataFrame(rows)


if __name__ == "__main__":
    train_split, validation_split, _, df_all = prepare_All()
    results = run(train_split, validation_split, df_all)
    print(results.round(3).to_string(index=False))
    results.to_csv("data/results/results_statistical.csv", index=False)