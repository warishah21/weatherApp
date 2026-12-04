import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score,f1_score,mean_absolute_error,root_mean_squared_error,mean_squared_error
from data_preparation import data_preparation


target_features =["weather","humidity","wind_speed","wind_degree","precipitation","rain_probability","uv_index","fused_aqi"]

def analysisNaiveBaseline(validation_split: pd.DataFrame) -> pd.DataFrame:
    results=[]
    for c in target_features:
        targetColumn = f"target_{c}"
        df_evaluate = validation_split[[c,targetColumn]].dropna().copy()
        y_actual=df_evaluate[targetColumn].astype(float)
        y_predict = df_evaluate[c].astype(float)
        results.append({"feature":c,"n_samples":len(df_evaluate),"mae":mean_absolute_error(y_actual,y_predict),"rmse":root_mean_squared_error(y_actual,y_predict),"mse":mean_squared_error(y_actual,y_predict)})

    return pd.DataFrame(results)

if __name__ == "__main__":
    _, validation_split, _ = data_preparation()
    df_metrics = analysisNaiveBaseline(validation_split)
    print(df_metrics.to_string(index=False))
