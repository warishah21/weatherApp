
import os
import joblib
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data_preparation import data_preparation, get_feature_columns
from naive_basline import analysisNaiveBaseline, circular_metrics
from deltamodel import DeltaModel

DROP_FEATURES = {"day", "month"} 
TARGET_FEATURES = ["weather","humidity","wind_speed","wind_degree","precipitation","rain_probability","uv_index","fused_aqi"]
RANGES = {"humidity": (0, 100), "wind_speed": (0, None), "precipitation": (0, None),"rain_probability": (0, 100), "uv_index": (0, 16), "fused_aqi": (0, 500)}


def prepare_inputs(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    rad = np.radians(df["wind_degree"])
    df["wind_dir_sin"] = np.sin(rad)
    df["wind_dir_cos"] = np.cos(rad)
    if "is_missing" in df.columns:
        df["is_missing"] = df["is_missing"].astype(int)
    return df


def score(target: str, y_true: pd.Series, y_pred: np.ndarray) -> dict:
    if target == "wind_degree":
        return circular_metrics(y_true, pd.Series(np.asarray(y_pred) % 360, index=y_true.index))
    return {"mae": mean_absolute_error(y_true, y_pred),
            "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "r2": r2_score(y_true, y_pred)}


def build_models():
    ridge = GridSearchCV(Pipeline([("scale", StandardScaler()), ("model", Ridge())]),param_grid={"model__alpha": [0.1, 1, 10, 100]},cv=TimeSeriesSplit(n_splits=3),scoring="neg_root_mean_squared_error")
    rf = RandomForestRegressor(n_estimators=200, max_depth=6, min_samples_leaf=10,max_features=0.5, random_state=42, n_jobs=-1)
    return {"ridge": ridge, "random_forest": rf}


def run(train_split, validation_split):
    train_split = prepare_inputs(train_split)
    validation_split = prepare_inputs(validation_split)
    features = [c for c in get_feature_columns(train_split) if c not in DROP_FEATURES]
    os.makedirs("models",exist_ok=True)
    with open("models/classical_features.json","w")as f:
        json.dump(features,f)


    print(f"{len(features)} input features, {len(train_split)} train rows, "
          f"{len(validation_split)} validation rows")

    rows, importances, models = [], [], {}
    for target in TARGET_FEATURES:
        y_train = train_split[f"target_{target}"]
        y_val = validation_split[f"target_{target}"]
        lo, hi = RANGES.get(target, (None, None))
        for name, base_model in build_models().items():
            model = DeltaModel(base_model, base_col=target,circular=(target == "wind_degree"), lo=lo, hi=hi)
            model.fit(train_split[features], y_train)
            pred = model.predict(validation_split[features])
            rows.append({"feature": target, "model": name, "n_samples": len(y_val),**score(target, y_val, pred)})
            models[(target, name)] = model
            if name == "random_forest":
                importances.append(pd.Series(model.estimator_.feature_importances_, index=features, name=target))
            if name == "ridge":
                print(f" {target}: best ridge alpha = {model.estimator_.best_params_['model__alpha']}")
    return pd.DataFrame(rows), pd.DataFrame(importances).T, models


def compare_with_naive(model_df, validation_split):
    naive = analysisNaiveBaseline(validation_split)
    naive.insert(1, "model", "naive")
    table = pd.concat([naive, model_df], ignore_index=True)

    flat = [t for t in TARGET_FEATURES if validation_split[f"target_{t}"].std() == 0]
    table.loc[table["feature"].isin(flat), "r2"] = np.nan

    naive_rmse = naive.set_index("feature")["rmse"]
    table["beats_naive"] = (table["rmse"] < table["feature"].map(naive_rmse)).astype("boolean")
    table.loc[table["model"] == "naive", "beats_naive"] = pd.NA
    perfect = naive.loc[naive["rmse"] == 0, "feature"]
    table.loc[table["feature"].isin(perfect), "beats_naive"] = pd.NA
    order = {t: i for i, t in enumerate(TARGET_FEATURES)}
    table = table.sort_values(["feature", "model"], key=lambda s: s.map(order) if s.name == "feature" else s)
    return table.reset_index(drop=True), flat


if __name__ == "__main__":
    train_split, validation_split, _ = data_preparation()
    model_df, importance_df, models = run(train_split, validation_split)
    table, flat = compare_with_naive(model_df, validation_split)

    print(table.round(3).to_string(index=False))
    if flat:
        print("\nR2 not meaningful (validation target is constant):", flat)

    table.to_csv("data/results/model_results.csv", index=False)
    importance_df.to_csv("data/results/rf_feature_importances.csv")
    os.makedirs("models", exist_ok=True)
    for (target, name), model in models.items():
        joblib.dump(model, f"models/{target}_{name}.joblib")
    print("\nSaved model_results_v1.csv, rf_feature_importances.csv and models/")

