import argparse
import datetime as dt
import json
import os
import time
import pandas as pd
import joblib
import compare_models
import train_model
import train_lstm_model
import train_statistical_model
from data_preparation import prepare_All
 
STALE_FILES = ["model_results.csv", "results_statistical.csv", "results_lstm.csv","model_results_all.csv", "best_models.csv"]
RESULTS_DIR = "data/results"
def timed(label, fn, durations):
    start = time.time()
    print(f"\n=== {label} ===")
    result = fn()
    durations[label] = round(time.time() - start, 1)
    print(f"[{label}: {durations[label]}s]")
    return result
 
 
def main(register: bool = True, skip: tuple = ()):
    started = dt.datetime.now(dt.timezone.utc)
    durations, warnings_list = {}, []
 
    for name in STALE_FILES:
        path = os.path.join(RESULTS_DIR, name)
        if os.path.exists(path):
            os.remove(path)
 
    train_split, validation_split, _, df_all = timed("load data", prepare_All, durations)
    print(f"train {len(train_split)} rows | validation {len(validation_split)} rows | "
          f"all {len(df_all)} rows")
 
    def classical():
        model_df, importance_df, models = train_model.run(train_split, validation_split)
        table, _ = train_model.compare_with_naive(model_df, validation_split)
        table.to_csv(os.path.join(RESULTS_DIR, "model_results.csv"), index=False)
        importance_df.to_csv(os.path.join(RESULTS_DIR, "feature_importance.csv"))
        for (target, name), model in models.items():
            joblib.dump(model, os.path.join("models", f"{target}_{name}.joblib"))
 
    timed("naive + ridge + random forest", classical, durations) 
 
    optional = {
        "statistical": ("sarimax", lambda: train_statistical_model.run(train_split, validation_split, df_all),
                        "results_statistical.csv"),
        "lstm": ("lstm", lambda: train_lstm_model.run(train_split, validation_split, df_all),
                 "results_lstm.csv"),
    }
    for key, (label, fn, filename) in optional.items():
        if key in skip:
            print(f"\n(skipping {key})")
            continue
        try:
            timed(label, lambda: fn().to_csv(os.path.join(RESULTS_DIR, filename), index=False), durations)
        except Exception as e:    
            msg = f"{label} failed: {e}"
            print("WARNING:", msg)
            warnings_list.append(msg)
 
    table, winners = timed("compare", compare_models.compare, durations)
    compare_models.save(table, winners)
    pd.set_option("display.width", 200)
    print("\nBest model per metric:")
    print(winners[["feature", "model", "rmse", "mae", "beats_naive"]].round(3).to_string(index=False))
 
    if register:
        import hopsworks
        import model_registry
        project = hopsworks.login(api_key_value=os.getenv("API_KEY_HOPSWORKS"))
        timed("register", lambda: model_registry.run_registry(project.get_model_registry()), durations)
    else:
        print("\n(--no-register: registry not touched)")
 
    summary = {"started_at": started.isoformat(), "reason": os.getenv("TRAIN_REASON", "manual"),
               "train_rows": len(train_split), "validation_rows": len(validation_split),
               "durations_seconds": durations, "warnings": warnings_list,
               "winners": dict(zip(winners["feature"], winners["model"]))}
    with open(os.path.join(RESULTS_DIR, "training_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nDone in {sum(durations.values()):.0f}s. Warnings: {len(warnings_list)}")
 
 
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-register", action="store_true")
    parser.add_argument("--skip", default="", help="comma separated: statistical,lstm")
    args = parser.parse_args()
    main(register=not args.no_register,
         skip=tuple(s.strip() for s in args.skip.split(",") if s.strip()))