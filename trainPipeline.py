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
from pathlib import Path
from data_preparation import prepare_All

 
STALE_FILES = ["model_results.csv", "results_statistical.csv", "results_lstm.csv","model_results_all.csv", "best_models.csv"]
RESULTS_DIR = "data/results"
def timed(label,function,durations):
    start = time.time()
    print("Running",label)
    result = function()
    end = time.time()
    totalTime = round(end - start,1)
    durations[label] = totalTime
    print(label,"completed in",totalTime,"s")
    return result

def main(register = True, skip=()):
    start = dt.datetime.now(dt.timezone.utc)
    duration = {}
    warnings = []
    for i in STALE_FILES:
        path  = os.path.join(RESULTS_DIR,i)
        if os.path.exists(path):
            os.remove(path)
    train_split,validation_split,_,df_all = timed("load data",prepare_All,duration)
    print("Train rows:", len(train_split))
    print("Validation rows:", len(validation_split))
    print("All rows:", len(df_all))

    trained = {}
    def classical():
        model_df, importance_df, models = train_model.run(train_split, validation_split)
        trained.update(models)
        table, _ = train_model.compare_with_naive(model_df, validation_split)
        table.to_csv(os.path.join(RESULTS_DIR, "model_results.csv"), index=False)
        importance_df.to_csv(os.path.join(RESULTS_DIR, "feature_importance.csv"))
        for (target, name), model in models.items():
            joblib.dump(model, os.path.join("models", f"{target}_{name}.joblib"))
 
    timed("naive + ridge + random forest", classical, duration) 
    if "statistical" not in skip:
        try:
            result = timed("sarimax",lambda: train_statistical_model.run(train_split, validation_split, df_all),duration,)
            result.to_csv(os.path.join(RESULTS_DIR, "results_statistical.csv"), index=False)
        except Exception as e:
            msg = "sarimax failed: " + str(e)
            print("Warning!", msg)
            warnings.append(msg)
    else:
        print("Skipping statistical model")


    if "lstm" not in skip:
        try:
            result = timed("lstm",lambda: train_lstm_model.run(train_split, validation_split, df_all),duration,)
            result.to_csv(os.path.join(RESULTS_DIR, "results_lstm.csv"), index=False)
        except Exception as e:
            msg = "lstm failed: " + str(e)
            print("WARNING:", msg)
            warnings.append(msg)
    else:
        print("Skipping lstm model")


    table, winners = timed("compare", compare_models.compare, duration)
    compare_models.save(table, winners)
    pd.set_option("display.width", 200)
    print("Best model per metric:")
    print(winners[["feature", "model", "rmse", "mae", "beats_naive"]].round(3).to_string(index=False))

    if register:
        import importlib.util
        import hopsworks
        spec = importlib.util.spec_from_file_location("local_model_registry", "model_registry.py")
        model_registry = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(model_registry)
        project = hopsworks.login(api_key_value=os.getenv("API_KEY_HOPSWORKS"))
        info = {"train_start":train_split["timestamp"].min().isoformat(),"train_end":train_split["timestamp"].max().isoformat(),"validation_start":validation_split["timestamp"].min().isoformat(),
                "validation_end":validation_split["timestamp"].max().isoformat(),}
        timed("register", lambda: model_registry.run_all(project.get_model_registry()), duration)

    else:
        print("Registry not updated")
    try:
        import live_Explanation
        timed("explanations",lambda: live_Explanation.run(trained,train_split,df_all,write=register),duration)
    except Exception as e:
        msg = "explanations fialed:" + str(e)[:200]
        print("WARNING",msg)
        warnings.append(msg)
        
    summary = {
        "started_at": start.isoformat(),
        "reason": os.getenv("TRAIN_REASON", "manual"),
        "train_rows": len(train_split),
        "validation_rows": len(validation_split),
        "durations_seconds": duration,
        "warnings": warnings,
        "winners": dict(zip(winners["feature"], winners["model"]))
    }

    with open(os.path.join(RESULTS_DIR, "train_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("Training completed!")
    print("Total time:", round(sum(duration.values()), 1), "seconds")
    print("Warnings:", len(warnings))
 
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-register", action="store_true")
    parser.add_argument("--skip", default="", help="comma separated: statistical,lstm")
    args = parser.parse_args()
    main(register=not args.no_register,skip=tuple(s.strip() for s in args.skip.split(",") if s.strip()))