import argparse
import datetime as dt
import json
import os
import shutil
import numpy as np
import pandas as pd
from pathlib import Path

MODELS_DIR = "models"
STAGING_DIR = "registry_staging"
RESULTS_FILE = "data/results/model_results_all.csv"
LOG_FILE = Path("data/results/registry_log.csv")
MIN_GAIN = 0.0  
CLASSICAL_MODELS = {"ridge", "random_forest"}
TARGET_FEATURES = ["weather","humidity","wind_speed","wind_degree","precipitation","rain_probability","uv_index","fused_aqi"]

def get_model_name(target, prefix=""):
    return f"{prefix}_{target}" if prefix else f"forecast_{target}"

def calculate_skill(rmse, naive_rmse):
    if not np.isfinite(rmse) or not np.isfinite(naive_rmse) or naive_rmse <= 0:
        return None
    return float(1 - rmse / naive_rmse)

def pickCandidate(targets, results, families=None):
    naive_rmse = float(results[(results.feature == targets) & (results.model == "naive")]["rmse"].iloc[0])
    rows = results[(results.feature == targets) & (results.model != "naive") & results["rmse"].notna()]
    if families:
        rows = rows[rows["model"].isin(families)]
    for _, row in rows.sort_values(["rmse", "mae"]).iterrows():
        path = os.path.join(MODELS_DIR, f"{targets}_{row['model']}.joblib")
        if os.path.exists(path):
            return row, path, naive_rmse
        print(f"{targets}: {row['model']} has no saved file, trying the next best")
    return None, None, naive_rmse 


def stageArtifact(target,row,path,metrics,info=None):
    folder = os.path.join(STAGING_DIR,target)
    shutil.rmtree(folder,ignore_errors=True)
    os.makedirs(folder)
    shutil.copy(path,os.path.join(folder,"model.joblib"))
    if os.path.exists("deltamodel.py"):
        shutil.copy("deltamodel.py",folder)
    featureFile=os.path.join(MODELS_DIR,"classical_features.json")
    if row["model"] in CLASSICAL_MODELS and os.path.exists(featureFile):
        shutil.copy(featureFile,os.path.join(folder,"features.json"))
    meta = {"target":target, "model":row["model"],"horizon_hours":24,"metrics":metrics,"trained_at":dt.datetime.now(dt.timezone.utc).isoformat(),
            "selection_rule":"lowest validation RMSE; replaces the current model only if its skill is higher",**(info or {})}
    with open(os.path.join(folder,"meta.json"),"w") as f:
        json.dump(meta,f,indent=2)
    return folder


def get_current_best_skill(model_registry, registry_model_name):
    try:
        best_model = model_registry.get_best_model(registry_model_name, "skill", "max")
    except Exception:
        return None, None

    if best_model is None:
        return None, None

    metrics = getattr(best_model, "training_metrics", None) or {}
    version = getattr(best_model, "version", None)
    return metrics.get("skill"), version

def run_registry(model_registry, dry_run=False, prefix="", families=None, info=None, events_out=None):
    results_df = pd.read_csv(RESULTS_FILE)
    log_entries, events = [], []
    info = info or {}
    for target in TARGET_FEATURES:
        row, model_path, naive_rmse = pickCandidate(target, results_df, families=families)
        if row is None:
            print(f"{target}: no saved model available")
            log_entries.append({"feature": target, "action": "skipped (no saved model)"})
            continue

        raw_skill = calculate_skill(float(row["rmse"]), naive_rmse)
        is_evaluable = raw_skill is not None
        newSkill = raw_skill if is_evaluable else 0.0
        metrics = {"rmse": float(row["rmse"]), "mae": float(row["mae"]), "naive_rmse": naive_rmse, "skill": newSkill, "evaluable": float(is_evaluable)}

        if np.isfinite(row["r2"]):
            metrics["r2"] = float(row["r2"])

        model_name = get_model_name(target, prefix=prefix)
        currentSkill, currentVersion = get_current_best_skill(model_registry, model_name)
        if currentSkill is None:
            register, reason = True, "first model of this metric"
        elif newSkill > currentSkill + MIN_GAIN: 
            register, reason = True, "better than the current model"
        else:
            register, reason = False, "no better model"

        version = ""
        if register and not dry_run:
            folder = stageArtifact(target, row, model_path, metrics, info)
            model = model_registry.python.create_model(name=model_name, metrics=metrics, description=f"{row['model']} forecasting {target} 24h ahead")
            model.save(folder)
            version = getattr(model, "version", "")
        action = ("would register" if dry_run and register else "registered" if register else "kept current")
        cur_txt = "-" if currentSkill is None else f"{currentSkill:.3f}"
        print(f"{model_name}: {row['model']} skill {newSkill:.3f} (current {cur_txt}) -> {action} ({reason})")
        now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
        log_entries.append({"time": now_iso, "feature": model_name, "model": row["model"], "new_skill": newSkill, "current_skill": currentSkill, "action": action, "version": version})
        events.append({"kind": "registry_events", "time": now_iso, "name": model_name, "metric": target, "model": row["model"],
                       "version": str(version), "action": action, "is_current": bool(register),
                       "current_version": str(version if register else currentVersion),
                       "skill": newSkill, "current_skill": currentSkill, "evaluable": bool(is_evaluable),
                       "rmse": metrics["rmse"], "mae": metrics["mae"], "r2": metrics.get("r2"), **info})
 
    if not dry_run and log_entries:
        pd.DataFrame(log_entries).to_csv(LOG_FILE, mode="a", index=False, header=not os.path.exists(LOG_FILE))
    if events_out is not None:
        events_out.extend(events)
    else:
        save_events(events, dry_run)
    return log_entries 

def save_events(events, dry_run=False):
    if dry_run or not events:
        return
    try:
        from log_store import write_rows
        write_rows(events, prefix="registry")
    except Exception as e:
        print(f"Could not save the registry events: {str(e)[:150]}")

def run_all(model_registry, dry_run=False):
    events = []
    log = run_registry(model_registry, dry_run)
    log += run_registry(model_registry, dry_run, prefix="live", families=CLASSICAL_MODELS)
    save_events(events, dry_run)
    return log
    return log


if __name__ == "__main__":
    import hopsworks
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="print decisions, register nothing")
    args = parser.parse_args()
    project = hopsworks.login(api_key_value=os.getenv("API_KEY_HOPSWORKS"))
    run_all(project.get_model_registry(), dry_run=args.dry_run)

 














