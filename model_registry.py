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
RESULTS_FILE = "model_results_all.csv"
LOG_FILE = Path("data/results/registry_log.csv")
MIN_GAIN = 0.0  
CLASSICAL_MODELS = {"ridge", "random_forest"}
TARGET_FEATURES = ["weather","humidity","wind_speed","wind_degree","precipitation","rain_probability","uv_index","fused_aqi"]


def get_model_name(target):
    return f"forecast_{target}"


def calculate_skill(rmse, naive_rmse):
    if not np.isfinite(rmse) or not np.isfinite(naive_rmse) or naive_rmse <= 0:
        return None
    return float(1 - rmse / naive_rmse)


def find_best_saved_model(target, results_df):
    naive_rows = results_df[(results_df["feature"] == target) & (results_df["model"] == "naive")]
    naive_rmse = float(naive_rows["rmse"].iloc[0])

    candidates = results_df[
        (results_df["feature"] == target)
        & (results_df["model"] != "naive")
        & (results_df["rmse"].notna())
    ]
    candidates = candidates.sort_values(by=["rmse", "mae"])

    for _, row in candidates.iterrows():
        model_name_str = row["model"]
        model_path = os.path.join(MODELS_DIR, f"{target}_{model_name_str}.joblib")
        if os.path.exists(model_path):
            return row, model_path, naive_rmse
        print(f" {target}: {model_name_str} has no saved file, trying the next best")

    return None, None, naive_rmse


def prepare_staging_folder(target, row, model_path, metrics):
    folder = os.path.join(STAGING_DIR, target)

    if os.path.exists(folder):
        shutil.rmtree(folder)
    os.makedirs(folder)

    shutil.copy(model_path, os.path.join(folder, "model.joblib"))

    if os.path.exists("delta_model.py"):
        shutil.copy("delta_model.py", folder)

    features_file = os.path.join(MODELS_DIR, "classical_features.json")
    if row["model"] in CLASSICAL_MODELS and os.path.exists(features_file):
        shutil.copy(features_file, os.path.join(folder, "features.json"))

    metadata = {
        "target": target,
        "model": row["model"],
        "horizon_hours": 24,
        "metrics": metrics,
        "trained_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    meta_path = os.path.join(folder, "meta.json")
    with open(meta_path, "w") as file:
        json.dump(metadata, file, indent=2)

    return folder


def get_current_best_skill(model_registry, registry_model_name):
    try:
        best_model = model_registry.get_best_model(registry_model_name, "skill", "max")
    except Exception:
        return None

    if best_model is None or best_model.training_metrics is None:
        return None

    return best_model.training_metrics.get("skill")


def run_registry(model_registry, dry_run=False):
    results_df = pd.read_csv(RESULTS_FILE)
    log_entries = []

    for target in TARGET_FEATURES:
        row, model_path, naive_rmse = find_best_saved_model(target, results_df)

        if row is None:
            print(f"{target}: no saved model available, skipped")
            log_entries.append({
                "feature": target,
                "action": "skipped (no saved model)",
            })
            continue

        raw_skill = calculate_skill(float(row["rmse"]), naive_rmse)
        is_evaluable = raw_skill is not None
        if is_evaluable:
            new_skill = raw_skill
        else:
            new_skill = 0.0

        metrics = {
            "rmse": float(row["rmse"]),
            "mae": float(row["mae"]),
            "naive_rmse": naive_rmse,
            "skill": new_skill,
            "evaluable": float(is_evaluable),
        }
        if np.isfinite(row["r2"]):
            metrics["r2"] = float(row["r2"])

        reg_name = get_model_name(target)
        cur_skill = get_current_best_skill(model_registry, reg_name)

        if cur_skill is None:
            should_register = True
            reason = "first model for this metric"
        elif new_skill > cur_skill + MIN_GAIN:
            should_register = True
            reason = "better than the current model"
        else:
            should_register = False
            reason = "not better than the current model"

        version = ""
        if should_register and not dry_run:
            folder = prepare_staging_folder(target, row, model_path, metrics)
            hopsworks_model = model_registry.python.create_model(
                name=reg_name,
                metrics=metrics,
                description=f"{row['model']} forecasting {target} 24h ahead",
            )
            hopsworks_model.save(folder)
            if hopsworks_model.version is not None:
                version = hopsworks_model.version

        if dry_run and should_register:
            action = "would register"
        elif should_register:
            action = "registered"
        else:
            action = "kept current"

        if cur_skill is None:
            cur_skill_text = "-"
        else:
            cur_skill_text = f"{cur_skill:.3f}"

        print(f"{target}: {row['model']} skill {new_skill:.3f} (current {cur_skill_text}) -> {action} ({reason})")

        log_entries.append({
            "time": dt.datetime.now(dt.timezone.utc).isoformat(),
            "feature": target,
            "model": row["model"],
            "new_skill": new_skill,
            "current_skill": cur_skill,
            "action": action,
            "version": version,
        })

    if not dry_run and len(log_entries) > 0:
        log_df = pd.DataFrame(log_entries)
        write_header = not os.path.exists(LOG_FILE)
        log_df.to_csv(LOG_FILE, mode="a", index=False, header=write_header)

    return log_entries


if __name__ == "__main__":
    import hopsworks

    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="print decisions, register nothing")
    args = parser.parse_args()

    api_key = os.getenv("API_KEY_HOPSWORKS")
    project = hopsworks.login(api_key_value=api_key)
    registry = project.get_model_registry()
    run_registry(registry, dry_run=args.dry_run)