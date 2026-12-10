import os
import numpy as np
import pandas as pd
 
TARGET_FEATURES = ["weather","humidity","wind_speed","wind_degree","precipitation","rain_probability","uv_index","fused_aqi"]
 
FILES = ["model_results.csv", "results_statistical.csv", "results_lstm.csv"]
RESULTS_DIR = "data/results"
 
def compare(results_dir: str = RESULTS_DIR):
    paths = [os.path.join(results_dir, f) for f in FILES]
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        print("Not found (skipped):", missing)
    parts = [pd.read_csv(p) for p in paths if os.path.exists(p)]
    if not parts:
        raise FileNotFoundError("No result files found. Run the training scripts first.")
 
    table = pd.concat(parts, ignore_index=True)
    table = table.drop_duplicates(subset=["feature", "model"], keep="last")
    if "note" not in table.columns:
        table["note"] = ""
    if not (table["model"] == "naive").any():
        raise ValueError("No naive baseline rows: model_results.csv (naive + Ridge + RF) is required.")
 
    naive = table[table["model"] == "naive"].set_index("feature")
    naive_rmse = table["feature"].map(naive["rmse"])
 
    # R2 is meaningless when the validation target never changes (e.g. no rain)
    flat = naive.index[naive["r2"].isna()]
    table.loc[table["feature"].isin(flat), "r2"] = np.nan
    table["beats_naive"] = (table["rmse"] < naive_rmse).astype("boolean")
    table.loc[table["model"] == "naive", "beats_naive"] = pd.NA
    table.loc[table["feature"].isin(naive.index[naive["rmse"] == 0]), "beats_naive"] = pd.NA
 
    order = {t: i for i, t in enumerate(TARGET_FEATURES)}
    table = table.sort_values(["feature", "rmse"],
                              key=lambda s: s.map(order) if s.name == "feature" else s)
 
    # winner per metric among the trained models (naive is the yardstick, not a candidate)
    candidates = table[(table["model"] != "naive") & table["rmse"].notna()]
    winners = candidates.sort_values(["rmse", "mae"]).groupby("feature", as_index=False).first()
    winners["beats_naive"] = winners["beats_naive"].astype(object).where(
        winners["beats_naive"].notna(), "not evaluable")
    winners["_o"] = winners["feature"].map(order)
    winners = winners.sort_values("_o").drop(columns="_o").reset_index(drop=True)
    return table.reset_index(drop=True), winners
 
 
def save(table, winners, results_dir: str = RESULTS_DIR):
    os.makedirs(results_dir, exist_ok=True)
    table.to_csv(os.path.join(results_dir, "model_results_all.csv"), index=False)
    winners.to_csv(os.path.join(results_dir, "best_models.csv"), index=False)
 
 
def main():
    table, winners = compare()
    save(table, winners)
    pd.set_option("display.width", 200)
    print(table[["feature", "model", "mae", "rmse", "r2", "beats_naive"]].round(3).to_string(index=False))
    print("\nBest model per metric:")
    print(winners[["feature", "model", "rmse", "mae", "beats_naive"]].round(3).to_string(index=False))
 
 
if __name__ == "__main__":
    main()