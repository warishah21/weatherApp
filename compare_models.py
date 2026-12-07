import os
import numpy as np
import pandas as pd
TARGET_FEATURES = ["weather","humidity","wind_speed","wind_degree","precipitation","rain_probability","uv_index","fused_aqi"]


FILES = ["model_results.csv", "results_statistical.csv", "results_lstm.csv"]

parts = [pd.read_csv(f) for f in FILES if os.path.exists(f)]
missing = [f for f in FILES if not os.path.exists(f)]
if missing:
    print("Not found (skipped):", missing)

table = pd.concat(parts, ignore_index=True)
table = table.drop_duplicates(subset=["feature", "model"], keep="last")
if "note" not in table.columns:
    table["note"] = ""

naive = table[table["model"] == "naive"].set_index("feature")
naive_rmse = table["feature"].map(naive["rmse"])

flat = naive.index[naive["r2"].isna()]
table.loc[table["feature"].isin(flat), "r2"] = np.nan
table["beats_naive"] = (table["rmse"] < naive_rmse).astype("boolean")
table.loc[table["model"] == "naive", "beats_naive"] = pd.NA
table.loc[table["feature"].isin(naive.index[naive["rmse"] == 0]), "beats_naive"] = pd.NA

order = {t: i for i, t in enumerate(TARGET_FEATURES)}
table = table.sort_values(["feature", "rmse"], key=lambda s: s.map(order) if s.name == "feature" else s)
table.to_csv("data/results/model_results_all.csv", index=False)


candidates = table[(table["model"] != "naive") & table["rmse"].notna()]
winners = (candidates.sort_values(["rmse", "mae"]).groupby("feature", as_index=False).first())
winners["beats_naive"] = winners["beats_naive"].astype(object).where(winners["beats_naive"].notna(), "not evaluable")
winners["_o"] = winners["feature"].map(order)
winners = winners.sort_values("_o").drop(columns="_o")
winners.to_csv("data/results/best_models.csv", index=False)

pd.set_option("display.width", 200)
print(table[["feature", "model", "mae", "rmse", "r2", "beats_naive"]].round(3).to_string(index=False))
print("\nBest model per metric:")
print(winners[["feature", "model", "rmse", "mae", "beats_naive"]].round(3).to_string(index=False))
