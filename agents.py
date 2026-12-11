import datetime as dt
import json
import os
import joblib
import logging
import numpy as np
from typing import TypedDict
import pandas as pd
from langgraph.graph import END, START, StateGraph
from dotenv import load_dotenv
load_dotenv()
from train_model import prepare_inputs


METRICS = ["weather", "humidity", "wind_speed", "wind_degree","precipitation", "rain_probability", "uv_index", "fused_aqi"]
REPORT_HOUR = 6
LOGS = "data/logs"
CACHE = "cache_weather_featires.pkl"
all_Results = "data/results/model_results_all.csv"
best_model = "data/results/best_model.csv"
features_json = "models/classical_features.json"
models_folder = "models"
limits = {"humidity": (0, 100), "rain_probability": (0, 100), "precipitation": (0, None),
          "wind_speed": (0, None), "uv_index": (0, None), "fused_aqi": (0, None)}
modelSupported = {"ridge", "random_forest"} 
USE_CACHE = os.getenv("USE_CACHE") == "1"
MAX_HOURS=3

log= logging.getLogger("agents")

def load_memory():
    path = f"{LOGS}/memory.json"
    if os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    return {"last_report": None, "alert_keys": []}

def load_feature_store():
    raise NotImplementedError("Feature stor not implemented yet")

def loadHistory():
    df =None
    if not USE_CACHE:
        try:
            df = load_feature_store()
        except Exception as e:
            log.warning("feature store not available,using cache",e)
    if df is None:
        if not os.path.exists(CACHE):
            raise FileNotFoundError(CACHE,"file not found")
        df =pd.read_pickle(CACHE)
    return df.sort_values("timestamp").tail(24*7).reset_index(drop=True)

       

class State(TypedDict, total=False):
    time: str
    forecast: dict
    alerts: list
    report: str
    drift: dict
    memory: dict
    new_alert: bool

def read_csv_or_empty(path, columns):
    return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=columns)

def pick_model(metric, best, results):
    winner = best.get(metric)
    if winner in modelSupported:
        return winner, ""
    ok = results[(results["feature"] == metric) & results["model"].isin(modelSupported)].dropna(subset=["rmse"])
    if len(ok):
        return ok.sort_values("rmse").iloc[0]["model"], f"winner {winner} not wired in yet"
    return None, f"no usable model (winner {winner})"

def predict(m , k,row,feat):
    m = joblib.load(f"{models_folder}/{m}_{k}.joblib")
    y = float(np.ravel(m.predict(row[feat]))[0])
    if not np.isfinite(y):
        raise ValueError("prediction Invalid, infintie number")
    return y

def checkLimit(metric, value, current, history):
    notes = []
    if metric == "wind_degree":
        value = value % 360
    lo, hi = limits.get(metric, (None, None))
    if (lo is not None and value < lo) or (hi is not None and value > hi):
        notes.append(f"clipped from {value:.2f}")
        value = float(np.clip(value, lo, hi))
    std = history[metric].std()
    gap = abs((value - current + 180) % 360 - 180) if metric == "wind_degree" else abs(value - current)
    if np.isfinite(std) and std > 0 and gap > 4 * std:
        notes.append(f"far from current ({gap:.2f} > 4 x std {std:.2f})")
    return value, "; ".join(notes)

def forecast_Agents(s: State):
    history = loadHistory()
    with open(features_json,"r")as f:
        features = json.load(f)
    complete = prepare_inputs(history).dropna(subset=features)
    if complete.empty:
        raise ValueError("no row has all input features")
    row = complete.iloc[[-1]]
    latest = pd.Timestamp(row["timestamp"].iloc[0])
    age = (pd.Timestamp(s["time"]) - latest).total_seconds() / 3600
    target_time = (latest + pd.Timedelta(hours=24)).isoformat()
    age_note = f"features are {age:.0f}h old" if age > MAX_HOURS else ""

    best = dict(read_csv_or_empty(best_model, ["feature", "model"])[["feature", "model"]].values)
    results = read_csv_or_empty(all_Results, ["feature", "model", "rmse"])

    forecast, rows = {}, []
    for m in METRICS:
        current = float(row[m].iloc[0])
        kind, note = pick_model(m, best, results)
        try:
            if kind is None:
                raise ValueError(note)
            value, used = predict(m, kind, row, features), kind
        except Exception as e:
            log.warning("%s: %s -> using the current value", m, e)
            value, used, note = current, "naive", f"fallback: {e}"
        value, check_note = checkLimit(m, value, current, history)
        note = "; ".join(n for n in (note, check_note, age_note) if n)
        forecast[m] = value
        rows.append({"time": s["time"], "target_time": target_time, "metric": m, "model": used,"current": current, "forecast": value, "note": note})
        log.info("%-17s %-14s now %9.2f -> +24h %9.2f", m, used, current, value)

    os.makedirs(LOGS, exist_ok=True)
    path = f"{LOGS}/forecast_ledger.csv"
    pd.DataFrame(rows).to_csv(path, mode="a", header=not os.path.exists(path), index=False)
    return {"forecast": forecast} 

def alertAgents(s: State):
    alerts = []
    new_alert = any(a["key"] not in s["memory"]["alert_keys"] for a in alerts)
    return {"alerts": alerts, "new_alert": new_alert}

def reportAgent(s: State):
    text = "stub report"
    os.makedirs(LOGS, exist_ok=True)
    path = f"{LOGS}/reports.csv"
    rows = [{"time": s["time"], "report": text}]
    pd.DataFrame(rows).to_csv(path, mode="a", header=not os.path.exists(path), index=False)
    return {"report": text}

def driftAgents(s: State):
    return {"drift": {}}

def next_step(s: State):
    now = dt.datetime.fromisoformat(s["time"])
    due = now.replace(hour=REPORT_HOUR)
    last = s["memory"]["last_report"]
    daily = now >= due and (last is None or dt.datetime.fromisoformat(last) < due)
    return "report" if s.get("new_alert") or daily else "drift"

g = StateGraph(State)
g.add_node("forecast", forecast_Agents)
g.add_node("alert", alertAgents)
g.add_node("report", reportAgent)
g.add_node("drift", driftAgents)

g.add_edge(START, "forecast")
g.add_edge("forecast", "alert")
g.add_conditional_edges("alert", next_step, {"report": "report", "drift": "drift"})
g.add_edge("report", "drift")
g.add_edge("drift", END)
graph = g.compile()

def run(at=None):
    now = (at or dt.datetime.now(dt.timezone.utc)).replace(minute=0, second=0, microsecond=0)
    memory = load_memory()
    final = graph.invoke({"time": now.isoformat(), "memory": memory})
    os.makedirs(LOGS, exist_ok=True)
    memory = {"last_report": now.isoformat() if final.get("report") else memory["last_report"],"alert_keys": [a["key"] for a in final.get("alerts", [])]}
    with open(f"{LOGS}/memory.json", "w") as f:
        json.dump(memory, f)
    return final

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run()
