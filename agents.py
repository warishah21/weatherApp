import datetime as dt
import json
import os
from typing import TypedDict
import pandas as pd
from langgraph.graph import END, START, StateGraph

METRICS = ["weather", "humidity", "wind_speed", "wind_degree","precipitation", "rain_probability", "uv_index", "fused_aqi"]
REPORT_HOUR = 6
LOGS = "data/logs"

def load_memory():
    path = f"{LOGS}/memory.json"
    if os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    return {"last_report": None, "alert_keys": []}

class State(TypedDict, total=False):
    time: str
    forecast: dict
    alerts: list
    report: str
    drift: dict
    memory: dict
    new_alert: bool

def forecast_Agents(s: State):
    forecast = {m: 0.0 for m in METRICS}
    os.makedirs(LOGS, exist_ok=True)
    path = f"{LOGS}/forecast_ledger.csv"
    rows = [{"time": s["time"], "metrics": m, "forecast": v} for m, v in forecast.items()]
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
    run()
