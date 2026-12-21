"""Summary of the agent logs, to check the agents and to fill the report's agent section.
  python check_agents.py          reads data/logs/*.csv (local runs)
  python check_agents.py --live   reads the agent_logs feature group (runs made by the Action)
"""
import argparse
import json
import os
 
import pandas as pd
 
TABLES = ["forecast_ledger", "alerts", "reports", "agent_calls", "agent_failures", "drift_log", "agent_state"]
 
 
def load_tables(live):
    if live:
        import hopsworks
        from dotenv import load_dotenv
        load_dotenv()
        fs = hopsworks.login(api_key_value=os.getenv("API_KEY_HOPSWORKS")).get_feature_store()
        raw = fs.get_feature_group("agent_logs", version=1).read().sort_values("time")
        return {t: pd.DataFrame([json.loads(x) for x in raw[raw["kind"] == t]["data"]]) for t in TABLES}
    return {t: pd.read_csv(f"data/logs/{t}.csv") if os.path.exists(f"data/logs/{t}.csv") else pd.DataFrame()
            for t in TABLES}
 
 
def counts(series):
    """value counts as a plain dict (no numpy types in the output)"""
    return {k: int(v) for k, v in series.value_counts().items()}
 
 
def title(text):
    print(f"\n=== {text}")
 
 
parser = argparse.ArgumentParser()
parser.add_argument("--live", action="store_true")
T = load_tables(parser.parse_args().live)
ledger, alerts, reports = T["forecast_ledger"], T["alerts"], T["reports"]
calls, fails, drift = T["agent_calls"], T["agent_failures"], T["drift_log"]
verdict = {}
 
title("Forecast agent (checklist: 8 sensible forecasts)")
if ledger.empty:
    print("no ledger rows yet")
else:
    print(f"{ledger['time'].nunique()} runs, {len(ledger)} forecasts")
    print("models used:", counts(ledger["model"]))
    naive = ledger[ledger["model"] == "naive"]
    if len(naive):
        print("naive fallbacks by metric:", counts(naive["metric"]))
        print("latest reasons:", list(naive["note"].dropna().astype(str).str[:70].unique()[-3:]))
    last = ledger[ledger["time"] == ledger["time"].max()]
    print("\nlatest run:\n" + last[["metric", "model", "current", "forecast"]].round(2).to_string(index=False))
 
title("Alert agent (checklist: alerts fire, LLM works, fallback exists)")
if alerts.empty:
    print("no alerts yet: nothing to check (a forecast has to cross a threshold)")
else:
    one = alerts.drop_duplicates(["time", "key"])
    print("alerts per type:", counts(one["key"]))
    print("wording source:", counts(one["source"]), "(llm = Groq wrote it, template = fixed text)")
    print(f"LLM alerts: {'OK' if (one['source'] == 'llm').any() else 'none yet'}"
          f" | fallback texts used: {int((one['source'] == 'template').sum())}")
 
title("Report agent (checklist: once a day and after a new alert)")
if reports.empty:
    print("no reports yet")
else:
    reports["day"] = reports["time"].astype(str).str[:10]
    print(reports.groupby("day").agg(reports=("time", "count"), sources=("source", counts))
          .to_string())
    print("(more than 1 per day is correct only when a NEW alert appeared that day)")
    print("\nlatest report:\n" + str(reports["report"].iloc[-1])[:400])
 
title("Drift agent (checklist: drift log fills)")
if drift.empty:
    print("no drift rows yet (it checks once every 24 hours)")
else:
    print(f"last check: {drift['time'].max()} | rows: {len(drift)}")
    print(drift[drift["time"] == drift["time"].max()][["metric", "drift_type", "score", "threshold", "drifted"]]
          .round(2).to_string(index=False))
    print("actions taken:", counts(drift[drift["drifted"].astype(str) == "True"]["action"]))
 
title("LLM calls and failures (checklist: call log and failure log fill)")
if calls.empty:
    print("no LLM calls yet")
else:
    ok = (calls["status"] == "ok").mean()
    print(f"{len(calls)} calls | {ok:.0%} ok | latency median {calls['latency_s'].median():.1f}s, max {calls['latency_s'].max():.1f}s")
    print("by agent:", counts(calls["agent"]), "| by model:", counts(calls["model"]))
print("failures logged:", 0 if fails.empty else len(fails))
if not fails.empty:
    print(fails["error"].astype(str).str[:70].value_counts().head(5).to_string())