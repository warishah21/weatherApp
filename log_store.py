import datetime as dt
import json
import os
import time
import pandas as pd

def write_rows(rows,prf="log"):
    if not rows:
        return
    import hopsworks
    RunId = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d%H%M%S")
    data = pd.DataFrame({"rows_id":[f"{prf}-{RunId}-{i}" for i in range(len(rows))],
        "time": pd.to_datetime([r["time"] for r in rows], utc=True),
        "kind": [r["kind"] for r in rows],
        "data": [json.dumps({k: v for k, v in r.items() if k != "kind"}, default=str) for r in rows]})
    fs = hopsworks.login(api_key_value=os.getenv("API_KEY_HOPSWORKS")).get_feature_store()
    for attempt in (1, 2):
        try:
            fg = fs.get_or_create_feature_group(
                name="agent_logs", version=1, primary_key=["row_id"], event_time="time",
                time_travel_format="HUDI", description="Agent logs: ledger, alerts, reports, LLM calls, failures, state")
            fg.insert(data, wait=True)
            return
        except Exception:
            if attempt == 2:
                raise
            time.sleep(30)
