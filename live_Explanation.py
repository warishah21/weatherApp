import datetime as dt
import os
import json 
import time
import pandas as pd
import numpy as np
METRICS = ["weather","humidity","wind_speed","wind_degree","precipitation","rain_probability","uv_index","fused_aqi"]
Labels = {"weather": "temperature","humidity":"humidity","wind_speed":"wind speed","wind_degree":"wind direction","precipitation":"rain amount","rain_probability":"Rain Probability","uv_index":"UV Index","fused_aqi":"air quality"}

def name(features):
    if features in Labels:
        return Labels[features]
    if features == "hour":
        return "hour"
    if features == "weekday":
        return "the day of the week"
    if features in ("wind_dir_sin","wind_dir_cos"):
        return "wind direction"
    for suff,txt in [("_avg6","average {}(last 6 hours)"),("_avg24","average {}(last 24 hours)"),("_diff3","recent change in {} (3hours)")]:
        base = features[:-len(suff)]
        if features.endswith(suff) and base in Labels:
            return txt.format(Labels[base])
    return None

def label(value,feature,top):
    out = {}
    for feat,val in zip(feature,value):
        n = name(feat)
        if n:
            out[n] = out.get(n,0.0)+float(val)
    return sorted(out.items(),key = lambda kv: -abs(kv[1]))[:top]

def run(models, train_split, df_all, hours=168, top=8, write=True):
    import shap
    from lime.lime_tabular import LimeTabularExplainer
    from train_model import prepare_inputs
    with open("models/classical_features.json", encoding="utf-8") as f:
        features = json.load(f)
    recent_all = prepare_inputs(df_all.sort_values("timestamp").tail(hours))
    recent = recent_all[features].dropna()
    if len(recent) < 24:
        raise ValueError("not enough recent rows to explain")
    background = prepare_inputs(train_split)[features].dropna()
    newest = recent.iloc[[-1]]
    stamp = pd.Timestamp.now(tz="UTC").floor("h").isoformat()
    data_time = pd.Timestamp(recent_all.loc[newest.index[0], "timestamp"]).isoformat()

    rows = []
    for m in METRICS:
        wrapped = models.get((m, "random_forest"))
        if wrapped is None:
            continue
        inner = wrapped.estimator_                                  
        values = np.abs(np.asarray(shap.TreeExplainer(inner).shap_values(recent))).mean(axis=0)
        total = float(values.sum()) or 1.0
        for rank, (name, v) in enumerate(label(values, features, top), start=1):
            rows.append({"kind": "shap_daily", "time": stamp, "metric": m, "rank": rank, "label": name,"share": v / total, "data_until": data_time})
        explainer = LimeTabularExplainer(background.to_numpy(), feature_names=features, mode="regression", random_state=42)
        exp = explainer.explain_instance(newest.to_numpy()[0],
                                         lambda a: inner.predict(pd.DataFrame(a, columns=features)),
                                         num_features=len(features))
        weights = list(exp.as_map().values())[0]
        by_input = [(features[i], w) for i, w in weights]
        current, forecast = float(newest[m].iloc[0]), float(wrapped.predict(newest)[0])
        for rank, (name, w) in enumerate(label([w for _, w in by_input], [f for f, _ in by_input], top), start=1):
            rows.append({"kind": "lime_daily", "time": stamp, "metric": m, "rank": rank, "label": name,"weight": w, "current": current, "forecast": forecast, "data_until": data_time})
    print(f"explanations: {len(rows)} rows for {len({r['metric'] for r in rows})} metrics")
    if write:
        write_rows(rows, stamp)
    return rows
 
 
def write_rows(rows, stamp):
    import hopsworks
    run_id = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d%H%M%S")
    df = pd.DataFrame({
        "row_id": [f"explain-{run_id}-{i}" for i in range(len(rows))],
        "time": pd.to_datetime([r["time"] for r in rows], utc=True),
        "kind": [r["kind"] for r in rows],
        "data": [json.dumps({k: v for k, v in r.items() if k != "kind"}, default=str) for r in rows]})
    fs = hopsworks.login(api_key_value=os.getenv("API_KEY_HOPSWORKS")).get_feature_store()
    for attempt in (1, 2):
        try:
            fg = fs.get_or_create_feature_group(
                name="agent_logs", version=1, primary_key=["row_id"], event_time="time",
                time_travel_format="HUDI", description="Agent logs: ledger, alerts, reports, LLM calls, failures, state")
            fg.insert(df, wait=True)
            return
        except Exception:
            if attempt == 2:
                raise
            time.sleep(30)
