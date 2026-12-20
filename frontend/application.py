import glob
import json
import os
import pandas as pd
import streamlit as st
st.set_page_config(page_title="Agent Weather",layout="wide")
results = "data/results"
explain = f"{results}/explain"
LOG_TABLES=["forecast_ledger","alerts","reports","agent_calls","agent_failures","drift_log"]
labels = {"weather":"Temperature","humidity":"Humidity","wind_speed":"Wind Speed","wind_degree":"Wind Direction","precipitation":"Precipitation","rain_probability":"Rain Probability","uv_index":"UV Index","fused_aqi":"Air Quality(AQI)"}

def api_key():
    try:
        return st.secrets["API_KEY_HOPSWORKS"]
    except Exception:
        return None
@st.cache_resource
def feature_store():
    import hopsworks
    fs = hopsworks.login(api_key_value=api_key()).get_feature_store()
    return fs

@st.cache_data(ttl=3600)
def features():
    if api_key():
        df = feature_store().get_feature_group("weather_features",version=2).read()
    elif os.path.exists("cache_weather_featires.pkl"):
        df = pd.read_pickle("cache_weather_featires.pkl")
    else:
        return pd.DataFrame()
    ts = df["timestamp"]
    df["timestamp"] = (pd.to_datetime(ts, unit="ms", utc=True) if pd.api.types.is_numeric_dtype(ts) else pd.to_datetime(ts,utc=True))
    return df.sort_values("timestamp").tail(24*14)

def csv(path):
    return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()

@st.cache_data(ttl=300)
def log_tables(name):
    try:
        fs = feature_store()

        fg = fs.get_feature_group(
            "agent_logs",
            version=1
        )

        df = fg.read()

        if df.empty:
            return pd.DataFrame()

        df = df[df["kind"] == name].copy()

        if df.empty:
            return pd.DataFrame()

        rows = [
            json.loads(item)
            for item in df["data"]
        ]

        return pd.DataFrame(rows)

    except Exception as e:
        st.error(f"Could not load {name}: {e}")
        return pd.DataFrame()

def latest(df):
    return df[df["time"] == df["time"].max()] if len(df) else df

def utc_index(values):
    return pd.DatetimeIndex(pd.to_datetime(values,utc=True)).astype("datetime64[ns,UTC]")
def compass(deg):
    names = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    return names[int((deg % 360 + 22.5) // 45) % 8]
 
 
def page_forecast():
    st.title("24-hour forecast")
    ledger = log_tables("forecast_ledger")
    if ledger.empty:
        st.info("No forecasts yet. The first agent run happens within the hour.")
        return
    run = latest(ledger).set_index("metric")
    st.caption(f"Agent run {str(run['time'].iloc[0])[:16]} UTC  ·  forecast valid for {str(run['target_time'].iloc[0])[:16]} UTC")
    notes = " ".join(run["note"].dropna().astype(str))
    if "old" in notes:
        st.warning("The newest features are older than expected: " + [n for n in notes.split(";") if "old" in n][0].strip())
 
    alerts = latest(log_tables("alerts"))
    active = {} if alerts.empty or alerts["time"].iloc[0] != run["time"].iloc[0] else \
        dict(alerts.drop_duplicates("hazard").set_index("hazard")["level"])
 
    def value(m, nd=0):
        return f"{run.loc[m, 'forecast']:.{nd}f}"
 
    def now(m, nd=0):
        return f"now {run.loc[m, 'current']:.{nd}f}"
 
    cards = [
        ("Air quality (AQI)", value("fused_aqi"), now("fused_aqi"), active.get("air_quality")),
        ("Temperature", value("weather") + " °C", now("weather"), active.get("heat") or active.get("cold")),
        ("Precipitation", value("precipitation", 1) + " mm", f"rain chance {value('rain_probability')}%", active.get("rain")),
        ("Humidity", value("humidity") + " %", now("humidity"), None),
        ("UV index", value("uv_index"), now("uv_index"), active.get("uv")),
        ("Wind", value("wind_speed", 1) + " m/s " + compass(run.loc["wind_degree", "forecast"]),
         f"direction {value('wind_degree')}°", active.get("wind"))]
    for row in (cards[:3], cards[3:]):
        for col, (title, big, small, level) in zip(st.columns(3), row):
            with col:
                st.metric(title, big, small, delta_color="off")
                if level:
                    st.markdown(f"**:blue[{level.upper()}]**")
 
    st.subheader("Recent values and forecasts")
    metric = st.selectbox("Metric", list(labels), format_func=labels.get)
    feats = features()
    if feats.empty:
        st.info("No feature data to draw the chart.")
        return
    actual = feats.set_index(utc_index(feats["timestamp"]))[metric].tail(72).rename("actual")
    fc = ledger[ledger["metric"] == metric].copy()
    fc = fc.drop_duplicates("target_time").set_index(utc_index(fc["target_time"].drop_duplicates()))["forecast"]
    st.line_chart(pd.concat([actual, fc.rename("forecast")], axis=1).sort_index(), color=["#2F6BFF", "#D8CBB3"])
    st.dataframe(run.reset_index()[["metric", "model", "current", "forecast", "note"]], hide_index=True)
 
 
def page_report():
    st.title("Weather report")
    reports = log_tables("reports")
    if reports.empty:
        st.info("No report yet. One is written every morning and after each new alert.")
        return
    reports = reports.sort_values("time", ascending=False).head(7)
    pick = st.selectbox("Report", reports["time"], format_func=lambda t: f"{str(t)[:16]} UTC")
    r = reports[reports["time"] == pick].iloc[0]
    headline, _, body = str(r["report"]).partition("\n")
    st.header(headline)
    st.markdown(body)
    st.caption(f"Written by {'the LLM (' + str(r['llm_model']) + ')' if r['source'] == 'llm' else 'the fixed template'}"
               f"  ·  alerts: {r['alerts'] if pd.notna(r['alerts']) and r['alerts'] else 'none'}")
 
 
def page_agents():
    st.title("Agent activity")
    ledger, alerts, reports, drift = log_tables("forecast_ledger"), log_tables("alerts"), log_tables("reports"), log_tables("drift_log")
    cols = st.columns(4)
    for col, (name, df) in zip(cols, [("Forecast agent", ledger), ("Alert agent", alerts),
                                      ("Report agent", reports), ("Drift agent", drift)]):
        col.metric(name, "no runs yet" if df.empty else "last " + str(df["time"].max())[5:16].replace("T", " "))
 
    st.subheader("Active alerts")
    now = latest(alerts)
    if ledger.empty or now.empty or now["time"].iloc[0] != ledger["time"].max():
        st.success("No active alerts.")
    else:
        for key, rows in now.groupby("key"):
            first = rows.iloc[0]
            with st.expander(f"{key.replace('_', ' ').replace(':', ' - ').upper()}  (value {first['value']})", expanded=True):
                for _, a in rows.iterrows():
                    st.markdown(f"**{a['audience'].capitalize()}**: {a['message']}")
                st.caption(f"Wording: {first['source']}" + (f" ({first['llm_model']})" if first["source"] == "llm" else ""))
 
    st.subheader("Alert history")
    if alerts.empty:
        st.caption("Nothing yet.")
    else:
        hist = alerts.drop_duplicates(["time", "key"])[["time", "key", "level", "value", "source"]]
        st.dataframe(hist.sort_values("time", ascending=False).head(50), hide_index=True)
 
    st.subheader("LLM calls")
    calls = log_tables("agent_calls")
    if calls.empty:
        st.caption("No LLM calls yet.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Calls", len(calls))
        c2.metric("Succeeded", f"{(calls['status'] == 'ok').mean():.0%}")
        c3.metric("Median latency", f"{calls['latency_s'].median():.1f} s")
 
 
def show_images(folder, pattern, label):
    files = sorted(glob.glob(f"{folder}/{pattern}"))
    if not files:
        st.info(f"No {label} images yet (looked in {folder}).")
        return
    pick = st.selectbox(label, files, format_func=lambda p: os.path.basename(p).rsplit(".", 1)[0].replace("_", " "))
    st.image(pick)
 
 
def page_explain():
    st.title("Explain: EDA and model explanations")
    eda, shap_tab, lime_tab = st.tabs(["EDA", "SHAP", "LIME"])
    with eda:
        show_images("eda", "*.png", "EDA plot")
        summary = csv("eda/summary.csv")
        if len(summary):
            st.dataframe(summary, hide_index=True)
    with shap_tab:
        st.caption("What moves the 24-hour forecast away from the current value (Random Forest).")
        show_images(explain, "shap_*.png", "SHAP plot")
        importance = csv(f"{explain}/shap_importance.csv")
        if len(importance):
            with st.expander("Top features per metric"):
                st.dataframe(importance, hide_index=True)
    with lime_tab:
        st.caption("Why the newest forecast looks the way it does.")
        show_images(explain, "lime_*.png", "LIME plot")
    notes = f"{explain}/explain_notes.md"
    if os.path.exists(notes):
        with st.expander("Notes"):
            st.markdown(open(notes, encoding="utf-8").read())
 
 
def page_drift():
    st.title("Drift and failures")
    drift = log_tables("drift_log")
    st.subheader("Drift events")
    if drift.empty:
        st.info("No drift check yet. It runs once a day.")
    else:
        flagged = drift[drift["drifted"].astype(str) == "True"].sort_values("time", ascending=False)
        st.dataframe(flagged[["time", "metric", "drift_type", "score", "threshold", "action"]].head(50)
                     if len(flagged) else pd.DataFrame({"": ["No drift events so far."]}), hide_index=True)
        st.subheader("Latest scores")
        newest = latest(drift)
        st.caption(f"Check of {str(newest['time'].iloc[0])[:16]} UTC. Data drift: PSI, threshold 0.25. "
                   f"Model drift: recent error divided by validation error, threshold 1.5.")
        left, right = st.columns(2)
        for col, kind in zip((left, right), ("data", "model")):
            part = newest[newest["drift_type"] == kind]
            col.markdown(f"**{kind.capitalize()} drift**")
            if part.empty:
                col.caption("Not enough data yet.")
            else:
                col.bar_chart(part.set_index("metric")["score"], color="#2F6BFF")
 
    st.subheader("Failed agent calls")
    fails = log_tables("agent_failures")
    st.metric("Failures logged", len(fails))
    if len(fails):
        st.dataframe(fails.sort_values("time", ascending=False).head(50), hide_index=True)
    else:
        st.caption("No failed calls so far.")
 
 
def page_models():
    st.title("Models")
    best = csv(f"{results}/best_models.csv")
    if best.empty:
        st.info("No model results yet.")
        return
    st.caption("Best model per metric on the validation window. The baseline is the value from 24 hours ago.")
    st.dataframe(best[["feature", "model", "rmse", "mae", "beats_naive"]], hide_index=True)
    allm = csv(f"{results}/model_results_all.csv")
    if len(allm):
        with st.expander("All models"):
            st.dataframe(allm, hide_index=True)
 
 
# ---- sidebar navigation ------------------------------------------------------------------------
PAGES = {"Forecast": page_forecast, "Weather report": page_report, "Agent activity": page_agents,
         "Explain": page_explain, "Drift and failures": page_drift, "Models": page_models}
 
st.sidebar.title("🌤️ AgentWeather")
st.sidebar.caption("Karachi · forecasts 24 hours ahead")
page = st.sidebar.radio("Pages", list(PAGES), label_visibility="collapsed")
if st.sidebar.button("Refresh data"):
    st.cache_data.clear()
st.sidebar.caption("Data refreshes every hour.")
PAGES[page]()