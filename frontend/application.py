import glob
import json
import os
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="AgentWeather", layout="wide")

RESULTS = "data/results"
EXPLAIN = f"{RESULTS}/explain"
LOG_TABLES = ["forecast_ledger", "alerts", "reports", "agent_calls", "agent_failures", "drift_log", "explanations",
              "shap_daily", "lime_daily", "registry_events"]
UNITS = {"weather": " °C", "humidity": " %", "wind_speed": " m/s", "wind_degree": "°", "precipitation": " mm",
         "rain_probability": " %", "uv_index": " points", "fused_aqi": " points"}
NAMES = {"weather": "Temperature", "humidity": "Humidity", "wind_speed": "Wind speed", "wind_degree": "Wind direction",
         "precipitation": "Rain amount", "rain_probability": "Chance of rain", "uv_index": "UV index",
         "fused_aqi": "Air quality (AQI)"}
HAZARDS = {"air_quality": "Air quality", "uv": "UV", "heat": "Heat", "cold": "Cold", "wind": "Wind", "rain": "Rain"}
LEVELS = {"advisory": "Be aware", "warning": "Warning", "severe": "Severe warning"}
AUDIENCES = {"general public": "General public",
             "sensitive groups": "Sensitive groups (children, older adults, people with health conditions)",
             "outdoor workers": "Outdoor workers"}
MODELS = {"ridge": "Ridge regression", "random_forest": "Random forest", "sarimax": "SARIMAX (time series)",
          "lstm": "LSTM (neural network)", "naive": "Same as the value 24 hours ago"}
def api_key():
    try:
        key = st.secrets["API_KEY_HOPSWORKS"]
        if key:
            return str(key)
    except Exception:
        pass
    return os.getenv("API_KEY_HOPSWORKS") or None


@st.cache_resource
def feature_store():
    import hopsworks
    return hopsworks.login(api_key_value=api_key()).get_feature_store()


@st.cache_data(ttl=3600)
def load_logs():
    """({table: DataFrame}, error text or None)"""
    empty = {t: pd.DataFrame() for t in LOG_TABLES}
    try:
        raw = feature_store().get_feature_group("agent_logs", version=1).read().sort_values("time")
    except Exception as e:
        return empty, str(e)[:200]
    return {t: pd.DataFrame([json.loads(x) for x in raw[raw["kind"] == t]["data"]]) for t in LOG_TABLES}, None


def logs(table):
    return load_logs()[0].get(table, pd.DataFrame())


@st.cache_data(ttl=3600)
def features_all():
    try:
        df = feature_store().get_feature_group("weather_features", version=2).read()
    except Exception:
        return pd.DataFrame()
    ts = df["timestamp"]
    df["timestamp"] = (pd.to_datetime(ts, unit="ms", utc=True) if pd.api.types.is_numeric_dtype(ts)
                       else pd.to_datetime(ts, utc=True))
    return df.sort_values("timestamp").reset_index(drop=True)


def features():
    return features_all().tail(24 * 14)


def csv(path):
    return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
def karachi(ts):
    return pd.Timestamp(ts).tz_convert("UTC").tz_localize(None) + pd.Timedelta(hours=5)     # Pakistan has no DST


def when(ts):
    return karachi(ts).strftime("%a %d %b, %I:%M %p").replace(" 0", " ")


def ago(ts):
    hours = (pd.Timestamp.now(tz="UTC") - pd.Timestamp(ts).tz_convert("UTC")).total_seconds() / 3600
    if hours < 1.5:
        return "about an hour ago" if hours >= 0.75 else "just now"
    if hours < 48:
        return f"{hours:.0f} hours ago"
    return f"{hours / 24:.0f} days ago"


def newest(df):
    return df[df["time"] == df["time"].max()] if len(df) else df


def kind_label(d, labels):
    return d.map(lambda k: labels.get(k, str(k).replace("_", " ").capitalize()))


def direction(deg):
    names = ["north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west"]
    return names[int((deg % 360 + 22.5) // 45) % 8]


def aqi_word(v):
    for limit, word in [(51, "good"), (101, "moderate"), (151, "unhealthy for sensitive groups"),
                        (201, "unhealthy"), (301, "very unhealthy")]:
        if v < limit:
            return word
    return "hazardous"


def uv_word(v):
    for limit, word in [(3, "low"), (6, "moderate"), (8, "high"), (11, "very high")]:
        if v < limit:
            return word
    return "extreme"


def reason(error):
    e = str(error).lower()
    for text, plain in [("overload", "The AI service was busy"), ("503", "The AI service was busy"),
                        ("429", "Too many requests to the AI service"), ("rate", "Too many requests to the AI service"),
                        ("timeout", "The AI service took too long"), ("bad output", "The AI answer was not usable, standard text was used"),
                        ("crashed", "One step failed and was skipped"), ("groq_key", "The AI service is not set up"),
                        ("empty", "The AI service returned nothing")]:
        if text in e:
            return plain
    return str(error)[:80]


STEPS = {"alert": "Alert wording", "report": "Weather report"}
def page_forecast():
    st.title("The next 24 hours in Karachi")
    ledger = logs("forecast_ledger")
    if ledger.empty:
        st.info("No forecast yet. The first one appears within the hour.")
        return
    run = newest(ledger).set_index("metric")
    st.caption(f"Updated {ago(run['time'].iloc[0])} ({when(run['time'].iloc[0])}) · forecast for {when(run['target_time'].iloc[0])}, Karachi time")
    if (pd.Timestamp.now(tz="UTC") - pd.Timestamp(run["time"].iloc[0])).total_seconds() > 3 * 3600:
        st.warning("This forecast has not been updated for a few hours. Updates may be delayed.")
    elif "old" in " ".join(run["note"].dropna().astype(str)):
        st.warning("The weather data behind this forecast is a few hours old. Updates may be delayed.")

    alerts = newest(logs("alerts"))
    active = {} if alerts.empty or alerts["time"].iloc[0] != run["time"].iloc[0] else \
        dict(alerts.drop_duplicates("hazard").set_index("hazard")["level"])

    def f(m, nd=0):
        return f"{run.loc[m, 'forecast']:.{nd}f}"

    def now(m, nd=0):
        return f"{run.loc[m, 'current']:.{nd}f}"

    aqi, uv = run.loc["fused_aqi", "forecast"], run.loc["uv_index", "forecast"]
    cards = [("Air quality (AQI)", f("fused_aqi"), f"{aqi_word(aqi).capitalize()} · now {now('fused_aqi')}", active.get("air_quality")),
             ("Temperature", f("weather") + " °C", f"Now {now('weather')} °C", active.get("heat") or active.get("cold")),
             ("Rain", f("precipitation", 1) + " mm", f"{f('rain_probability')}% chance of rain", active.get("rain")),
             ("Humidity", f("humidity") + " %", f"Now {now('humidity')} %", None),
             ("UV index", f("uv_index"), f"{uv_word(uv).capitalize()} · now {now('uv_index')}", active.get("uv")),
             ("Wind", f("wind_speed", 1) + " m/s", f"From the {direction(run.loc['wind_degree', 'forecast'])} · now {now('wind_speed', 1)} m/s", active.get("wind"))]
    for row in (cards[:3], cards[3:]):
        for col, (title, big, small, level) in zip(st.columns(3), row):
            with col:
                st.metric(title, big)
                st.caption(small)
                if level:
                    st.markdown(f"**{LEVELS.get(level, level)}**")

    st.subheader("Last 3 days and the forecast")
    metric = st.selectbox("Show", list(NAMES), format_func=NAMES.get)
    feats = features()
    if feats.empty or metric not in feats.columns:
        st.info("The chart is not available right now.")
    else:
        past = feats.set_index(pd.DatetimeIndex(feats["timestamp"].map(karachi)))[metric].tail(72).rename("Measured")
        fc = ledger[ledger["metric"] == metric].drop_duplicates("target_time")
        ahead = pd.Series(fc["forecast"].to_numpy(), index=pd.DatetimeIndex(fc["target_time"].map(karachi)), name="Forecast")
        st.line_chart(pd.concat([past, ahead], axis=1).sort_index(), color=["#2F6BFF", "#D8CBB3"])
    with st.expander("Why does the forecast look like this?"):
        show_explanations(run["time"].iloc[0])
    with st.expander("How this forecast was made"):
        table = run.reset_index()
        st.dataframe(pd.DataFrame({"Measure": table["metric"].map(NAMES), "Now": table["current"].round(1),
                                   "Forecast": table["forecast"].round(1),
                                   "Method": table["model"].map(lambda m: "Backup: same as now" if m == "naive" else MODELS.get(m, m))}),
                     hide_index=True)


def show_explanations(run_time=None):
    """The reasons behind the newest forecast, one short paragraph per measure."""
    why = logs("explanations")
    if why.empty:
        st.caption("The explanations appear after the next update.")
        return
    why = why[why["time"] == (run_time or why["time"].max())].set_index("metric")
    for m in NAMES:
        if m in why.index:
            st.markdown(f"- {why.loc[m, 'text']}")


def summary_text(run):
    f = run["forecast"]
    rain = "Rain is unlikely." if f["rain_probability"] < 30 else f"Rain is possible ({f['rain_probability']:.0f}% chance)."
    return (f"In the next 24 hours expect about {f['weather']:.0f} °C with humidity near {f['humidity']:.0f}%. "
            f"Winds from the {direction(f['wind_degree'])} at {f['wind_speed']:.1f} m/s. {rain} "
            f"The UV index is {uv_word(f['uv_index'])} ({f['uv_index']:.0f}) and air quality is {aqi_word(f['fused_aqi'])} (AQI {f['fused_aqi']:.0f}).")


def page_report():
    st.title("Weather report")
    reports = logs("reports")
    if reports.empty:
        st.info("The daily report has not been written yet. It is written every morning and after each new alert.")
        ledger = logs("forecast_ledger")
        if len(ledger):
            st.subheader("Latest forecast in short")
            st.write(summary_text(newest(ledger).set_index("metric")))
        return
    reports = reports.sort_values("time", ascending=False).head(7)
    pick = st.selectbox("Report", reports["time"], format_func=when)
    r = reports[reports["time"] == pick].iloc[0]
    headline, _, body = str(r["report"]).partition("\n")
    st.header(headline)
    st.markdown(body)
    by = "an AI assistant" if r.get("source") == "llm" else "a standard template"
    st.caption(f"Written by {by} · {when(r['time'])}")


def page_agents():
    st.title("Alerts and activity")
    ledger, alerts, reports, drift = logs("forecast_ledger"), logs("alerts"), logs("reports"), logs("drift_log")
    for col, (name, df) in zip(st.columns(4), [("Forecasts", ledger), ("Alerts", alerts),
                                               ("Reports", reports), ("Change monitoring", drift)]):
        col.metric(name, "Not yet" if df.empty else ago(df["time"].max()))
        col.caption("last update" if len(df) else "")

    st.subheader("Active alerts")
    now = newest(alerts)
    if ledger.empty or now.empty or now["time"].iloc[0] != ledger["time"].max():
        st.success("No active alerts right now.")
    else:
        for key, rows in now.groupby("key"):
            first = rows.iloc[0]
            with st.expander(f"{LEVELS.get(first['level'], first['level'])}: {HAZARDS.get(first['hazard'], first['hazard'])}", expanded=True):
                for _, a in rows.iterrows():
                    st.markdown(f"**{AUDIENCES.get(a['audience'], a['audience'])}:** {a['message']}")
                st.caption("Written by an AI assistant" if first["source"] == "llm" else "Standard text")

    st.subheader("Earlier alerts")
    if alerts.empty:
        st.caption("Nothing yet.")
    else:
        hist = alerts.drop_duplicates(["time", "key"]).sort_values("time", ascending=False).head(20)
        st.dataframe(pd.DataFrame({"When": hist["time"].map(when), "Alert": kind_label(hist["hazard"], HAZARDS),
                                   "Level": hist["level"].map(lambda l: LEVELS.get(l, l))}), hide_index=True)

    st.subheader("AI assistant requests")
    calls = logs("agent_calls")
    if calls.empty:
        st.caption("None yet.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Requests", len(calls))
        c2.metric("Worked", f"{(calls['status'] == 'ok').mean():.0%}")
        c3.metric("Average time", f"{calls['latency_s'].mean():.1f} s")


def show_images(folder, pattern, label):
    files = sorted(glob.glob(f"{folder}/{pattern}"))
    if not files:
        st.info(f"No {label} yet.")
        return

    def nice(path):
        stem = os.path.basename(path).rsplit(".", 1)[0]
        for prefix in ("shap_", "lime_"):
            stem = stem.removeprefix(prefix)
        return NAMES.get(stem, stem.replace("_", " ").capitalize())

    st.image(st.selectbox(label, files, format_func=nice))


def eda_live():
    df = features_all()
    if df.empty:
        st.info("No data to explore yet.")
        return
    local = pd.DatetimeIndex(df["timestamp"].map(karachi))
    st.caption(f"{len(df):,} hourly records from {local.min():%d %b %Y} to {local.max():%d %b %Y} (Karachi time). "
               "These charts update by themselves as new hours arrive.")
    metric = st.selectbox("Measure", list(NAMES), format_func=NAMES.get, key="eda_metric")
    series = pd.Series(df[metric].to_numpy(float), index=local)
    view = st.radio("View", ["Over time", "Typical day", "How often values occur", "What moves together"],
                    horizontal=True, key="eda_view")
    if view == "Over time":
        st.line_chart(series.rename(NAMES[metric]), color="#2F6BFF")
    elif view == "Typical day":
        day = series.groupby(series.index.hour).mean()
        day.index = [f"{h:02d}:00" for h in day.index]
        st.bar_chart(day.rename(f"Average {NAMES[metric].lower()}"), color="#2F6BFF")
        st.caption("Average value for each hour of the day (Karachi time).")
    elif view == "How often values occur":
        counts, edges = np.histogram(series.dropna(), bins=20)
        st.bar_chart(pd.Series(counts, index=[f"{(edges[i] + edges[i + 1]) / 2:.1f}" for i in range(len(counts))],
                               name="Hours"), color="#2F6BFF")
        st.caption("How many hours had a value in each range.")
    else:
        corr = df[list(NAMES)].corr()[metric].drop(metric)
        corr.index = [NAMES[i] for i in corr.index]
        st.bar_chart(corr.rename("Moves together"), color="#2F6BFF", horizontal=True)
        st.caption(f"Bars to the right: goes up when {NAMES[metric].lower()} goes up. Bars to the left: goes the other way.")
    with st.expander("Summary of all measures"):
        stats = df[list(NAMES)].describe().T
        st.dataframe(pd.DataFrame({"Measure": [NAMES[m] for m in stats.index], "Lowest": stats["min"].round(1).to_numpy(),
                                   "Average": stats["mean"].round(1).to_numpy(), "Highest": stats["max"].round(1).to_numpy()}),
                     hide_index=True)
    with st.expander("How complete is the data?"):
        hours = int((df["timestamp"].max() - df["timestamp"].min()) / pd.Timedelta(hours=1)) + 1
        c1, c2, c3 = st.columns(3)
        c1.metric("Hours with data", f"{df['timestamp'].nunique():,}")
        c2.metric("Hours missing", f"{max(hours - df['timestamp'].nunique(), 0):,}")
        if "is_missing" in df.columns:
            c3.metric("Filled in by estimate", f"{df['is_missing'].astype(bool).mean():.0%}")


def daily_table(kind):
    rows = logs(kind)
    return rows[rows["time"] == rows["time"].max()] if len(rows) else rows


def shap_live():
    rows = daily_table("shap_daily")
    if rows.empty:
        st.info("The first daily explanation appears after the next training run.")
        return
    st.caption(f"Calculated {ago(rows['time'].iloc[0])} on the newest week of data (up to {when(rows['data_until'].iloc[0])}). "
               "A longer bar means that input matters more to the forecast.")
    metric = st.selectbox("Measure", [m for m in NAMES if m in set(rows["metric"])], format_func=NAMES.get, key="shap_metric")
    part = rows[rows["metric"] == metric].sort_values("rank")
    top = [f"{r['label']} ({r['share']:.0%})" for _, r in part.head(3).iterrows()]
    st.write(f"The {NAMES[metric].lower()} forecast relies mostly on " + ", ".join(top[:-1]) + (" and " if len(top) > 1 else "") + top[-1] + ".")
    st.dataframe(pd.DataFrame({"Input": part["label"], "Influence (%)": (part["share"] * 100).round(0)}), hide_index=True,
                 column_config={"Influence (%)": st.column_config.ProgressColumn("Influence", format="%.0f%%", min_value=0, max_value=100)})
    st.caption("Explained with the random forest model. SHAP is a standard way to measure how much each input matters.")


def lime_live():
    rows = daily_table("lime_daily")
    if rows.empty:
        st.info("The first daily explanation appears after the next training run.")
        return
    st.caption(f"Calculated {ago(rows['time'].iloc[0])} for the newest forecast (data up to {when(rows['data_until'].iloc[0])}).")
    metric = st.selectbox("Measure", [m for m in NAMES if m in set(rows["metric"])], format_func=NAMES.get, key="lime_metric")
    part = rows[rows["metric"] == metric].sort_values("rank")
    unit = UNITS[metric]
    st.write(f"{NAMES[metric]}: now {part['current'].iloc[0]:.1f}{unit}, forecast {part['forecast'].iloc[0]:.1f}{unit}. "
             "These inputs pushed the forecast away from the current value:")
    st.dataframe(pd.DataFrame({"Input": part["label"],"Effect": part["weight"].map(lambda w: f"{'▲ raises' if w > 0 else '▼ lowers'} it by {abs(w):.1f}{unit}")}),hide_index=True)
    st.caption("LIME explains one forecast by nudging the inputs and watching how the answer changes.")


def page_explain():
    st.title("How the forecasts work")
    st.write("Everything on this page is recalculated from the newest data, so it changes as new hours arrive.")
    st.subheader("Why today's forecast looks like this")
    st.caption("Updated every hour: each reason shows how much it moves the forecast.")
    show_explanations()
    eda, shap_tab, lime_tab, static = st.tabs(["Data exploration", "What matters most (SHAP)","Why the latest forecast (LIME)", "Original charts"])
    with eda:
        eda_live()
    with shap_tab:
        shap_live()
    with lime_tab:
        lime_live()
    with static:
        st.caption("Charts made once, on past data, when the models were first studied.")
        show_images("eda", "*.png", "Chart")
        show_images(EXPLAIN, "shap_*.png", "Explanation")


def change_level(score, high, low):
    return "High" if score >= high else ("Medium" if score >= low else "Low")
def page_drift():
    st.title("Monitoring")
    drift = logs("drift_log")
    st.subheader("Has the weather changed from what the models learned?")
    if drift.empty:
        st.info("The first check has not run yet. It runs once a day.")
    else:
        last = newest(drift)
        st.caption(f"Checked {ago(last['time'].iloc[0])}. The models are retrained every day, so a high level is normal when the season changes.")
        data = last[last["drift_type"] == "data"]
        model = last[last["drift_type"] == "model"]
        left, right = st.columns(2)
        with left:
            st.markdown("**Weather compared with training**")
            st.dataframe(pd.DataFrame({"Measure": data["metric"].map(NAMES), "Change": data["score"].map(lambda s: change_level(s, 0.25, 0.1))})
                         if len(data) else pd.DataFrame({"": ["Not enough data yet."]}), hide_index=True)
        with right:
            st.markdown("**Are recent forecasts as accurate as expected?**")
            st.dataframe(pd.DataFrame({"Measure": model["metric"].map(NAMES),
                                       "Accuracy": model["score"].map(lambda s: "🔴 Worse than expected" if s >= 1.5 else "🟢 As expected")})
                         if len(model) else pd.DataFrame({"": ["Needs a day of forecasts first."]}), hide_index=True)
        events = drift[drift["drifted"].astype(str) == "True"].sort_values("time", ascending=False).drop_duplicates(["time", "drift_type"]).head(10)
        if len(events):
            with st.expander("Earlier change alerts"):
                def action(a):
                    a = str(a)
                    return ("Extra training started" if "retraining sent" in a else "Extra training could not be started" if "failed" in a
                            else "Handled recently" if "cooldown" in a else "Noted")
                st.dataframe(pd.DataFrame({"When": events["time"].map(when),
                                           "What": events["drift_type"].map(lambda t: "Weather changed" if t == "data" else "Forecasts less accurate"),
                                           "Action": events["action"].map(action)}), hide_index=True)

    st.subheader("Problems with the AI assistant")
    fails = logs("agent_failures")
    st.metric("Problems so far", len(fails))
    if len(fails):
        recent = fails.sort_values("time", ascending=False).head(15)
        st.dataframe(pd.DataFrame({"When": recent["time"].map(when), "Where": kind_label(recent["agent"], STEPS),
                                   "What happened": recent["error"].map(reason)}), hide_index=True)
        st.caption("When the AI assistant fails, the system uses standard text, so alerts and reports still appear.")
        with st.expander("Technical details"):
            st.dataframe(recent, hide_index=True)
    else:
        st.caption("No problems so far.")


def date_span(row, start, end):
    try:
        return f"{pd.Timestamp(row[start]):%d %b} to {pd.Timestamp(row[end]):%d %b %Y}"
    except Exception:
        return "not recorded"


def page_models():
    st.title("Models")
    events = logs("registry_events")
    if len(events):
        live = events[events["name"].astype(str).str.startswith("live_") & (events["is_current"].astype(str) == "True")]
        cur = live.sort_values("time").drop_duplicates("metric", keep="last")
        st.subheader("Models in use")
        st.caption("The hourly forecast uses these. A new model only replaces the one in use if it scores better on recent days it has not seen.")

        def better(r):
            if str(r.get("evaluable")) != "True":
                return "Not measurable"
            return "Yes" if r.get("skill", 0) > 0 else "No"

        st.dataframe(pd.DataFrame({
            "Measure": cur["metric"].map(NAMES), "Model": cur["model"].map(lambda m: MODELS.get(m, m)),
            "Version": cur["version"], "Trained on": [date_span(r, "train_start", "train_end") for _, r in cur.iterrows()],
            "Tested on": [date_span(r, "validation_start", "validation_end") for _, r in cur.iterrows()],
            "Typical error": cur["rmse"].round(2), "Better than the value 24 h earlier?": [better(r) for _, r in cur.iterrows()],
            "Registered": cur["time"].map(when)}), hide_index=True)
    else:
        st.info("The model list appears after the next training run.")

    best = csv(f"{RESULTS}/best_models.csv")
    if best.empty:
        return
    st.subheader("Best model found for each measure")
    st.write("Several model types were tested, including slower ones that the hourly forecast does not run. "
             "The comparison point is simply the value from 24 hours earlier.")

    def beats(v):
        return {"True": "Yes", "False": "No"}.get(str(v), "Not measurable")

    st.dataframe(pd.DataFrame({"Measure": best["feature"].map(NAMES), "Best model": best["model"].map(lambda m: MODELS.get(m, m)),
                               "Typical error": best["rmse"].round(2),
                               "Better than the value 24 h earlier?": best["beats_naive"].map(beats)}), hide_index=True)
    allm = csv(f"{RESULTS}/model_results_all.csv")
    if len(allm):
        with st.expander("All models tested"):
            st.dataframe(allm, hide_index=True)


# ---- sidebar -----------------------------------------------------------------------------------------------
if not api_key():
    st.error("The dashboard is not connected yet (the secret API_KEY_HOPSWORKS is missing).")
    st.stop()
try:
    feature_store()
except Exception as e:
    st.error("The dashboard could not connect to the data store. Please try again in a few minutes.")
    with st.expander("Technical details"):
        st.write(str(e)[:300])
    st.stop()

PAGES = {"Forecast": page_forecast, "Weather report": page_report, "Alerts and activity": page_agents,
         "How it works": page_explain, "Monitoring": page_drift, "Models": page_models}
st.sidebar.title("🌤️ AgentWeather")
st.sidebar.caption("Karachi · forecasts 24 hours ahead")
page = st.sidebar.radio("Pages", list(PAGES), label_visibility="collapsed")
if st.sidebar.button("Refresh data"):
    st.cache_data.clear()
_, error = load_logs()
st.sidebar.caption("Could not load the latest data." if error else "Updates automatically every hour.")
PAGES[page]()