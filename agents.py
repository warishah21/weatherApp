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
from groq import Groq
from train_model import prepare_inputs
import time
import re
import hopsworks
load_dotenv()

METRICS = ["weather", "humidity", "wind_speed", "wind_degree","precipitation", "rain_probability", "uv_index", "fused_aqi"]
REPORT_HOUR = 1
LOGS = "data/logs"
LOG_BACKEND = os.getenv("LOG_BACKEND","local")
LOG_GROUP = "agent_logs"
GROQ_MODELS = ["openai/gpt-oss-20b", "openai/gpt-oss-120b"] 
CACHE = "cache_weather_featires.pkl"
all_Results = "data/results/model_results_all.csv"
best_model = "data/results/best_models.csv"
features_json = "models/classical_features.json"
models_folder = "models"
limits = {"humidity": (0, 100), "rain_probability": (0, 100), "precipitation": (0, None),
          "wind_speed": (0, None), "uv_index": (0, None), "fused_aqi": (0, None)}
modelSupported = {"ridge", "random_forest"} 
USE_CACHE = os.getenv("USE_CACHE") == "1"
MAX_HOURS=3
USE_LLM = os.getenv("USE_LLM", "1") == "1"
AUDIENCES = ["general public", "sensitive groups", "outdoor workers"]
LIVE = LOG_BACKEND == "hopsworks"      
log= logging.getLogger("agents")

_RUN_ID = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d%H%M%S")
_PROJECT = None
LOG_TABLES = ["forecast_ledger","alerts","reports","agent_calls","agent_failures","agent_state","drift_log","explanations"]

def Project():
    global _PROJECT
    if _PROJECT is None:
        _PROJECT = hopsworks.login(api_key_value=os.getenv("API_KEY_HOPSWORKS"))
    return _PROJECT

def _feature_Store():
    return Project().get_feature_store()

def readLog(table):
    if LOG_BACKEND == "hopsworks":
        try:
            fs = _feature_Store()
            fg = fs.get_feature_group(LOG_GROUP,version=1)
            df = fg.read()
        except Exception as e:
            print("Warning: could not read", LOG_GROUP, str(e)[:100])
            return pd.DataFrame()
        df = df[df["kind"]==table]
        df = df.sort_values("time")
        rows =[]
        for i in df["data"]:
            rows.append(json.loads(i))
        return pd.DataFrame(rows)
    file_path = os.path.join(LOGS, table + ".csv")
    if os.path.exists(file_path):
        return pd.read_csv(file_path)
    else:
        return pd.DataFrame()


def clean(v):
    if isinstance(v,float):
        if not np.isfinite(v):
            return None
    return v

def flush_logs(run_time):
    if LOG_BACKEND != "hopsworks":
        return
    rows = []
    for table in LOG_TABLES:
        path = f"{LOGS}/{table}.csv"
        
        if os.path.exists(path):
            try:
                csv_data = pd.read_csv(path)
            except pd.errors.EmptyDataError:      
                continue
            matching_rows = csv_data[csv_data["time"] == run_time]
            records = matching_rows.to_dict("records")
            for record in records:
                cleaned_row = {"kind": table}
                for key, value in record.items():
                    cleaned_row[key] = clean(value)
                rows.append(cleaned_row)

    if len(rows) == 0:
        return

    row_ids = []
    times = []
    kinds = []
    json_data_list = []

    for index, row in enumerate(rows):
        row_ids.append(f"{_RUN_ID}-{index}")
        times.append(row["time"])
        kinds.append(row["kind"])
        
        details = {}
        for key, value in row.items():
            if key != "kind":
                details[key] = value
        json_data_list.append(json.dumps(details, default=str))

    final_df = pd.DataFrame({
        "row_id": row_ids,
        "time": pd.to_datetime(times, utc=True),
        "kind": kinds,
        "data": json_data_list
    })

    for attempt in (1,2):
        try:
            feature_store = _feature_Store()
            feature_group = feature_store.get_or_create_feature_group(
                name=LOG_GROUP,
                version=1,
                primary_key=["row_id"],
                event_time="time",
                time_travel_format="HUDI",
                description="Agent logs: ledger, alerts, reports, LLM calls, failures, state"
            )
            feature_group.insert(final_df, wait=True)
            return 
            
        except Exception as error:
            short_error = str(error)[:200]
            log.warning(f"Saving logs failed (attempt {attempt}/2): {short_error}")
            if attempt == 2:
                backup_path = f"{LOGS}/unsent_{_RUN_ID}.csv"
                final_df.to_csv(backup_path, index=False)
                raise
            time.sleep(30)

def clean_value(v):
  if v is None:
    return None
  if isinstance(v, float) and np.isnan(v):
    return None
  return v

def load_memory():
  empty = {"last_report": None,"alert_keys": [],"last_drift_check": None,"last_retrain_request": None,}
  if LOG_BACKEND == "hopsworks":
    saved = readLog("agent_state")
    if len(saved) > 0:
      last = saved.iloc[-1]

      alerts = last.get("alert_keys", "[]")
      if isinstance(alerts, str):
        alerts = json.loads(alerts)

      return {"last_report": clean_value(last.get("last_report")),"alert_keys": alerts,"last_drift_check": clean_value(last.get("last_drift_check")),"last_retrain_request": clean_value(last.get("last_retrain_request")),}
    return empty

  path = os.path.join(LOGS, "memory.json")
  if os.path.exists(path):
    with open(path, "r") as f:
      data = json.load(f)
      result = empty.copy()
      result.update(data)
      return result
  return empty

def load_feature_store():
    from data_preparation import load_Data      
    return load_Data()

_FULL = None
def loadFull():
    global _FULL
    if _FULL is None:
        df = None
        if not USE_CACHE:
            try:
                df = load_feature_store()
            except Exception as e:
                log.warning("feature store not available (%s), using the cache", e)
        if df is None:
            if not os.path.exists(CACHE):
                raise FileNotFoundError(f"{CACHE} not found: run a training script with USE_CACHE=1 first")
            df = pd.read_pickle(CACHE)
        _FULL = df.sort_values("timestamp").reset_index(drop=True)
    return _FULL

def loadHistory():
    return loadFull().tail(24 * 7).reset_index(drop=True)

       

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
    return None, f"no best model winner {winner})"

def predict(model, row, features):
    y = float(np.ravel(model.predict(row[list(features)]))[0])
    if not np.isfinite(y):
        raise ValueError("not a finite prediction")
    return y

def get_model(metric, best, results):
    if LIVE:
        registered = Project().get_model_registry().get_best_model(f"live_{metric}", "skill", "max")
        folder = registered.download()
        with open(f"{folder}/meta.json", "r") as f:
            kind = json.load(f)["model"]
        with open(f"{folder}/features.json", "r") as f:
            features = json.load(f)
        return joblib.load(f"{folder}/model.joblib"), kind, features, ""
    kind, note = pick_model(metric, best, results)
    if kind is None:
        raise ValueError(note)
    with open(features_json, "r") as f:
        features = json.load(f)
    return joblib.load(f"{models_folder}/{metric}_{kind}.joblib"), kind, features, note

def checkLimit(metric, value, current, history):
    notes = []
    if metric == "wind_degree":
        value = value % 360
    lo, hi = limits.get(metric, (None, None))
    if (lo is not None and value < lo) or (hi is not None and value > hi):
        notes.append(f"clipped from {value:.2f}")
        value = float(np.clip(value, lo, hi))
    standardDeviation = history[metric].std()
    gap = abs((value - current + 180) % 360 - 180) if metric == "wind_degree" else abs(value - current)
    if np.isfinite(standardDeviation) and standardDeviation > 0 and gap > 4 * standardDeviation:
        notes.append(f"far from current ({gap:.2f} > 4 x std {standardDeviation:.2f})")
    return value, "; ".join(notes)

UNITS = {"weather": " °C", "humidity": " %", "wind_speed": " m/s", "wind_degree": "°", "precipitation": " mm",
         "rain_probability": " %", "uv_index": "", "fused_aqi": ""}
LABELS = {"weather": "temperature", "humidity": "humidity", "wind_speed": "wind speed", "wind_degree": "wind direction",
          "precipitation": "rain amount", "rain_probability": "chance of rain", "uv_index": "UV level", "fused_aqi": "air quality"}
DECIMALS = {"wind_speed": 1, "precipitation": 1}
NO_DIRECTION = {"hour", "weekday", "wind_degree", "wind_dir_sin", "wind_dir_cos"}


def plain_feature(name):
    if name in LABELS:
        return LABELS[name], ("time" if name in NO_DIRECTION else "level")
    if name == "hour":
        return "the time of day", "time"
    if name == "weekday":
        return "the day of the week", "time"
    if name in ("wind_dir_sin", "wind_dir_cos"):
        return "the wind direction", "time"
    for suffix, text, kind in [("_avg6", "the average {} of the last 6 hours", "level"),
                               ("_avg24", "the average {} of the last 24 hours", "level"),
                               ("_diff3", "{} over the last 3 hours", "trend")]:
        base = name[:-len(suffix)]
        if name.endswith(suffix) and base in LABELS:
            return text.format(LABELS[base]), kind
    return None


def change_from(metric, value, base):
    return (value - base + 180) % 360 - 180 if metric == "wind_degree" else value - base

def explain_forecast(metric, model, row, features, value, current, prepared):
    unit, nd = UNITS[metric], DECIMALS.get(metric, 0)
    shown = unit or " points"
    typical = prepared[features].median()
    change = change_from(metric, value, current)
    effects = []
    for f in features:
        words = plain_feature(f)
        if words is None:
            continue
        what_if = row[features].copy()
        what_if[f] = typical[f]
        other = predict(model, what_if, features)
        effect = change - change_from(metric, other, float(what_if[metric].iloc[0]))
        effects.append((abs(effect), effect, f, words))
    effects.sort(reverse=True)
    strongest = effects[0][0] if effects else 0
    reasons = []
    for size, effect, f, (words, kind) in effects[:3]:
        if size < 0.05 or size < 0.1 * strongest:
            continue
        v = float(row[f].iloc[0])
        if kind == "level":
            state = f"{words} is {'higher' if v > typical[f] else 'lower'} than usual"
        elif kind == "trend":
            state = f"{words} is {'rising' if v > 0 else 'falling'}"
        else:
            state = words
        reasons.append(f"{state} ({'raises' if effect > 0 else 'lowers'} it by {size:.1f}{shown})")

    text = f"{LABELS[metric][0].upper() + LABELS[metric][1:]} is forecast at {value:.{nd}f}{unit}"
    if abs(change) < 0.5 * 10 ** -nd:
        text += ", about the same as now."
    elif metric == "wind_degree":
        text += f", turning {abs(change):.0f}° {'clockwise' if change > 0 else 'anticlockwise'} from now."
    else:
        text += f", {abs(change):.1f}{shown} {'higher' if change > 0 else 'lower'} than now."
    return text + (" Main reasons: " + "; ".join(reasons) + "." if reasons else " There is no strong single reason.")


def forecast_Agents(s: State):
    history = loadHistory()
    best_df = read_csv_or_empty(best_model, ["feature", "model"])
    best = dict(zip(best_df["feature"], best_df["model"]))
    results = read_csv_or_empty(all_Results, ["feature", "model", "rmse"])  
    loaded = {}
    load_errors = {}
    for m in METRICS:
        try:
            loaded[m] = get_model(m, best, results)
        except Exception as e:
            load_errors[m] = e
            log.warning("%s: could not load model: %s", m, e)

    needed = []
    for _model, _kind, _features, _note in loaded.values():
        for c in _features:
            if c not in needed:
                needed.append(c)

    prepared_df = prepare_inputs(history)
    complete = prepared_df.dropna(subset=needed) if needed else prepared_df
    if complete.empty:
        raise ValueError("no row has all input features")

    row = complete.iloc[[-1]]
    latest = pd.Timestamp(row["timestamp"].iloc[0])
    time_diff = pd.Timestamp(s["time"]) - latest
    age = time_diff.total_seconds() / 3600
    target_time = (latest + pd.Timedelta(hours=24)).isoformat()

    age_note = ""
    if age > MAX_HOURS:
        age_note = f"features are {age:.0f}h old"

    forecast = {}
    rows = []
    explanations = []

    for m in METRICS:
        current = float(row[m].iloc[0])
        note = ""
        try:
            if m not in loaded:
                raise load_errors[m]
            model, kind, m_features, note = loaded[m]
            value = predict(model, row, m_features)
            used = kind
            try:
                explanations.append({"time": s["time"], "metric": m,"text": explain_forecast(m, model, row, m_features, value, current, prepared_df)})
            except Exception as e:                    
                log.warning("%s: could not explain the forecast: %s", m, str(e)[:100])

        except Exception as e:
            log.warning("%s: %s -> using current value", m, e)
            value = current
            used = "naive"
            note = f"fallback: {e}"

        value, check_note = checkLimit(m, value, current, history)
        notes_list = []
        for n in [note, check_note, age_note]:
            if n:
                notes_list.append(n)
        final_note = "; ".join(notes_list)
        forecast[m] = value
        rows.append({
            "time": s["time"],"target_time": target_time,"metric": m,"model": used,"current": current,"forecast": value,"note": final_note,
        })
        log.info("%-17s %-14s now %9.2f -> +24h %9.2f", m, used, current, value)

    os.makedirs(LOGS, exist_ok=True)
    path = os.path.join(LOGS, "forecast_ledger.csv")
    file_exists = os.path.exists(path)
    pd.DataFrame(rows).to_csv(
        path, mode="a", header=not file_exists, index=False
    )
    if explanations:
        path = os.path.join(LOGS, "explanations.csv")
        pd.DataFrame(explanations).to_csv(path, mode="a", header=not os.path.exists(path), index=False)
    return {"forecast": forecast}

def levelFrom(value, steps):
    level = None
    for name, limit in steps:
        if value >= limit:
            level = name
    return level

def checkRules(f):
    found = {}
    def add(hazard,level,metric,detail=""):
        if level:
            found[hazard] = (level,metric,float(f[metric]),detail)
    add("air_quality", levelFrom(f["fused_aqi"], [("advisory", 101), ("warning", 151), ("severe", 201)]),"fused_aqi")
    add("uv", levelFrom(f["uv_index"], [("advisory", 6), ("warning", 8), ("severe", 11)]), "uv_index")
    heat = levelFrom(f["weather"], [("warning", 40), ("severe", 45)])
    if heat is None and f["weather"] >= 32 and f["humidity"] >= 85: 
        heat = "advisory"
    add("heat", heat, "weather")
    add("cold", "advisory" if f["weather"] <= 5 else None, "weather")

    add("wind", levelFrom(f["wind_speed"], [("warning", 10.8), ("severe", 17.2)]), "wind_speed")

    if f["precipitation"] >= 7.6:
        add("rain", "warning", "precipitation", f"Heavy rain (about {f['precipitation']:.1f} mm)")
    elif f["rain_probability"] >= 70:
        add("rain", "advisory", "rain_probability", f"A high chance of rain ({f['rain_probability']:.0f}%)")
    return found

MESSAGES = {
    "air_quality": {
        "general public": "Air quality is forecast to reach a {level} level (AQI about {value:.0f}). "
                          "Stay indoors where possible and keep windows closed.",
        "sensitive groups": "People with heart or breathing conditions and people with allergies should "
                            "stay indoors and keep their medication close (AQI about {value:.0f}).",
        "outdoor workers": "Avoid heavy outdoor work, take breaks indoors and wear a mask "
                           "(AQI about {value:.0f})."},
    "uv": {
        "general public": "The UV index is forecast at {value:.0f} ({level}). Apply sunscreen and "
                          "avoid direct sun around midday.",
        "sensitive groups": "Children, fair-skinned people and anyone taking photosensitising medicine "
                            "should stay out of the sun around midday.",
        "outdoor workers": "Plan outdoor work away from midday, wear covering clothes and reapply "
                           "sunscreen every two hours."},
    "heat": {
        "general public": "Hot weather is forecast ({level}, about {value:.0f} C). Drink water often "
                          "and avoid going outside during the hottest hours.",
        "sensitive groups": "Older adults, young children and people with chronic illness are at higher "
                            "risk from heat. Stay cool and check on neighbours.",
        "outdoor workers": "Take regular breaks in the shade, drink water every 15 to 20 minutes and "
                           "reduce heavy work in the afternoon."},
    "cold": {
        "general public": "Cold weather is forecast (about {value:.0f} C). Dress in warm layers.",
        "sensitive groups": "Older adults and people with heart or breathing problems should limit "
                            "time outside and keep warm.",
        "outdoor workers": "Wear warm clothing and take regular breaks to warm up."},
    "wind": {
        "general public": "Strong winds are forecast ({level}, about {value:.1f} m/s). Secure loose "
                          "objects and take care when driving.",
        "sensitive groups": "Strong winds can stir up dust. People with breathing problems should "
                            "limit time outside.",
        "outdoor workers": "Avoid work at height and with cranes or scaffolding, and secure materials "
                           "and equipment."},
    "rain": {
        "general public": "{detail} is forecast ({level}). Take an umbrella and allow extra travel time.",
        "sensitive groups": "Wet and slippery conditions raise the risk of falls. Older adults should "
                            "avoid unnecessary trips.",
        "outdoor workers": "Protect equipment, watch for slippery surfaces and reconsider work on roofs "
                           "or near water."},
}


def callLLM(agent, prompt, run_time):
    key = os.getenv("GROQ_KEY")
    if not key:
        os.makedirs(LOGS, exist_ok=True)
        path = f"{LOGS}/agent_failures.csv"
        rows = [{"time": run_time, "agent": agent, "model": "-", "error": "GROQ_KEY not set"}]
        pd.DataFrame(rows).to_csv(path, mode="a", header=not os.path.exists(path), index=False)
        return None, None
    
    client = Groq(api_key=key, timeout=20, max_retries=1)
    for model in GROQ_MODELS:
        start = time.time()
        text, error = "", ""
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                max_completion_tokens=1500,
                temperature=0.3,
                reasoning_effort="low")
            choice = response.choices[0]
            text = (choice.message.content or "").strip()
            if not text:
                raise ValueError(f"empty response (finish_reason={choice.finish_reason})")
        except Exception as e:
            error = str(e)[:300]
        os.makedirs(LOGS, exist_ok=True)
        path = f"{LOGS}/agent_calls.csv"
        pd.DataFrame([{"time": run_time, "agent": agent, "model": model, "prompt": prompt,"response": text, "latency_s": round(time.time() - start, 2),"status": "failed" if error else "ok", "error": error}]).to_csv(path, mode="a", header=not os.path.exists(path), index=False)
        if error:
            os.makedirs(LOGS, exist_ok=True)
            path = f"{LOGS}/agent_failures.csv"
            pd.DataFrame([{"time": run_time, "agent": agent, "model": model, "error": error}]).to_csv(path, mode="a", header=not os.path.exists(path), index=False)
            continue
        return text, model
    return None, None



def parse_messages(text):
    start = text.find("{")
    end = text.rfind("}") + 1
    data = json.loads(text[start:end])
    if set(data.keys()) != set(AUDIENCES):
        raise ValueError("Wrong audience keys: " + str(sorted(data.keys())))

    out = {}
    for key, value in data.items():
        out[key] = str(value).strip()
    for message in out.values():
        if len(message) < 20 or len(message) > 400:
            raise ValueError("A message is of invalid length")
    return out




def LLM_messgges(run_time, hazard, level, value, fixed):
    prompt = (
        f"Hazard: {hazard}, level: {level}, forecast value: {value:.1f}, valid in 24 hours.\n"
        "Rewrite the three alert messages below in clear, friendly language. Keep every number and "
        "every piece of advice the same, add no new advice, and use at most two sentences each.\n"
        'Return only JSON with exactly these keys: "general public", "sensitive groups", '
        '"outdoor workers".\n\n' + json.dumps(fixed, indent=1)
    )

    text, model = callLLM("alert", prompt, run_time)
    if text is None:
        return None, None

    try:
        return parse_messages(text), model
    except Exception as e:
        os.makedirs(LOGS, exist_ok=True)
        path = f"{LOGS}/agent_failures.csv"

        rows = [{
            "time": run_time,
            "agent": "alert",
            "model": model or "",
            "error": str(e)[:300]
        }]
        pd.DataFrame(rows).to_csv(path,mode="a",header=not os.path.exists(path),index=False)
        return None, None



def alertAgents(s: State):
    alerts, rows = [], []
    for hazard, (level, metric, value, detail) in checkRules(s["forecast"]).items():
        key = f"{hazard}:{level}"
        fixed = {who: text.format(level=level, value=value, detail=detail)
                 for who, text in MESSAGES[hazard].items()}
        messages, model = LLM_messgges(s["time"], hazard, level, value, fixed) if USE_LLM else (None, None)
        source = "llm" if messages else "template"
        messages = messages or fixed 
        alerts.append({"key": key, "hazard": hazard, "metric": metric, "level": level,"value": value, "messages": messages})
        rows += [{"time": s["time"], "key": key, "hazard": hazard, "metric": metric, "level": level,"value": round(value, 2), "audience": who, "message": text,"source": source, "llm_model": model or ""}for who, text in messages.items()]
    if rows:                     
        os.makedirs(LOGS, exist_ok=True)
        path = f"{LOGS}/alerts.csv"
        pd.DataFrame(rows).to_csv(path, mode="a", header=not os.path.exists(path), index=False)
    new_alert = any(a["key"] not in s["memory"]["alert_keys"] for a in alerts)
    log.info("alerts: %s | new: %s", [a["key"] for a in alerts] or "none", new_alert)
    return {"alerts": alerts, "new_alert": new_alert}

def formatNumbers(value,decimalplace=0):
    if value is None:
        return "n/a"
    if np.isfinite(value) == False:
        return "n/a"
    return f"{value:.{decimalplace}f}"

def compassDirection(degrees):
    if degrees is None:
        return "n/a"
    if np.isfinite(degrees) == False:
        return "n/a"
    angleLimit = degrees % 360
    if angleLimit >= 337.5 or angleLimit < 22.5:
        return "north"
    elif angleLimit < 67.5:
        return "north-east"
    elif angleLimit < 112.5:
        return "east"
    elif angleLimit < 157.5:
        return "south-east"
    elif angleLimit < 202.5:
        return "south"
    elif angleLimit < 247.5:
        return "south-west"
    elif angleLimit < 292.5:
        return "west"
    else:
        return "north-west"

def get_weather_label(metric_type, value):
    if metric_type == "aqi":
        if value < 51:
            return "good"
        elif value < 101:
            return "moderate"
        elif value < 151:
            return "unhealthy for sensitive groups"
        elif value < 201:
            return "unhealthy"
        elif value < 301:
            return "very unhealthy"
        else:
            return "hazardous"

    elif metric_type == "uv":
        if value < 3:
            return "low"
        elif value < 6:
            return "moderate"
        elif value < 8:
            return "high"
        elif value < 11:
            return "very high"
        else:
            return "extreme"

    return "unknown"

severity = {"severe":3,"warning":2,"advisory":1}
def format_hazard_name(hazard):
    if hazard == "uv":
        return "UV"
    clean_name = hazard.replace("_", " ")
    return clean_name

def get_alert_priority(alert):
    level_name = alert["level"]
    priority_number = severity[level_name]
    return priority_number

def sort_alerts_by_severity(alerts):
    sorted_list = sorted(alerts, key=get_alert_priority, reverse=True)
    return sorted_list

def buildWeatherReport(run_time,forecast,alerts):
    shortTime = run_time[:16]
    format_time= shortTime.replace("T"," ")
    temperatureText = formatNumbers(forecast["weather"])
    humidityText = formatNumbers(forecast["humidity"])
    windSpeedText = formatNumbers(forecast["wind_speed"],1)
    windDirectionText = compassDirection(forecast["wind_degree"])
    rainAmountT_ext = formatNumbers(forecast["precipitation"],1)
    rainChanceText = formatNumbers(forecast["rain_probability"])
    uvNumberText = formatNumbers(forecast["uv_index"])
    uvWordText = get_weather_label("uv", forecast["uv_index"])
    aqiNumberText = formatNumbers(forecast["fused_aqi"])
    aqiWordText = get_weather_label("aqi", forecast["fused_aqi"])

    report_lines = []
    report_lines.append(f"Issued: {format_time} UTC, valid for the next 24 hours")
    report_lines.append(f"Temperature: {temperatureText} C")
    report_lines.append(f"Humidity: {humidityText} %")
    report_lines.append(f"Wind: {windSpeedText} m/s from the {windDirectionText}")
    report_lines.append(f"Rain: {rainAmountT_ext} mm, chance of rain {rainChanceText} %")
    report_lines.append(f"UV index: {uvNumberText} ({uvWordText})")
    report_lines.append(f"Air quality: AQI {aqiNumberText} ({aqiWordText})")

    if len(alerts) > 0:
        sorted_alerts = sort_alerts_by_severity(alerts)

        for alert in sorted_alerts:
            level = alert["level"]
            hazard_name = format_hazard_name(alert["hazard"])
            message = alert["messages"]["general public"]

            report_lines.append(f"ALERT {level} ({hazard_name}): {message}")
    else:
        report_lines.append("No alerts are active.")
    final_report = "\n".join(report_lines)
    return final_report

def build_template_report(run_time, forecast, alerts):
    if len(alerts) > 0:
        sorted_alerts = sort_alerts_by_severity(alerts)
        most_serious = sorted_alerts[0]
        hazard_name = format_hazard_name(most_serious["hazard"])
        headline = f"KARACHI: {hazard_name} {most_serious['level']} in force"
    else:
        headline = f"KARACHI: no weather alerts for the next 24 hours"

    rain_chance = forecast["rain_probability"]
    if rain_chance is None or not np.isfinite(rain_chance) or rain_chance < 30:
        rain_sentence = "Rain is unlikely."
    else:
        chance_text = formatNumbers(rain_chance)
        amount_text = formatNumbers(forecast["precipitation"], 1)
        rain_sentence = f"Rain is possible, with a {chance_text}% chance and about {amount_text} mm."

    temperatureText = formatNumbers(forecast["weather"])
    humidityText = formatNumbers(forecast["humidity"])
    windSpeedText = formatNumbers(forecast["wind_speed"], 1)
    windDirectionText = compassDirection(forecast["wind_degree"])
    uvNumberText = formatNumbers(forecast["uv_index"])
    uvWordText = get_weather_label("uv", forecast["uv_index"])
    aqiNumberText = formatNumbers(forecast["fused_aqi"])
    aqiWordText = get_weather_label("aqi", forecast["fused_aqi"])

    paragraphs = []

    first_paragraph = (
        f"Over the next 24 hours Karachi can expect temperatures around {temperatureText} C and "
        f"humidity near {humidityText}%. Winds will blow at {windSpeedText} m/s "
        f"from the {windDirectionText}. {rain_sentence}"
    )
    paragraphs.append(first_paragraph)

    second_paragraph = (
        f"The UV index is forecast at {uvNumberText} ({uvWordText}). Air quality is "
        f"expected at AQI {aqiNumberText}, which is {aqiWordText}."
    )
    paragraphs.append(second_paragraph)
    if len(alerts) > 0:
        alert_sentences = []
        for alert in sort_alerts_by_severity(alerts):
            raw_hazard = format_hazard_name(alert["hazard"])
            capitalized_hazard = raw_hazard[0].upper() + raw_hazard[1:]
            message = alert["messages"]["general public"]
            alert_sentences.append(f"{capitalized_hazard} {alert['level']}: {message}")

        third_paragraph = "Active alerts: " + " ".join(alert_sentences)
        paragraphs.append(third_paragraph)
    full_report = headline + "\n\n" + "\n\n".join(paragraphs)
    return full_report


def check_numbers_are_valid(report_text, facts_text):
    allowed_numbers = set(re.findall(r"\d+(?:\.\d+)?", facts_text))
    report_numbers = re.findall(r"\d+(?:\.\d+)?", report_text)

    for num_str in report_numbers:
        is_large_or_decimal = float(num_str) >= 10 or "." in num_str
        if is_large_or_decimal and num_str not in allowed_numbers:
            return False

    return True


def generate_llm_report(run_time, facts_text):
    prompt = (
        f"You are a weather reporter. Write a short news-style weather report for Karachi.\n"
        "Use ONLY the facts below. Copy numbers exactly as given and do not invent numbers or events. "
        "If there are alerts, mention the most serious one first.\n"
        "Format: one headline line, then two or three short paragraphs, at most 150 words in total. "
        "Plain text, no markdown.\n\nFACTS\n" + facts_text
    )

    text, model = callLLM("report", prompt, run_time)
    if text is None:
        return None, None
    has_markdown_ticks = "```" in text
    is_valid_length = 80 <= len(text) <= 1500

    if has_markdown_ticks or not is_valid_length:
        os.makedirs(LOGS, exist_ok=True)
        path = f"{LOGS}/agent_failures.csv"
        rows = [{"time": run_time, "agent": "report", "model": model, "error": "bad output: wrong format or length"[:300]}]
        pd.DataFrame(rows).to_csv(path, mode="a", header=not os.path.exists(path), index=False)
        return None, None

    if not check_numbers_are_valid(text, facts_text):
        os.makedirs(LOGS, exist_ok=True)
        path = f"{LOGS}/agent_failures.csv"
        rows = [{"time": run_time, "agent": "report", "model": model, "error": "bad output: contains a number that is not in the facts"[:300]}]
        pd.DataFrame(rows).to_csv(path, mode="a", header=not os.path.exists(path), index=False)
        return None, None
    return text, model


def reportAgent(state: State):
    current_time = state["time"]
    forecast = state["forecast"]
    alerts = state["alerts"]
    text = None
    model = None

    if USE_LLM:
        facts = buildWeatherReport(current_time, forecast, alerts)
        text, model = generate_llm_report(current_time, facts)
    if text is not None:
        source = "llm"
        final_text = text
        used_model = model
    else:
        source = "template"
        final_text = build_template_report(current_time, forecast, alerts)
        used_model = ""
        
    alert_keys = []

    for alert in alerts:
        alert_keys.append(alert["key"])
    alerts_summary = ", ".join(alert_keys)

    os.makedirs(LOGS, exist_ok=True)
    path = f"{LOGS}/reports.csv"
    rows = [{"time": current_time,"report": final_text,"source": source,"llm_model": used_model,"alerts": alerts_summary}]
    pd.DataFrame(rows).to_csv(path, mode="a", header=not os.path.exists(path), index=False)
    log.info("Report (%s)", source)
    return {"report": final_text}

DRIFT_THRESHOLD = 0.25
MODEL_DRIFT_RATIO = 1.5
DATA_DRIFT_METRICS = 3
DRIFT_EVERY_HOURS = 24 
RETRAIN_COOLDOWN_HOURS = 72
LIVE_HOURS = 24 * 7 
MIN_ROWS = 48 
MODEL_MIN_PAIRS = 24 
MIN_VALIDATION_RMSE = 0.01 
TRAIN_WORKFLOW = "model_training.yml"      
TRAIN_BRANCH = "main"
DRIFT_COLUMNS = ["time", "metric", "drift_type", "score", "threshold", "drifted", "action", "detail"]


def psi_edges(metric, reference):
    if metric == "wind_degree":
        edges = np.arange(0, 361, 45, dtype=float)
    else:
        edges = np.unique(np.quantile(reference, np.linspace(0, 1, 11)))
        if len(edges) < 4: 
            low = reference.min()
            edges = np.linspace(low, max(reference.max(), low + 1), 6)
    edges = edges.astype(float)
    edges[0], edges[-1] = -np.inf, np.inf 
    return edges


def psi(reference, live, edges):
    def share(x):
        counts = np.bincount(np.digitize(x, edges[1:-1]), minlength=len(edges) - 1)
        return np.clip(counts / len(x), 1e-4, None)
    ref, cur = share(reference), share(live)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def data_drift(df):
    from data_preparation import add_targets, split_data 
    train, _, _ = split_data(add_targets(df))
    live = df.tail(LIVE_HOURS)
    scores = {}
    for m in METRICS:
        ref, cur = train[m].dropna().to_numpy(float), live[m].dropna().to_numpy(float)
        if len(ref) >= MIN_ROWS and len(cur) >= MIN_ROWS:
            scores[m] = (psi(ref, cur, psi_edges(m, ref)), len(ref), len(cur))
    return scores


def validation_rmse(metric, model):
    if LIVE:
        try:
            best = Project().get_model_registry().get_best_model(f"live_{metric}", "skill", "max")
            return float(best.training_metrics["rmse"])
        except Exception as e:
            log.warning("no validation RMSE for %s (%s)", metric, str(e)[:100])
            return None
    if os.path.exists(all_Results):
        r = pd.read_csv(all_Results)
        r = r[(r["feature"] == metric) & (r["model"] == model)]
        if len(r):
            return float(r["rmse"].iloc[0])
    return None


def seconds(timestamps):
    return ((pd.Series(timestamps) - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1)).to_numpy()


def model_drift(df):
    ledger = readLog("forecast_ledger")
    if ledger.empty:
        return {}
    ledger["target_time"] = pd.to_datetime(ledger["target_time"], utc=True)
    ledger = ledger[ledger["model"] != "naive"].drop_duplicates(["metric", "target_time"], keep="last")
    newest = df["timestamp"].max()
    ledger = ledger[(ledger["target_time"] <= newest) & (ledger["target_time"] >= newest - pd.Timedelta(hours=LIVE_HOURS))]
    scores = {}
    for m in METRICS:
        r = ledger[ledger["metric"] == m]
        if len(r) < MODEL_MIN_PAIRS:
            continue
        truth_by_time = pd.Series(df[m].to_numpy(float), index=seconds(df["timestamp"]))
        truth_by_time = truth_by_time[~truth_by_time.index.duplicated()]
        truth = truth_by_time.reindex(seconds(r["target_time"])).to_numpy(float)
        pred = r["forecast"].to_numpy(float)
        ok = np.isfinite(truth) & np.isfinite(pred)
        if ok.sum() < MODEL_MIN_PAIRS:
            continue
        err = (truth - pred + 180) % 360 - 180 if m == "wind_degree" else truth - pred
        recent = float(np.sqrt(np.mean(err[ok] ** 2)))
        base = validation_rmse(m, r["model"].iloc[-1])
        if base is None or base < MIN_VALIDATION_RMSE:
            continue
        scores[m] = (recent / base, recent, base, int(ok.sum()))
    return scores

def request_training(reason):
    token, repo = os.getenv("GITHUB_TOKEN"), os.getenv("GITHUB_REPOSITORY")
    if not token or not repo:
        return "not sent (no GITHUB_TOKEN or GITHUB_REPOSITORY)"
    import requests
    try:
        r = requests.post(
            f"https://api.github.com/repos/{repo}/actions/workflows/{TRAIN_WORKFLOW}/dispatches",
            headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},
            json={"ref": TRAIN_BRANCH, "inputs": {"reason": reason[:200]}}, timeout=15)
        return "sent" if r.status_code == 204 else f"failed (HTTP {r.status_code})"
    except Exception as e:
        return f"failed ({str(e)[:80]})"
    
def alert_team(title, body):
    if os.getenv("GITHUB_ACTIONS"):
        print(f"::warning title=Drift detected::{title}")
    token, repo = os.getenv("GITHUB_TOKEN"), os.getenv("GITHUB_REPOSITORY")
    if not token or not repo:
        return "not sent (no GITHUB_TOKEN or GITHUB_REPOSITORY)"
    import requests
    try:
        r = requests.post(f"https://api.github.com/repos/{repo}/issues",headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},json={"title": title, "body": body}, timeout=15)
        return "sent" if r.status_code == 201 else f"failed (HTTP {r.status_code})"
    except Exception as e:
        return f"failed ({str(e)[:80]})"
    
def driftAgents(s: State):
    now = dt.datetime.fromisoformat(s["time"])
    last = s["memory"].get("last_drift_check")
    if last:
        time_since_last = now - dt.datetime.fromisoformat(last)
        if time_since_last < dt.timedelta(hours=DRIFT_EVERY_HOURS):
            return {"drift": {"checked": False}}

    data_scores = {}
    model_scores = {}
    try:
        df = loadFull()
        data_scores = data_drift(df)
        model_scores = model_drift(df)
    except Exception as e:
        log.warning("drift check failed: %s", e)

    if not data_scores and not model_scores:
        log.warning("drift: not enough data")
        return {"drift": {"checked": False, "error": "not enough data"}}

    rows = []
    drifted_data = []
    drifted_model = []

    for m, values in data_scores.items():
        score, ref_rows, live_rows = values
        is_drift = score >= DRIFT_THRESHOLD
        if is_drift:
            drifted_data.append(m)
        rows.append({
            "time": s["time"],
            "metric": m,
            "drift_type": "data",
            "score": round(score, 4),
            "threshold": DRIFT_THRESHOLD,
            "drifted": is_drift,
            "action": "none",
            "detail": f"reference_rows={ref_rows}; live_rows={live_rows}",
        })

    for m,values in model_scores.items():
        ratio, recent, base, pairs = values
        is_drift = ratio >= MODEL_DRIFT_RATIO
        if is_drift:
            drifted_model.append(m)
        rows.append({
            "time": s["time"],
            "metric": m,
            "drift_type": "model",
            "score": round(ratio, 4),
            "threshold": MODEL_DRIFT_RATIO,
            "drifted": is_drift,
            "action": "none",
             "detail": (
                 f"recent_rmse={recent:.3f}; validation_rmse={base:.3f};"
                 f" forecasts_checked={pairs}"
            ),
        })
    retrain_requested = False
    if drifted_model or drifted_data:
        status = "flagged"
    else:
        status = "none"

    if drifted_model or len(drifted_data) >= DATA_DRIFT_METRICS:
        asked = s["memory"].get("last_retrain_request")
        in_cooldown = False

        if asked:
            time_since_request = now - dt.datetime.fromisoformat(asked)
            if time_since_request < dt.timedelta(hours=RETRAIN_COOLDOWN_HOURS):
                in_cooldown = True

        if in_cooldown:
            status = "flagged (retraining cooldown)"
        else:
            model_text = drifted_model if drifted_model else "none"
            data_text = drifted_data if drifted_data else "none"
            reason = f"drift: model {model_text}, data {data_text}"

            sent = request_training(reason)
            retrain_requested = True          
            body_lines = []
            for r in rows:
                if r["drifted"]:
                    line = (
                        f"- {r['metric']} ({r['drift_type']} drift): score {r['score']}"
                        f" (threshold {r['threshold']}), {r['detail']}"
                    )
                    body_lines.append(line)
            body = "\n".join(body_lines)

            email_subject = "AgentWeather: the weather has changed from what the models learned"
            email_message = (
                f"The forecasting system noticed a change on {s['time'][:16].replace('T', ' ')} UTC.\n\n"
                "Changed metrics (a higher score means a bigger change):\n"
                f"{body}\n\n"
                f"Extra training run: {'started' if sent == 'sent' else 'could not be started (' + sent + ')'}\n\n"
                "This message is sent at most once every 3 days. You can close this issue once the models were retrained."
            )
            team = alert_team(email_subject, email_message)
            status = f"retraining {sent}; team alert {team}"

    for r in rows:
        if r["drifted"]:
            r["action"] = status

    os.makedirs(LOGS, exist_ok=True)
    path = os.path.join(LOGS, "drift_log.csv")
    file_exists = os.path.exists(path)
    pd.DataFrame(rows, columns=DRIFT_COLUMNS).to_csv(
        path, mode="a", header=not file_exists, index=False
    )

    log.info(
        "drift: data %s | model %s | %s",
        drifted_data or "ok",
        drifted_model or "ok",
        status,
    )
    data_summary = {}
    for m, v in data_scores.items():
        data_summary[m] = v[0]

    model_summary = {}
    for m, v in model_scores.items():
        model_summary[m] = v[0]

    return {
        "drift": {
            "checked": True,
            "data": data_summary,
            "model": model_summary,
            "drifted_data": drifted_data,
            "drifted_model": drifted_model,
            "retrain": status,
            "retrain_requested": retrain_requested,
        }
    }


def next_step(s: State):
    now = dt.datetime.fromisoformat(s["time"])
    due = now.replace(hour=REPORT_HOUR)
    last = s["memory"]["last_report"]
    daily = now >= due and (last is None or dt.datetime.fromisoformat(last) < due)
    return "report" if s.get("new_alert") or daily else "drift"

def safe_node(agent, default):
    """If one agent crashes: write it to the failure log and let the run (and the memory) continue."""
    def wrap(fn):
        def inner(s):
            try:
                return fn(s)
            except Exception as e:
                log.error("%s agent failed: %s", agent, e)
                os.makedirs(LOGS, exist_ok=True)
                path = f"{LOGS}/agent_failures.csv"
                row = [{"time": s["time"], "agent": agent, "model": "-", "error": f"agent crashed: {str(e)[:250]}"}]
                pd.DataFrame(row).to_csv(path, mode="a", header=not os.path.exists(path), index=False)
                return default
        return inner
    return wrap


g = StateGraph(State)
g.add_node("forecast", forecast_Agents)
g.add_node("alert", safe_node("alert", {"alerts": [], "new_alert": False})(alertAgents))
g.add_node("report", safe_node("report", {"report": ""})(reportAgent))
g.add_node("drift", safe_node("drift", {"drift": {"checked": False}})(driftAgents))
g.add_edge(START, "forecast")
g.add_edge("forecast", "alert")
g.add_conditional_edges("alert", next_step, {"report": "report", "drift": "drift"})
g.add_edge("report", "drift")
g.add_edge("drift", END)
graph = g.compile()

def run(at=None):
    now = (at or dt.datetime.now(dt.timezone.utc)).replace(minute=0, second=0, microsecond=0)
    memory = load_memory()
    final = {}
    try:
        final = graph.invoke({"time": now.isoformat(), "memory": memory})
        drift = final.get("drift", {})
        memory = {
            "last_report": now.isoformat() if final.get("report") else memory.get("last_report"),
            "alert_keys": [a["key"] for a in final.get("alerts", [])],
            "last_drift_check": now.isoformat() if drift.get("checked") else memory.get("last_drift_check"),
            "last_retrain_request": now.isoformat() if drift.get("retrain_requested") else memory.get("last_retrain_request"),
        }
        os.makedirs(LOGS, exist_ok=True)
        with open(f"{LOGS}/memory.json", "w") as f:
            json.dump(memory, f)
        if LOG_BACKEND == "hopsworks":
            path = f"{LOGS}/agent_state.csv"
            row = [{"time": now.isoformat(), "last_report": memory["last_report"],
                    "alert_keys": json.dumps(memory["alert_keys"]),
                    "last_drift_check": memory["last_drift_check"],
                    "last_retrain_request": memory["last_retrain_request"]}]
            pd.DataFrame(row).to_csv(path, mode="a", header=not os.path.exists(path), index=False)
    finally:
        flush_logs(now.isoformat())               # also keeps the failure log if a run crashes
    return final


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run()
