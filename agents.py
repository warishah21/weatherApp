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

log= logging.getLogger("agents")

_RUN_ID = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d%H%M%S")
_FS = None
LOG_TABLES = ["forecast_ledger","alerts","agent_calls","agent_failures","agent_state"]

def _feature_Store():
    global _FS
    if _FS is None:
        import hopsworks
        _FS = hopsworks.login(api_key_value=os.getenv("API_KEY_HOPSWORKS")).get_feature_store()
    return _FS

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
            csv_data = pd.read_csv(path)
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


def load_memory():
    empty_memory = {"last_report": None,"alert_keys": []}
    if LOG_BACKEND == "hopsworks":
        try:

            feature_store = _feature_Store()
            feature_group = feature_store.get_feature_group(LOG_GROUP, version=1)
            all_logs = feature_group.read()
            state_rows = all_logs[all_logs["kind"] == "agent_state"]
            sorted_states = state_rows.sort_values("time")
            if len(sorted_states) > 0:
                latest_json_text = sorted_states["data"].iloc[-1]
                latest_data = json.loads(latest_json_text)
                saved_report = latest_data["last_report"]
                saved_alerts = json.loads(latest_data["alert_keys"])

                return {
                    "last_report": saved_report,
                    "alert_keys": saved_alerts
                }

        except Exception as error:
            short_error = str(error)[:100]
            log.warning(f"Could not read the agent state ({short_error}): starting empty")

        return empty_memory
    local_file_path = f"{LOGS}/memory.json"
    
    if os.path.exists(local_file_path):
        with open(local_file_path, "r") as file:
            saved_memory = json.load(file)
            return saved_memory
    return empty_memory

def load_feature_store():
    from data_preparation import load_data      
    return load_data()

def loadHistory():
    df =None
    if not USE_CACHE:
        try:
            df = load_feature_store()
        except Exception as e:
            log.warning("feature store not available(%s),using cache",e)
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
    return None, f"no best model winner {winner})"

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
    standardDeviation = history[metric].std()
    gap = abs((value - current + 180) % 360 - 180) if metric == "wind_degree" else abs(value - current)
    if np.isfinite(standardDeviation) and standardDeviation > 0 and gap > 4 * standardDeviation:
        notes.append(f"far from current ({gap:.2f} > 4 x std {standardDeviation:.2f})")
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
    "air_quality":{
        "general public":"Air quality will reach {level} level about {value:.0f}"
                   "stay indoors and keep windows closed",
        "sensitive groups":"People with heart and respiratory conditions and allergic individuals"
                   "stay indoors and keep your medications ({value:.0f})",
        "outdoor workers":"Avoid heavy outdoor works and take breaks indoors,"
                   "wear a mask({value:.0f})"
    },
    "uv":{
        "general public":"The UV index will be{value:.0f}({level}). Apply sunscreen"
                   "avoid direct contact with sun rays in the midday",
        "sensitive groups":"Children, white-skinned people and people on UV-blocking medicine " 
                   "should stay out of the sun around midday.",
        "outdoor workers":"Plan work outside out of noon, wear covered clothes and"
                   "apply sunscreen every two hours."
    },
    "heat":{
        "general public":"Hot weather is expected ({level}, about {value:.0f}C).Use water often"
                   "and mid day outdoor going, the hottest hours.",
        "sensitive groups":"Older adults, young children and people with chronic illness are at increased"
                   "risk of heat. Stay cool and check on neighbours",
        "outdoor workers":"Take breaks in the shade, drink water every 15 to 20 minutes and" 
                   "reduce heavy work in the afternoon."
    },
    "cold": {
        "general public": "Cold weather is forecast (about {value:.0f} C). Dress in warm layers.",
        "sensitive groups": "Older adults and people with heart or breathing problems should limit "
                    "time outside and keep warm.",
        "outdoor workers": "Wear covered clothing and take regular breaks to cool up."},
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
    data = json.loads(text[text.find("{"): text.rfind("}") + 1])
    if set(data) != set(AUDIENCES):
        raise ValueError(f"wrong keys: {sorted(data)}")
    out = {k: str(v).strip() for k, v in data.items()}
    if any(not (20 <= len(v) <= 400) for v in out.values()):
        raise ValueError("a message is too short or too long")
    return out


def LLM_messgges(run_time, hazard, level, value, fixed):
    prompt = (
        f"Hazard: {hazard}, level: {level}, forecast value: {value:.1f}, valid in 24 hours.\n"
        "Rewrite the three alert messages below in clear, friendly language. Keep every number and "
        "every piece of advice the same, add no new advice, and use at most two sentences each.\n"
        'Return only JSON with exactly these keys: "general public", "sensitive groups", '
        '"outdoor workers".\n\n' + json.dumps(fixed, indent=1))
    text, model = callLLM("alert", prompt, run_time)
    if text is None:
        return None, None
    try:
        return parse_messages(text), model
    except Exception as e:
        os.makedirs(LOGS, exist_ok=True)
        path = f"{LOGS}/agent_failures.csv"
        rows = [{"time": run_time, "agent": "alert", "model": model, "error": f"bad output: {e}"[:300]}]
        pd.DataFrame(rows).to_csv(path, mode="a", header=not os.path.exists(path), index=False)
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
    try:
        final = graph.invoke({"time": now.isoformat(), "memory": memory})
        memory = {"last_report": now.isoformat() if final.get("report") else memory["last_report"],"alert_keys": [a["key"] for a in final.get("alerts", [])]}
        os.makedirs(LOGS, exist_ok=True)
        with open(f"{LOGS}/memory.json", "w") as f:
            json.dump(memory, f)
        if LOG_BACKEND == "hopsworks":            
            path = f"{LOGS}/agent_state.csv"
            row = [{"time": now.isoformat(), "last_report": memory["last_report"],"alert_keys": json.dumps(memory["alert_keys"])}]
            pd.DataFrame(row).to_csv(path, mode="a", header=not os.path.exists(path), index=False)
    finally:
        flush_logs(now.isoformat())               
    return final

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run()
