# Report notes (fill the TODO lines, then turn this into the final report)

## 1. Data sources
- **OpenWeather**: current weather (temperature, humidity, wind, rain) and air pollution (PM2.5, PM10); free
  history endpoint for the air pollution backfill.
- **AQICN**: current station AQI (no free history).
- **Open-Meteo**: UV index and rain probability (not in OpenWeather's free data); also the weather backfill
  (forecast endpoint with `past_days`, up to 92 days).
- City: Karachi (24.8608, 67.0104). Frequency: hourly. History: TODO days (backfill) + live data since TODO.

## 2. Fusion
AQI is kept as three columns: `openweather_aqi`, `aqicn_aqi` and `fused_aqi`. The fused value uses source priority:
AQICN first, and the OpenWeather value (converted from PM2.5 to the US AQI scale) when AQICN is missing. This also
covers API downtime. `fused_aqi` is the model target. Caveat: the backfilled history has no AQICN values.

## 3. Imputation
Hourly grid, forward-fill gaps of up to 3 hours, then linear interpolation. `is_missing` flags every imputed row.
Gaps found: TODO missing hours, longest gap TODO hours (see `check_rows.py`).

## 4. Features and targets
Time features (hour, day, month, weekday), 3-hour change and 6 h / 24 h rolling averages. Targets are the value
24 hours ahead, built by timestamp (a missing hour gives no target instead of a wrong one). The newest 24 hours have
no target and are used for forecasting only.

## 5. Models
Time-based split: 80% train, 20% validation, with a 24-hour gap. Baseline: the value from 24 hours ago.
Metrics: RMSE, MAE, R2. Families: Ridge and Random Forest (classical), SARIMAX (statistical), LSTM (deep learning),
one model per metric. Ridge/RF/LSTM predict the change from the current value. Wind direction uses circular errors.
Selection rule: lowest validation RMSE, MAE breaks ties. A new model replaces the registered one only if its skill
(1 - RMSE / naive RMSE) is higher.
Results: TODO paste `best_models.csv`. Honest summary: gains over the baseline are small (humidity about 10%, AQI
about 4%, temperature about 6%); UV and precipitation are not improved (UV baseline is near perfect, the
validation window had no rain).

## 6. Explainability
SHAP (global) and LIME (newest forecast) on the Random Forest models; see `data/results/explain/explain_notes.md`.

## 7. Issues and fixes
| Issue | Fix |
|---|---|
| Open-Meteo returned 429 from GitHub runners | retry with waiting, pipeline continues without that source |
| Hopsworks Kafka timeouts and failed materialization jobs | retry with backoff, smaller inserts |
| GitHub's scheduler skipped hourly runs | gaps imputed and flagged; optional external trigger |
| Hopsworks free-tier quota reached | local cache, one batched log insert per run, TODO new account |
| AQICN has no history | backfill uses the OpenWeather value |
| Groq retired Llama models | switched to gpt-oss models, names kept in one constant |
| Models first lost to the naive baseline | predict the change from the current value, regularize |
| Runner has no local models | live models registered as `live_<metric>` and loaded from the registry |
| TODO add your own | |

## 8. Agent performance (run `python check_agents.py --live`)
- Alert quality: share of alerts worded by the LLM vs fixed text: TODO. Thresholds used: AQI 101/151/201,
  UV 6/8/11, wind 10.8/17.2 m/s, heat 40/45 C (and hot-humid), cold 5 C, rain 7.6 mm / 70%.
- LLM calls: TODO calls, TODO% ok, median latency TODO s, failures TODO (causes: TODO).
- Drift detection: PSI threshold 0.25 for data drift, error ratio 1.5 for model drift; events TODO; extra training
  runs started TODO. Observation: December features drifted from the Oct-Nov training period (seasonal change).
- Reports: one per day plus one after each new alert.
