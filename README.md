AgentWeather: 24-hour weather and air-quality forecasting with agents

Forecasts six metrics for Karachi, 24 hours ahead: **AQI, temperature, precipitation (mm and rain probability),
humidity, UV index and wind (speed and direction)**. Data is collected every hour, models are retrained every day,
and four LangGraph agents turn the forecasts into alerts, a news-style report and drift monitoring.

Dashboard: **https://weatherappgit-4qgzwjbvydxt5byw6dsrn8.streamlit.app/**

## How it works

```
OpenWeather + AQICN + Open-Meteo --hourly--> feature pipeline --> Hopsworks Feature Store
                                                                        |
                       daily training (and on drift) --> Model Registry |
                                                                        v
                         Forecast Agent -> Alert Agent -> Report Agent -> Drift Agent
                                   |            |             |             |
                                   +----------- logs in the Feature Store ---+--> Streamlit dashboard
```

1. **Feature pipeline** (`store.py`, hourly): pulls the three sources, merges them into one row per hour (AQICN first, US AQI calculated from OpenWeather as a backup), adds time and rolling features, imputes gaps.
2. **Training pipeline** (`trainPipeline.py`, daily): Trains an LSTM, Ridge, Random Forest and SARIMAX for each measure, compares them to a naive baseline (value from 24 hours ago) on a time-based validation split and records the best model for each metric. It only takes its place if a new model is better than the old one.
3. **Agents** (`agents.py`, hourly), a single LangGraph graph that keeps a shared state between runs:
   - **Forecast Agent**: makes +24 hours forecast and loads latest features and registered models.
   Groq rewrote the messages for the general public, sensitive groups and outdoor workers with a fixed-text fallback. The dangers are determined by fixed rules.
   The Weather Report Agent sends one news-style report daily and follows a fresh alert (LLM with template fallback).
   The **Drift Agent** can start an additional training run and create a GitHub issue to notify the team of data drift (PSI) and model drift (recent error vs validation error).

## Repository layout

```
store.py, fetchapi.py, feature.py        hourly feature pipeline
historical_60_day_data.py                 backfill of past data
data_preparation.py                       targets (+24 h) and the time-based split
naive_baseline.py, train_model.py,
train_statistical_model.py, train_lstm_model.py the model families
compare_models.py, model_registry.py     comparison and Model Registry
trainPipeline.py                         trains, compares and registers everything
shapexplanation.py                         SHAP and LIME
agents.py                                 the four agents
frontend/application.py                                    Streamlit dashboard
.github/workflows/                        hourly pipeline and daily training
data/results/                             result tables (CSV)
```## Setup

```
python -m venv venv && venv\Scripts\activate
pip install -r requirements.txt
```
Create a `.env` file (never commit it):
```
API_KEY_HOPSWORKS=...
OPEN_WEATHER_API=...
AQICN_KEY=...
GROQ_KEY=...
```
For GitHub Actions add the same four names as repository secrets.

## Running

```
python historical_60_day_data.py     # once: backfill the history
python trainPipeline.py             # train, compare, register
python shapexplanations.py             # SHAP and LIME plots
python agents.py                     # one agent run
streamlit run frontend/application.py                 # dashboard
```
The workflows run on GitHub: **Hour Pipeline** (features, then agents) and **Daily Training**.

## Results

See `data/results/best_models.csv` and `model_results_all.csv` for the model comparison, and
`data/results/explain/` for the explanations.
## Known limitations
- About two months of history, so models barely beat the 24-hour-ago baseline on temperature and UV.
- AQICN has no free history, so the backfilled AQI comes from OpenWeather only.
- GitHub's scheduler skips runs now and then; gaps are imputed and flagged.
- Hopsworks free-tier quota limits how often jobs can run.
