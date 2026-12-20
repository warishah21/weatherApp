AgentWeather: 24-hour weather and air-quality forecasting with agents

Forecasts six metrics for Karachi, 24 hours ahead: **AQI, temperature, precipitation (mm and rain probability),
humidity, UV index and wind (speed and direction)**. Data is collected every hour, models are retrained every day,
and four LangGraph agents turn the forecasts into alerts, a news-style report and drift monitoring.

Dashboard: **<paste the Streamlit URL here>**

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

1. **Feature pipeline** (`store.py`, hourly): fetches the three sources, fuses them into one row per hour
   (AQICN first, OpenWeather-derived US AQI as fallback), imputes gaps, adds time and rolling features.
2. **Training pipeline** (`train_pipeline.py`, daily): trains Ridge, Random Forest, SARIMAX and an LSTM for each
   metric, compares them with a naive baseline (the value 24 hours ago) on a time-based validation split, and
   registers the best model per metric. A model replaces the current one only if it scores better.
3. **Agents** (`agents.py`, hourly), one LangGraph graph with shared state saved between runs:
   - **Forecast Agent**: loads the newest features and the registered models, forecasts +24 h.
   - **Alert Agent**: fixed rules decide the hazards; Groq rewords the texts for the public, sensitive groups and
     outdoor workers, with a fixed-text fallback.
   - **Weather Report Agent**: one news-style report per day and after a new alert (LLM with template fallback).
   - **Drift Agent**: data drift (PSI) and model drift (recent error vs validation error); can start an extra
     training run and opens a GitHub issue to alert the team.

## Repository layout

```
store.py, fetchapi.py, feature.py        hourly feature pipeline
historical_60_day_data.py                 backfill of past data
data_preparation.py                       targets (+24 h) and the time-based split
naive_baseline.py, train_model.py,
train_statistical_model.py, train_lstm.py the model families
compare_models.py, register_models.py     comparison and Model Registry
train_pipeline.py                         trains, compares and registers everything
explain_models.py                         SHAP and LIME
agents.py                                 the four agents
app.py                                    Streamlit dashboard
.github/workflows/                        hourly pipeline and daily training
data/results/                             result tables (CSV)
```
(Adjust the names to your files.)

## Setup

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
python train_pipeline.py             # train, compare, register
python explain_models.py             # SHAP and LIME plots
python agents.py                     # one agent run
streamlit run app.py                 # dashboard
```
`USE_CACHE=1` in `.env` reuses a local copy of the data (saves Hopsworks quota). Leave it unset in the workflows.
The workflows run on GitHub: **Hour Pipeline** (features, then agents) and **Daily Training**.

## Results

See `data/results/best_models.csv` and `model_results_all.csv` for the model comparison, and
`data/results/explain/` for the explanations. Short version: <fill in one or two sentences>.

## Known limitations

- About two months of history, so models barely beat the 24-hour-ago baseline on temperature and UV.
- AQICN has no free history, so the backfilled AQI comes from OpenWeather only.
- GitHub's scheduler skips runs now and then; gaps are imputed and flagged.
- Hopsworks free-tier quota limits how often jobs can run.
