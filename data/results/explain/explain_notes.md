# Model explanations

- **weather**: The main important features are weather_avg24 (47%), weather (11%), humidity_avg24 (10%). Agreement with built-in importance: 0.96. The best model is ridge, but this explanation uses Random Forest.
- **humidity**: The main important features are humidity_avg24 (27%), fused_aqi_avg24 (19%), weekday (10%). Agreement with built-in importance: 0.96. The best model is sarimax, but this explanation uses Random Forest.
- **wind_speed**: The main important features are wind_speed (51%), weather_avg24 (7%), fused_aqi (6%). Agreement with built-in importance: 0.86. The best model is sarimax, but this explanation uses Random Forest.
- **wind_degree**: The main important features are weather_avg24 (20%), wind_degree (13%), fused_aqi_avg24 (12%). Agreement with built-in importance: 0.84.
- **precipitation**: The main important features are wind_speed (31%), precipitation (18%), humidity_avg24 (10%). Agreement with built-in importance: 0.78. The best model is sarimax, but this explanation uses Random Forest.
- **rain_probability**: The main important features are weather_avg24 (38%), wind_speed (24%), weekday (8%). Agreement with built-in importance: 0.78. The best model is sarimax, but this explanation uses Random Forest.
- **uv_index**: The main important features are wind_speed (27%), humidity_avg24 (18%), uv_index (13%). Agreement with built-in importance: 0.90. The best model is lstm, but this explanation uses Random Forest.
- **fused_aqi**: The main important features are fused_aqi_avg6 (26%), fused_aqi_avg24 (20%), humidity_avg24 (17%). Agreement with built-in importance: 0.93. The best model is lstm, but this explanation uses Random Forest.

**Limitations:**
- The training dataset contains about 1,100 rows.
- Some features are correlated with each other.
- SHAP and LIME explain model predictions, not actual weather causes.
- The models predict changes from the current value.
