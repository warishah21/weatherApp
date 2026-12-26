# Model explanations

- **weather**: The main important features are weather_avg24 (45%), humidity (12%), fused_aqi_avg6 (10%). Agreement with built-in importance: 0.95. The best model is lstm, but this explanation uses Random Forest.
- **humidity**: The main important features are fused_aqi_avg24 (21%), humidity_avg24 (19%), weather_avg24 (17%). Agreement with built-in importance: 0.97. The best model is sarimax, but this explanation uses Random Forest.
- **wind_speed**: The main important features are wind_speed (51%), weather_avg24 (9%), weekday (7%). Agreement with built-in importance: 0.84. The best model is ridge, but this explanation uses Random Forest.
- **wind_degree**: The main important features are weather_avg24 (17%), fused_aqi_diff3 (11%), weather (10%). Agreement with built-in importance: 0.75.
- **precipitation**: The main important features are precipitation (30%), rain_probability (26%), wind_speed (15%). Agreement with built-in importance: 0.82. The best model is sarimax, but this explanation uses Random Forest.
- **rain_probability**: The main important features are rain_probability (20%), weather_avg24 (18%), wind_speed (17%). Agreement with built-in importance: 0.82. The best model is sarimax, but this explanation uses Random Forest.
- **uv_index**: The main important features are humidity_avg24 (30%), wind_speed (18%), uv_index (13%). Agreement with built-in importance: 0.84. The best model is lstm, but this explanation uses Random Forest.
- **fused_aqi**: The main important features are weather_avg24 (31%), fused_aqi (24%), fused_aqi_avg6 (14%). Agreement with built-in importance: 0.95. The best model is ridge, but this explanation uses Random Forest.

**Limitations:**
- The training dataset contains about 1,100 rows.
- Some features are correlated with each other.
- SHAP and LIME explain model predictions, not actual weather causes.
- The models predict changes from the current value.
