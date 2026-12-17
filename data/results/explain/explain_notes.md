# Model explanations

- **weather**: The main important features are weather_avg24 (45%), humidity (11%), fused_aqi_avg6 (9%). Agreement with built-in importance: 0.94. The best model is lstm, but this explanation uses Random Forest.
- **humidity**: The main important features are humidity_avg24 (22%), fused_aqi_avg24 (22%), weather_avg24 (15%). Agreement with built-in importance: 0.97. The best model is sarimax, but this explanation uses Random Forest.
- **wind_speed**: The main important features are wind_speed (50%), weather_avg24 (10%), weekday (7%). Agreement with built-in importance: 0.84. The best model is ridge, but this explanation uses Random Forest.
- **wind_degree**: The main important features are fused_aqi (16%), weather_avg24 (13%), fused_aqi_avg6 (11%). Agreement with built-in importance: 0.81.
- **precipitation**: The main important features are fused_aqi_avg6 (25%), precipitation (19%), rain_probability (14%). Agreement with built-in importance: 0.80. The best model is sarimax, but this explanation uses Random Forest.
- **rain_probability**: The main important features are fused_aqi_avg6 (24%), fused_aqi (18%), weather_avg24 (12%). Agreement with built-in importance: 0.88. The best model is sarimax, but this explanation uses Random Forest.
- **uv_index**: The main important features are humidity_avg24 (33%), wind_speed (16%), uv_index (12%). Agreement with built-in importance: 0.82. The best model is lstm, but this explanation uses Random Forest.
- **fused_aqi**: The main important features are fused_aqi (24%), weather_avg24 (22%), fused_aqi_avg6 (22%). Agreement with built-in importance: 0.95. The best model is ridge, but this explanation uses Random Forest.

**Limitations:**
- The training dataset contains about 1,100 rows.
- Some features are correlated with each other.
- SHAP and LIME explain model predictions, not actual weather causes.
- The models predict changes from the current value.
