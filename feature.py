import pandas as pd
#converting us and pm2.5 scale to an array(chi,ihi,ilo,cho) => ( (pm_low, pm_high, aqi_low, aqi_high))
breakpoints = [(0.0, 9.0, 0, 50), (9.1, 35.4, 51, 100), (35.5, 55.4, 101, 150), (55.5, 125.4, 151, 200), (125.5, 225.4, 201, 300),(225.5, 325.4, 301, 500)]

# calculates amount of the PM2.5 in the air and approximates it using US AQI scale
def calculate_airquality(PM2_5,low_pm,high_pm,low_aqi,high_aqi):
    return ((high_aqi-low_aqi)/(high_pm-low_pm)*(PM2_5-low_pm)+low_aqi)

def convertingPM25(PM25):
    if PM25 is None or pd.isna(PM25):
        return None
    PM25 = max(float(PM25), 0.0)
    for low_pm,high_pm,low_aqi,high_aqi in breakpoints:
        if PM25 <= high_pm:
            return calculate_airquality(max(PM25,low_pm), low_pm, high_pm, low_aqi, high_aqi)
    return 500

#combining the data from differnet platform to one to ssave it later
#getting air quality data from noth apis and fusing them
def get_aqicn_data(aqicn):
    try:
        return float(aqicn["data"]["aqi"])
    except (KeyError, TypeError,ValueError):
        return None


def get_PM25_ow_data(openweather_airquality):
    try:
        return openweather_airquality["list"][0]["components"]["pm2_5"]
    except (KeyError, IndexError, TypeError):
        return None

def choose_appropriate_aqi(aqi_of_aqicn,aqi_of_ow):
    if aqi_of_aqicn is not None:
        return aqi_of_aqicn
    return aqi_of_ow

def add_data_to_row(openweather_temp,openweather_aq,aciqn,openmeteo):
    PM25 = get_PM25_ow_data(openweather_aq)
    aqi_OPENWEATHER = convertingPM25(PM25)
    aciqn_aqi = get_aqicn_data(aciqn)
    fuse_aq = choose_appropriate_aqi(aqi_OPENWEATHER, aciqn_aqi)
    openMeteo = openmeteo or {}
    ow = openweather_temp or {}
    main = ow.get("main", {})
    wind = ow.get("wind", {})

    def pick(key, fallback):         
        value = openMeteo.get(key)
        return value if value is not None else fallback
    return{
        "timestamp": pd.Timestamp.now(tz="UTC").floor("h"),
        "weather": pick("temp", main.get("temp")),
        "humidity": pick("humidity", main.get("humidity")),
        "wind_speed": pick("wind_speed", wind.get("speed")),
        "wind_degree": pick("wind_degree", wind.get("deg")),
        "precipitation": pick("precipitation", ow.get("rain", {}).get("1h", 0.0) if ow else None),
        "rain_probability": openMeteo.get("rain_probab"),
        "uv_index": openMeteo.get("uv_index"),
        "openweather_aqi": aqi_OPENWEATHER,
        "aqicn_aqi": aciqn_aqi,
        "fused_aqi": fuse_aq 
    }
    
#handling the missing values - imputATION
def cleaning_data(data):
    data = data.copy()
    for col in data.columns:
        if col != "timestamp" and not pd.api.types.is_bool_dtype(data[col]):
            data[col] = pd.to_numeric(data[col], errors="coerce")

    data = data.sort_values("timestamp")
    data = data.drop_duplicates("timestamp",keep="last")
    #creates an hourly data
    data = data.set_index("timestamp").resample("1h").asfreq()
    data["is_missing"] = data.drop(columns=["openweather_aqi", "aqicn_aqi", "aqi_ow", "aqi_aqicn"], errors="ignore").isna().any(axis=1)
    numerical_columns = data.select_dtypes("number").columns
    data[numerical_columns] = data[numerical_columns].ffill(limit=3)
    #filling the remainnnng col usingtypical value of the hour of the day
    data[numerical_columns] = data[numerical_columns].fillna(data.groupby(data.index.hour)[numerical_columns].transform("median"))
    return data.reset_index()

def adding_features(data):
    data = data.copy()
    data = data.sort_values(by="timestamp")

    #timbased faetures
    data["hour"] = data["timestamp"].dt.hour
    data["day"] = data["timestamp"].dt.day
    data["month"] = data["timestamp"].dt.month
    data["weekday"] = data["timestamp"].dt.weekday

    cols = ["weather","humidity","fused_aqi"]
    for col in cols:
        data[col + "_diff3"] = data[col] - data[col].shift(3)
        data[col + "_avg6"] = data[col].rolling(window=6,min_periods=1).mean()
        data[col +"_avg24"] = data[col].rolling(window=24, min_periods=1).mean()

    return data


