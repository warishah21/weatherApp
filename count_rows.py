import os
import hopsworks
from dotenv import load_dotenv
load_dotenv()

project = hopsworks.login(api_key_value=os.getenv("API_KEY_HOPSWORKS"))
fs = project.get_feature_store()

for name in ["raw_observations","weather_features"]:
    df = fs.get_feature_group(name,version=2).read()
    print(name,"| rows:",len(df),"| from",df["timestamp"].min(),"to",df["timestamp"].max())