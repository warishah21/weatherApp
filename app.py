# import streamlit as st
# import hopsworks
# import os

# api_key = st.secrets["API_KEY_HOPSWORKS"]
# project = hopsworks.login(api_key_value=os.environ["API_KEY_HOPSWORKS"])
# st.title("WeatherApp")
# st.write("Hello World")

import os

import hopsworks
import streamlit as st


def get_secret(name):
    """Streamlit Cloud secrets first, then environment variables / .env for local runs."""
    try:
        return st.secrets[name]
    except Exception:
        return os.environ.get(name)


@st.cache_resource
def connect():
    api_key = get_secret("API_KEY_HOPSWORKS")
    if not api_key:
        raise RuntimeError("API_KEY_HOPSWORKS is not set (Streamlit secrets or environment).")
    return hopsworks.login(api_key_value=api_key)


st.title("WeatherApp")
try:
    project = connect()
    st.write("Connected to Hopsworks project:", project.name)
except Exception as e:
    st.error(f"Could not connect to the Feature Store: {e}")
