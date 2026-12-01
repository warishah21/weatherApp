import os
import streamlit as st
import hopsworks


def get_secret(name):
    """Streamlit secrets on the cloud, environment variables locally."""
    try:
        return st.secrets[name]
    except Exception:
        return os.getenv(name)


@st.cache_resource
def connect():
    project = hopsworks.login(api_key_value=get_secret("API_KEY_HOPSWORKS"))
    return project.get_feature_store()


st.title("WeatherApp")
st.write("Hello World")

if st.button("Test Hopsworks connection"):
    try:
        connect()
        st.success("Connected to Hopsworks")
    except Exception as e:
        st.error(f"Connection failed: {e}")
