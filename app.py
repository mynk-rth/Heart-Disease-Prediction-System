"""Select a dataset and model; the chosen model page renders its own UI."""
from pathlib import Path
import pandas as pd
import streamlit as st
from streamlit_option_menu import option_menu
from model_pages import cleveland_custom, cleveland_sklearn, combined_custom, combined_sklearn

st.set_page_config(page_title="Heart Disease Prediction System", page_icon="Heart", layout="wide", initial_sidebar_state="expanded")
BASE_DIR = Path(__file__).resolve().parent
DATASETS = {
    "2021 Combined Heart Disease Dataset": {"keyword": "Combined", "target": "HeartDisease"},
    "1988 Cleveland Heart Disease Dataset": {"keyword": "Cleveland", "target": "target"},
}

@st.cache_data
def load_dataset(dataset_name):
    matches = list((BASE_DIR / "datasets").glob(f"*{DATASETS[dataset_name]['keyword']}*.csv"))
    if not matches:
        raise FileNotFoundError("Selected dataset CSV was not found in the datasets folder.")
    return pd.read_csv(matches[0])

def choose_page(dataset_name, model_name):
    if dataset_name.startswith("2021"):
        return combined_sklearn if model_name.startswith("Scikit") else combined_custom
    return cleveland_sklearn if model_name.startswith("Scikit") else cleveland_custom

with st.sidebar:
    # st.title("❤️ Heart Disease")
    section = option_menu("Navigation", ["Overview", "Explore the Data", "Model Performance", "Make a Prediction"], icons=["house-door", "bar-chart-line", "speedometer2", "activity"], default_index=0)
    st.divider()
    # st.subheader("Dataset Selection")
    dataset_name = st.selectbox("Select Dataset", list(DATASETS))
    data = load_dataset(dataset_name)
    target = DATASETS[dataset_name]["target"]
    available_features = [col for col in data.columns if col != target]
    selected_features = st.multiselect("Select Features", available_features, default=available_features)
    if not selected_features:
        st.warning("Please select at least one feature for prediction and model training.")
        st.stop()
    st.caption(f"{len(selected_features)} of {len(available_features)} features selected")
    st.divider()
    # st.subheader("Model Selection")
    model_name = st.selectbox("Select Model", ["Scikit-learn Logistic Regression", "Custom Logistic Regression"])

choose_page(dataset_name, model_name).render(data, selected_features, section)
