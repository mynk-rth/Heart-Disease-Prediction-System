import os
import hashlib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from streamlit_option_menu import option_menu
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

from model_pages import cleveland_sklearn, cleveland_custom, combined_sklearn, combined_custom


# ---------------------------------------------------------
# Page setup
# ---------------------------------------------------------
st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------
# Dataset settings
# ---------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASETS = {
    "2021 Combined Heart Disease Dataset": {
        "file": "2021 – Combined Heart Disease Dataset.csv",
        "target": "HeartDisease",
        "positive": "Heart Disease",
        "negative": "No Heart Disease",
        "source": "https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction",
        "uci": None,
        "description": "A combined dataset containing 918 patient records and 11 input features."
    },
    "1988 Cleveland Heart Disease Dataset": {
        "file": "1988 – Cleveland Heart Disease Dataset.csv",
        "target": "target",
        "positive": "Heart Disease",
        "negative": "No Heart Disease",
        "source": "https://www.kaggle.com/datasets/ronitf/heart-disease-uci",
        "uci": "https://archive.ics.uci.edu/dataset/45/heart+disease",
        "description": "The Cleveland subset contains 303 patient records and 13 input features."
    }
}

FEATURE_DESCRIPTIONS = {
    "Age": "Age of the patient in years.",
    "Sex": "Recorded sex of the patient (M = male, F = female).",
    "ChestPainType": "Chest pain category: TA (Typical Angina), ATA (Atypical Angina), NAP (Non-Anginal Pain), or ASY (Asymptomatic).",
    "RestingBP": "Resting blood pressure measured in mm Hg.",
    "Cholesterol": "Serum cholesterol level measured in mg/dL.",
    "FastingBS": "Fasting blood sugar indicator: 1 means greater than 120 mg/dL; 0 means 120 mg/dL or lower.",
    "RestingECG": "Resting electrocardiogram result: Normal, ST (ST-T wave abnormality), or LVH (left ventricular hypertrophy).",
    "MaxHR": "Maximum heart rate achieved during the test.",
    "ExerciseAngina": "Whether exercise induced angina (Y = yes, N = no).",
    "Oldpeak": "ST depression induced by exercise relative to rest.",
    "ST_Slope": "Slope of the peak exercise ST segment: Up, Flat, or Down.",
    "age": "Age of the patient in years.",
    "sex": "Recorded sex (1 = male, 0 = female).",
    "cp": "Chest pain type, represented by coded categories from 0 to 3.",
    "trestbps": "Resting blood pressure measured in mm Hg.",
    "chol": "Serum cholesterol level measured in mg/dL.",
    "fbs": "Fasting blood sugar indicator: 1 means greater than 120 mg/dL; 0 means 120 mg/dL or lower.",
    "restecg": "Resting electrocardiographic result, represented by coded categories.",
    "thalach": "Maximum heart rate achieved during the test.",
    "exang": "Exercise-induced angina (1 = yes, 0 = no).",
    "oldpeak": "ST depression induced by exercise relative to rest.",
    "slope": "Slope of the peak exercise ST segment, represented by coded categories.",
    "ca": "Number of major blood vessels (0–3) observed by fluoroscopy.",
    "thal": "Thalassemia test result, represented by coded categories.",
}

# Cleveland columns are numeric-coded categories even though CSV dtype is integer.
CLEVELAND_CATEGORICAL = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
COMBINED_CATEGORICAL = ["Sex", "ChestPainType", "FastingBS", "RestingECG", "ExerciseAngina", "ST_Slope"]


@st.cache_data
def load_dataset(dataset_name):
    # Selected dataset ki CSV file load kar rahe hain
    file_path = os.path.join(BASE_DIR, "datasets", DATASETS[dataset_name]["file"])
    data = pd.read_csv(file_path)
    return data


@st.cache_resource(show_spinner="Training both models...")
def train_both_models(dataset_name, selected_features_tuple):
    # Dataset selection ke hisaab se alag model files call hoti hain
    selected_features = list(selected_features_tuple)
    if not selected_features:
        raise ValueError("Kam se kam ek feature select karein.")

    data = load_dataset(dataset_name)

    if dataset_name == "1988 Cleveland Heart Disease Dataset":
        sklearn_result = cleveland_sklearn.run(data, selected_features)
        custom_result = cleveland_custom.run(data, selected_features)
    else:
        sklearn_result = combined_sklearn.run(data, selected_features)
        custom_result = combined_custom.run(data, selected_features)

    return {
        "Scikit-learn Logistic Regression": sklearn_result,
        "Custom Logistic Regression": custom_result
    }


def get_best_model(results):
    # Test accuracy compare karke best model choose kar rahe hain
    sklearn_acc = results["Scikit-learn Logistic Regression"]["test_accuracy"]
    custom_acc = results["Custom Logistic Regression"]["test_accuracy"]
    if custom_acc > sklearn_acc:
        return "Custom Logistic Regression"
    return "Scikit-learn Logistic Regression"


def get_metrics(model_result):
    # Actual aur predicted values se performance metrics calculate kar rahe hain
    y_test = model_result["y_test"]
    y_pred = model_result["test_pred"]
    return {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1-score": f1_score(y_test, y_pred, zero_division=0)
    }


def predict_custom(model_result, input_data, dataset_name, selected_features):
    # User input ko wahi preprocessing de rahe hain jo training mein use hui thi
    processed = model_result["preprocessor"].transform(input_data[selected_features])
    if hasattr(processed, "toarray"):
        processed = processed.toarray()
    names = model_result["preprocessor"].get_feature_names_out()
    processed_df = pd.DataFrame(processed, columns=names)

    model = model_result["model"]
    prediction = model.predict(processed_df)
    probability = model.estimated_probability
    return prediction, probability




def get_category_columns(dataset_name, selected_features):
    # Dataset ke hisaab se categorical columns return kar rahe hain
    if dataset_name == "1988 Cleveland Heart Disease Dataset":
        category_columns = CLEVELAND_CATEGORICAL
    else:
        category_columns = COMBINED_CATEGORICAL
    return [col for col in category_columns if col in selected_features]


def get_input_options(data, column):
    # Categorical feature ke actual dataset options nikal rahe hain
    values = data[column].dropna().unique().tolist()
    try:
        return sorted(values)
    except TypeError:
        return values


def show_overview(dataset_name, model_name, data, selected_features):
    info = DATASETS[dataset_name]
    target_col = info["target"]

    st.title("Heart Disease Prediction")
    st.caption("A machine learning dashboard for exploring heart disease data, comparing Logistic Regression models, and testing predictions.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Records", f"{data.shape[0]:,}")
    c2.metric("Total Columns", data.shape[1])
    c3.metric("Input Features", len(data.columns) - 1)
    c4.metric("Selected Features", len(selected_features))

    st.subheader("Selected Dataset")
    st.write(info["description"])
    st.write(f"**Dataset:** {dataset_name}")
    st.write(f"**Target column:** `{target_col}`")
    st.write(f"**Target meaning:** 0 = {info['negative']} | 1 = {info['positive']}")
    st.write(f"**Selected model:** {model_name}")
    st.write(f"**Dataset source:** [Open Kaggle dataset]({info['source']})")
    if info["uci"]:
        st.write(f"**UCI Repository:** [Open UCI source]({info['uci']})")

    st.subheader("Dataset Overview")
    if dataset_name == "2021 Combined Heart Disease Dataset":
        st.write(
            "This dataset contains 918 patient records and 11 input features, with "
            "`HeartDisease` as the binary target column. It brings together commonly "
            "used heart-disease records from five source datasets: Cleveland, Hungarian, "
            "Switzerland, Long Beach VA, and Statlog (Heart). The version used in this "
            "project contains 12 columns in total: 11 predictors and 1 target."
        )
        st.write(
            "**What the data describes:** patient demographics, chest-pain type, "
            "resting blood pressure, cholesterol, fasting blood sugar, resting ECG, "
            "maximum heart rate, exercise-induced angina, ST depression, and ST-segment slope."
        )
        st.write(
            "**Target variable — `HeartDisease`:** `1` indicates heart disease and "
            "`0` indicates no heart disease in the dataset."
        )
        st.write(
            "**Category values:** chest pain is recorded as TA, ATA, NAP, or ASY; "
            "resting ECG as Normal, ST, or LVH; exercise angina as Y/N; and ST slope "
            "as Up, Flat, or Down."
        )
        st.caption(
            "Dataset reference: fedesoriano, Heart Failure Prediction Dataset on Kaggle. "
            "The source dataset description lists the five contributing datasets."
        )
    else:
        st.write(
            "This dataset is the Cleveland subset of the UCI Heart Disease dataset. "
            "The project file contains 303 patient records, 13 input features, and "
            "the binary target column `target` (14 columns in total)."
        )
        st.write(
            "**What the data describes:** patient age and sex, chest-pain category, "
            "resting blood pressure, cholesterol, fasting blood sugar, resting ECG, "
            "maximum heart rate, exercise-induced angina, ST depression, ST-segment "
            "slope, major vessels observed by fluoroscopy, and thalassemia test result."
        )
        st.write(
            "**Target variable — `target`:** `1` indicates the presence of heart disease "
            "and `0` indicates no heart disease in the project dataset."
        )
        st.write(
            "**Data format:** several clinical categories are stored as numeric codes. "
            "Their descriptions in the feature table explain what each column represents."
        )

    st.subheader("About the Project")
    st.write(
        "This project uses Logistic Regression to estimate whether a patient record "
        "is associated with heart disease. It includes a custom Logistic Regression "
        "implementation and a Scikit-learn implementation so their performance can "
        "be evaluated and compared on the selected dataset and features."
    )
    st.info(
        "This dashboard is intended for educational and machine-learning practice. "
        "Its predictions are not a medical diagnosis or a substitute for advice from "
        "a qualified healthcare professional."
    )

    st.subheader("Feature Information")
    feature_table = pd.DataFrame({
        "Column Name": data.columns,
        "Data Type": [str(data[col].dtype) for col in data.columns],
        "Description": [
            "Target class: 0 = No Heart Disease, 1 = Heart Disease"
            if col == target_col else FEATURE_DESCRIPTIONS.get(col, "Description not available.")
            for col in data.columns
        ],
        "Example Values": [
            ", ".join(map(str, data[col].dropna().unique()[:5].tolist()))
            for col in data.columns
        ]
    })
    st.dataframe(feature_table, use_container_width=True, hide_index=True)


def show_explore(data, dataset_name, selected_features):
    st.title("Explore the Data")
    st.caption("Explore the selected dataset through summaries and interactive charts.")

    target_col = DATASETS[dataset_name]["target"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", data.shape[0])
    c2.metric("Columns", data.shape[1])
    c3.metric("Duplicate Rows", int(data.duplicated().sum()))

    tab1, tab2, tab3 = st.tabs(["Dataset Details", "Distributions", "Relationships"])

    with tab1:
        st.subheader("Dataset Preview")
        st.dataframe(data.head(15), use_container_width=True)
        st.subheader("Data Types and Missing Values")
        details = pd.DataFrame({
            "Data Type": data.dtypes.astype(str),
            "Missing Values": data.isna().sum(),
            "Unique Values": data.nunique()
        })
        st.dataframe(details, use_container_width=True)
        st.subheader("Statistical Summary")
        st.dataframe(data.describe(include="all").transpose(), use_container_width=True)

    with tab2:
        st.subheader("Target Distribution")
        target_counts = data[target_col].value_counts().sort_index().rename_axis("Target").reset_index(name="Records")
        target_counts["Class"] = target_counts["Target"].map({
            0: "No Heart Disease", 1: "Heart Disease"
        })
        fig = px.bar(target_counts, x="Class", y="Records", color="Class", text="Records",
                     title="Target Class Distribution")
        st.plotly_chart(fig, use_container_width=True)

        selected_for_plot = [col for col in selected_features if col in data.columns]
        category_columns = get_category_columns(dataset_name, selected_for_plot)
        categorical_cols = [col for col in selected_for_plot if col in category_columns]
        numeric_cols = [col for col in selected_for_plot if col not in category_columns
                        and pd.api.types.is_numeric_dtype(data[col])]

        if numeric_cols:
            numeric_choice = st.selectbox("Choose a numerical feature", numeric_cols)
            fig = px.histogram(data, x=numeric_choice, color=target_col, marginal="box",
                               title=f"{numeric_choice} Distribution by Target")
            st.plotly_chart(fig, use_container_width=True)

        if categorical_cols:
            cat_choice = st.selectbox("Choose a categorical feature", categorical_cols)
            cat_data = data.groupby([cat_choice, target_col]).size().reset_index(name="Records")
            fig = px.bar(cat_data, x=cat_choice, y="Records", color=target_col,
                         barmode="group", title=f"{cat_choice} by Target")
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("Feature-wise Comparison with Target")
        if selected_for_plot:
            compare_feature = st.selectbox(
                "Select a feature to compare with target",
                selected_for_plot,
                key="target_compare_feature"
            )
            if compare_feature in category_columns:
                compare_data = data.groupby(
                    [compare_feature, target_col], dropna=False
                ).size().reset_index(name="Records")
                fig = px.bar(
                    compare_data, x=compare_feature, y="Records",
                    color=target_col, barmode="group",
                    title=f"{compare_feature} vs Heart Disease"
                )
            else:
                fig = px.box(
                    data, x=target_col, y=compare_feature, color=target_col,
                    title=f"{compare_feature} distribution by Heart Disease"
                )
            st.plotly_chart(fig, use_container_width=True)

    with tab3:
        st.subheader("Correlation Heatmap")
        numeric_data = data[selected_features + [target_col]].select_dtypes(include=np.number)
        if numeric_data.shape[1] >= 2:
            corr = numeric_data.corr()
            fig = px.imshow(corr, text_auto=".2f", aspect="auto",
                            color_continuous_scale="RdBu_r", title="Numerical Feature Correlation")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Correlation heatmap ke liye enough numerical columns nahi hain.")


def show_performance(results, selected_model):
    st.title("Model Performance")
    st.caption("Metrics are calculated from the selected dataset and feature configuration.")

    selected_result = results[selected_model]
    metrics = get_metrics(selected_result)

    cols = st.columns(4)
    for col, (name, value) in zip(cols, metrics.items()):
        col.metric(name, f"{value * 100:.2f}%")

    st.subheader(f"{selected_model} – Detailed Performance")
    train_acc = selected_result["train_accuracy"]
    test_acc = selected_result["test_accuracy"]
    fig = px.bar(
        pd.DataFrame({"Split": ["Training", "Testing"], "Accuracy": [train_acc, test_acc]}),
        x="Split", y="Accuracy", text_auto=".2%",
        title="Training vs Testing Accuracy", range_y=[0, 1]
    )
    st.plotly_chart(fig, use_container_width=True)

    y_test = selected_result["y_test"]
    y_pred = selected_result["test_pred"]
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    fig = px.imshow(cm, text_auto=True, x=["Predicted 0", "Predicted 1"],
                    y=["Actual 0", "Actual 1"], color_continuous_scale="Blues",
                    title="Confusion Matrix")
    st.plotly_chart(fig, use_container_width=True)

    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    report_df = pd.DataFrame(report).transpose()
    st.subheader("Classification Report")
    st.dataframe(report_df, use_container_width=True)

    st.subheader("Custom vs Scikit-learn Comparison")
    comparison_rows = []
    for name, result in results.items():
        m = get_metrics(result)
        comparison_rows.append({
            "Model": name,
            "Train Accuracy": result["train_accuracy"],
            "Test Accuracy": result["test_accuracy"],
            "Precision": m["Precision"],
            "Recall": m["Recall"],
            "F1-score": m["F1-score"]
        })
    comparison = pd.DataFrame(comparison_rows)
    st.dataframe(
        comparison.style.format({
            "Train Accuracy": "{:.2%}", "Test Accuracy": "{:.2%}",
            "Precision": "{:.2%}", "Recall": "{:.2%}", "F1-score": "{:.2%}"
        }),
        use_container_width=True, hide_index=True
    )
    comparison_long = comparison.melt(
        id_vars="Model",
        value_vars=["Train Accuracy", "Test Accuracy", "Precision", "Recall", "F1-score"],
        var_name="Metric", value_name="Score"
    )
    fig = px.bar(comparison_long, x="Metric", y="Score", color="Model",
                 barmode="group", title="Model Comparison", range_y=[0, 1])
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Actual vs Predicted")
    result_table = pd.DataFrame({
        "Actual": y_test.reset_index(drop=True),
        "Predicted": pd.Series(y_pred)
    })
    st.dataframe(result_table.head(30), use_container_width=True, hide_index=True)


def show_prediction(dataset_name, selected_model, data, selected_features, model_results):
    st.title("Make a Prediction")
    st.caption("Enter values for the selected features to get a model prediction.")

    target_col = DATASETS[dataset_name]["target"]
    model_result = model_results[selected_model]

    if not selected_features:
        st.warning("Kam se kam ek feature select karein.")
        return

    st.info(f"Dataset: **{dataset_name}** · Model: **{selected_model}** · Features: **{len(selected_features)}**")

    with st.form("prediction_form"):
        input_values = {}
        cols = st.columns(2)

        for index, feature in enumerate(selected_features):
            col = cols[index % 2]
            series = data[feature]
            with col:
                if feature in get_category_columns(dataset_name, selected_features):
                    options = get_input_options(data, feature)
                    if not options:
                        input_values[feature] = st.text_input(feature)
                    else:
                        input_values[feature] = st.selectbox(
                            f"{feature}",
                            options=options,
                            format_func=lambda value: str(value)
                        )
                elif pd.api.types.is_integer_dtype(series):
                    min_value = int(series.min())
                    max_value = int(series.max())
                    default_value = int(series.median())
                    input_values[feature] = st.number_input(
                        feature, min_value=min_value, max_value=max_value,
                        value=default_value, step=1
                    )
                else:
                    min_value = float(series.min())
                    max_value = float(series.max())
                    default_value = float(series.median())
                    input_values[feature] = st.number_input(
                        feature, min_value=min_value, max_value=max_value,
                        value=default_value, step=0.1, format="%.2f"
                    )

        submitted = st.form_submit_button("Predict", type="primary", use_container_width=True)

    if submitted:
        input_df = pd.DataFrame([input_values], columns=selected_features)
        try:
            if selected_model == "Scikit-learn Logistic Regression":
                prediction = model_result["model"].predict(input_df)
                probability = model_result["model"].predict_proba(input_df)[0]
            else:
                prediction, probability = predict_custom(
                    model_result, input_df, dataset_name, selected_features
                )
                probability = np.array([1 - float(probability[0]), float(probability[0])])

            predicted_class = int(prediction[0])
            positive_probability = float(probability[1])

            st.divider()
            if predicted_class == 1:
                st.error("Prediction: Heart Disease")
            else:
                st.success("Prediction: No Heart Disease")

            c1, c2 = st.columns(2)
            c1.metric("Predicted Class", predicted_class)
            c2.metric("Estimated Heart Disease Probability", f"{positive_probability * 100:.2f}%")
            st.progress(min(max(positive_probability, 0.0), 1.0))
            st.caption("Educational project only. This prediction is not a medical diagnosis.")
        except Exception as error:
            st.error(f"Prediction complete nahi ho paayi: {error}")

    st.warning(
        "Medical disclaimer: Ye application educational Machine Learning project hai. "
        "Iska result medical diagnosis ya doctor ki advice ka replacement nahi hai."
    )


# ---------------------------------------------------------
# Sidebar: navigation and global selections
# ---------------------------------------------------------
with st.sidebar:
    st.title("❤️ Heart Disease")
    selected_page = option_menu(
        menu_title="Navigation",
        options=["Overview", "Explore the Data", "Model Performance", "Make a Prediction"],
        icons=["house-door", "bar-chart-line", "speedometer2", "activity"],
        default_index=0,)

    st.divider()
    st.subheader("Dataset Selection")

    dataset_names = list(DATASETS.keys())
    dataset_default_index = dataset_names.index("2021 Combined Heart Disease Dataset")
    if "dataset_choice" not in st.session_state:
        st.session_state.dataset_choice = dataset_names[dataset_default_index]

    dataset_name = st.selectbox(
        "Select Dataset",
        dataset_names,
        key="dataset_choice"
    )

    data = load_dataset(dataset_name)
    target_col = DATASETS[dataset_name]["target"]
    available_features = [col for col in data.columns if col != target_col]

    # Dataset change hone par us dataset ke saare features default select hote hain
    previous_dataset = st.session_state.get("previous_dataset")
    if previous_dataset != dataset_name:
        st.session_state.selected_features = available_features.copy()
        st.session_state.pop("feature_multiselect", None)
        st.session_state.previous_dataset = dataset_name
    st.subheader("Select Features")

    if "selected_features" not in st.session_state:
        st.session_state.selected_features = available_features.copy()

    selected_features = st.multiselect(
        "Choose input columns",
        options=available_features,
        default=st.session_state.selected_features,
        key="feature_multiselect"
    )

    # Multiselect ka current selection session state mein save kar rahe hain
    st.session_state.selected_features = selected_features

    if not selected_features:
        st.warning("Prediction aur model training ke liye kam se kam ek feature select karein.")
        st.stop()

    st.caption(f"{len(selected_features)} of {len(available_features)} features selected")
    model_options = ["Scikit-learn Logistic Regression", "Custom Logistic Regression"]


# Current feature selection par dono models compare karte hain
feature_key = tuple(selected_features)
model_results = train_both_models(dataset_name, feature_key)
best_model = get_best_model(model_results)

config_signature = (dataset_name, feature_key)
if st.session_state.get("model_config_signature") != config_signature:
    st.session_state.model_choice = best_model
    st.session_state.model_config_signature = config_signature

with st.sidebar:
    st.divider()
    st.subheader("Model Selection")
    model_name = st.selectbox("Select Model", model_options, key="model_choice")

# Selected navigation page
# ---------------------------------------------------------
if selected_page == "Overview":
    show_overview(dataset_name, model_name, data, selected_features)

elif selected_page == "Explore the Data":
    show_explore(data, dataset_name, selected_features)

elif selected_page == "Model Performance":
    show_performance(model_results, model_name)

elif selected_page == "Make a Prediction":
    show_prediction(dataset_name, model_name, data, selected_features, model_results)
