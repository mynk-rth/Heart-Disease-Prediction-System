"""1988 Cleveland dataset - complete Scikit-learn Logistic Regression Streamlit page."""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "target"
CATEGORICAL = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]

def train_model(data, selected_features):
    frame = data[selected_features + [TARGET]].drop_duplicates().copy()
    x_train, x_test, y_train, y_test = train_test_split(frame[selected_features], frame[TARGET], test_size=0.2, random_state=42, stratify=frame[TARGET])
    cat_cols = [c for c in CATEGORICAL if c in selected_features]
    num_cols = [c for c in selected_features if c not in cat_cols]
    preprocessor = ColumnTransformer([("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num_cols), ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", OneHotEncoder(handle_unknown="ignore"))]), cat_cols)])
    model = Pipeline([("preprocessor", preprocessor), ("classifier", LogisticRegression(max_iter=2000))])
    model.fit(x_train, y_train)
    test_pred, train_pred = model.predict(x_test), model.predict(x_train)
    return {"model": model, "features": selected_features, "y_test": y_test, "test_pred": test_pred, "train_accuracy": accuracy_score(y_train, train_pred), "test_accuracy": accuracy_score(y_test, test_pred)}

DATASET_NAME = "1988 Cleveland Heart Disease Dataset"
MODEL_NAME = "Scikit-learn Logistic Regression"
DATASET_INFO = {
    "positive": "Heart Disease",
    "negative": "No Heart Disease",
    "source": "https://www.kaggle.com/datasets/ronitf/heart-disease-uci",
    "uci": "https://archive.ics.uci.edu/dataset/45/heart+disease",
    "description": "The Cleveland subset contains 303 patient records and 13 input features.",
}
FEATURE_DESCRIPTIONS = {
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

def show_overview(data, result):
    target_col = TARGET

    st.title("Heart Disease Prediction")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Records", f"{data.shape[0]:,}")
    c2.metric("Total Columns", data.shape[1])
    c3.metric("Input Features", len(data.columns) - 1)
    c4.metric("Selected Features", len(result["features"]))

    st.subheader("Selected Dataset")
    st.write(DATASET_INFO["description"])
    st.write(f"**Dataset:** {DATASET_NAME}")
    st.write(f"**Target column:** `{target_col}`")
    st.write(f"**Target meaning:** 0 = {DATASET_INFO['negative']} | 1 = {DATASET_INFO['positive']}")
    st.write(f"**Selected model:** {MODEL_NAME}")
    st.write(f"**Dataset source:** [Open Kaggle dataset]({DATASET_INFO['source']})")
    if DATASET_INFO["uci"]:
        st.write(f"**UCI Repository:** [Open UCI source]({DATASET_INFO['uci']})")

    st.subheader("Dataset Overview")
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


def show_explore(data, result):
    st.title("Explore the Data")

    target_col = TARGET
    selected_features = result["features"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", data.shape[0])
    c2.metric("Columns", data.shape[1])
    c3.metric("Duplicate Rows", int(data.duplicated().sum()))
    c4.metric("Selected Features", len(result["features"]))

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
        category_columns = [col for col in CATEGORICAL if col in selected_for_plot]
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
            st.info("There are not enough numerical columns for a correlation heatmap.")


def show_performance(result):
    st.title("Model Performance")

    y_test = result["y_test"]
    y_pred = result["test_pred"]
    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1-score": f1_score(y_test, y_pred, zero_division=0)
    }

    cols = st.columns(4)
    for col, (name, value) in zip(cols, metrics.items()):
        col.metric(name, f"{value * 100:.2f}%")

    st.subheader(f"{MODEL_NAME} – Detailed Performance")
    train_acc = result["train_accuracy"]
    test_acc = result["test_accuracy"]
    fig = px.bar(
        pd.DataFrame({"Split": ["Training", "Testing"], "Accuracy": [train_acc, test_acc]}),
        x="Split", y="Accuracy", text_auto=".2%",
        title="Training vs Testing Accuracy", range_y=[0, 1]
    )
    st.plotly_chart(fig, use_container_width=True)

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    fig = px.imshow(cm, text_auto=True, x=["Predicted 0", "Predicted 1"],
                    y=["Actual 0", "Actual 1"], color_continuous_scale="Blues",
                    title="Confusion Matrix")
    st.plotly_chart(fig, use_container_width=True)

    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    report_df = pd.DataFrame(report).transpose()
    st.subheader("Classification Report")
    st.dataframe(report_df, use_container_width=True)

    st.subheader("Actual vs Predicted")
    result_table = pd.DataFrame({
        "Actual": pd.Series(y_test).reset_index(drop=True),
        "Predicted": pd.Series(np.asarray(y_pred))
    })
    st.dataframe(result_table.head(30), use_container_width=True, hide_index=True)


def show_prediction(data, result):
    st.title("Make a Prediction")

    selected_features = result["features"]
    if not selected_features:
        st.warning("Please select at least one input feature.")
        return

    st.info(f"Dataset: **{DATASET_NAME}** · Model: **{MODEL_NAME}** · Features: **{len(selected_features)}**")

    with st.form("cleveland_sklearn_prediction"):
        values = {}
        cols = st.columns(2)

        for index, feature in enumerate(selected_features):
            col = cols[index % 2]
            series = data[feature]
            with col:
                if feature in CATEGORICAL:
                    options = sorted(series.dropna().unique().tolist())
                    if not options:
                        values[feature] = st.text_input(feature)
                    else:
                        values[feature] = st.selectbox(
                            f"{feature}",
                            options=options,
                            format_func=lambda value: str(value)
                        )
                elif pd.api.types.is_integer_dtype(series):
                    values[feature] = st.number_input(
                        feature, min_value=int(series.min()), max_value=int(series.max()),
                        value=int(series.median()), step=1
                    )
                else:
                    values[feature] = st.number_input(
                        feature, min_value=float(series.min()), max_value=float(series.max()),
                        value=float(series.median()), step=0.1, format="%.2f"
                    )

        submitted = st.form_submit_button("Predict", type="primary", use_container_width=True)

    if submitted:
        try:
            input_data = pd.DataFrame([values], columns=result["features"])
            prediction = int(result["model"].predict(input_data)[0])
            probability = float(result["model"].predict_proba(input_data)[0][1])
            st.divider()
            if prediction:
                st.error("Prediction: Heart Disease")
            else:
                st.success("Prediction: No Heart Disease")

            c1, c2 = st.columns(2)
            c1.metric("Predicted Class", prediction)
            c2.metric("Estimated Heart Disease Probability", f"{probability * 100:.2f}%")
            st.progress(min(max(probability, 0.0), 1.0))
            st.caption("Educational project only. This prediction is not a medical diagnosis.")
        except Exception as error:
            st.error(f"Prediction could not be completed: {error}")

    st.warning(
        "Medical disclaimer: This application is an educational Machine Learning project. "
        "Its result is not a medical diagnosis or a substitute for a doctor's advice."
    )


def render(data, selected_features, section):
    result = train_model(data, selected_features)
    if section == "Overview": show_overview(data, result)
    elif section == "Explore the Data": show_explore(data, result)
    elif section == "Model Performance": show_performance(result)
    else: show_prediction(data, result)
