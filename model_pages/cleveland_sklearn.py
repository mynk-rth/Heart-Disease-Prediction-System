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

def show_overview(data, result):
    st.title("Heart Disease Prediction")
    st.caption("1988 Cleveland Heart Disease Dataset • Scikit-learn Logistic Regression")
    for column, (label, value) in zip(st.columns(4), [("Records", len(data)), ("Features", len(data.columns) - 1), ("Selected", len(result["features"])), ("Test accuracy", f"{result['test_accuracy']:.2%}")]): column.metric(label, value)
    st.subheader("Dataset Overview")
    st.write("This Cleveland dataset has 303 patient records and 13 clinical features. `target` is the target: 0 means no heart disease and 1 means heart disease.")
    st.subheader("Scikit-learn Model")
    st.write("Duplicate records are removed. Numerical values are imputed and standardized, while coded categorical values are imputed and one-hot encoded before Logistic Regression training.")
    st.dataframe(pd.DataFrame({"Feature": result["features"], "Data type": [str(data[c].dtype) for c in result["features"]], "Example values": [", ".join(map(str, data[c].dropna().unique()[:5])) for c in result["features"]]}), use_container_width=True, hide_index=True)
    st.info("Educational project only — not a medical diagnosis.")

def show_explore(data, result):
    st.title("Explore the Data")
    preview, distributions, relationships = st.tabs(["Preview", "Distributions", "Relationships"])
    with preview:
        st.dataframe(data.head(15), use_container_width=True)
        st.dataframe(pd.DataFrame({"Data type": data.dtypes.astype(str), "Missing values": data.isna().sum(), "Unique values": data.nunique()}), use_container_width=True)
        st.dataframe(data[result["features"]].describe(include="all").transpose(), use_container_width=True)
    with distributions:
        counts = data[TARGET].value_counts().sort_index().rename_axis("Target").reset_index(name="Records")
        counts["Class"] = counts["Target"].map({0: "No Heart Disease", 1: "Heart Disease"})
        st.plotly_chart(px.bar(counts, x="Class", y="Records", color="Class", text="Records", title="Target distribution"), use_container_width=True)
        feature = st.selectbox("Choose a feature", result["features"], key="cleveland_sklearn_distribution")
        if feature in CATEGORICAL:
            grouped = data.groupby([feature, TARGET]).size().reset_index(name="Records")
            figure = px.bar(grouped, x=feature, y="Records", color=TARGET, barmode="group")
        else: figure = px.histogram(data, x=feature, color=TARGET, marginal="box")
        st.plotly_chart(figure, use_container_width=True)
    with relationships:
        numeric = data[result["features"] + [TARGET]].select_dtypes(include=np.number)
        if numeric.shape[1] > 1: st.plotly_chart(px.imshow(numeric.corr(), text_auto=".2f", aspect="auto", color_continuous_scale="RdBu_r"), use_container_width=True)

def show_performance(result):
    st.title("Model Performance")
    actual, predicted = result["y_test"], result["test_pred"]
    metrics = {"Accuracy": accuracy_score(actual, predicted), "Precision": precision_score(actual, predicted, zero_division=0), "Recall": recall_score(actual, predicted, zero_division=0), "F1-score": f1_score(actual, predicted, zero_division=0)}
    for column, (label, value) in zip(st.columns(4), metrics.items()): column.metric(label, f"{value:.2%}")
    split = pd.DataFrame({"Split": ["Training", "Testing"], "Accuracy": [result["train_accuracy"], result["test_accuracy"]]})
    st.plotly_chart(px.bar(split, x="Split", y="Accuracy", text_auto=".2%", range_y=[0, 1], title="Training vs testing accuracy"), use_container_width=True)
    matrix = confusion_matrix(actual, predicted, labels=[0, 1])
    st.plotly_chart(px.imshow(matrix, text_auto=True, x=["Predicted 0", "Predicted 1"], y=["Actual 0", "Actual 1"], color_continuous_scale="Blues", title="Confusion matrix"), use_container_width=True)
    st.dataframe(pd.DataFrame(classification_report(actual, predicted, output_dict=True, zero_division=0)).transpose(), use_container_width=True)

def show_prediction(data, result):
    st.title("Make a Prediction")
    with st.form("cleveland_sklearn_prediction"):
        values, columns = {}, st.columns(2)
        for index, feature in enumerate(result["features"]):
            series = data[feature]
            with columns[index % 2]:
                if feature in CATEGORICAL: values[feature] = st.selectbox(feature, sorted(series.dropna().unique().tolist()))
                elif pd.api.types.is_integer_dtype(series): values[feature] = st.number_input(feature, int(series.min()), int(series.max()), int(series.median()), step=1)
                else: values[feature] = st.number_input(feature, float(series.min()), float(series.max()), float(series.median()), step=0.1)
        submitted = st.form_submit_button("Predict", type="primary", use_container_width=True)
    if submitted:
        input_data = pd.DataFrame([values], columns=result["features"])
        prediction, probability = int(result["model"].predict(input_data)[0]), float(result["model"].predict_proba(input_data)[0][1])
        (st.error if prediction else st.success)("Prediction: Heart Disease" if prediction else "Prediction: No Heart Disease")
        st.metric("Estimated heart disease probability", f"{probability:.2%}")
        st.progress(min(max(probability, 0.0), 1.0))
    st.warning("Educational project only — consult a qualified clinician for medical advice.")

def render(data, selected_features, section):
    result = train_model(data, selected_features)
    if section == "Overview": show_overview(data, result)
    elif section == "Explore the Data": show_explore(data, result)
    elif section == "Model Performance": show_performance(result)
    else: show_prediction(data, result)
