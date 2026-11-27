"""Complete Streamlit page: 2021 Combined dataset with the custom model."""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_score, recall_score, f1_score
from mymodel_code.Logistic_class import Logistic_Regression

TARGET = "HeartDisease"
CATEGORICAL = ["Sex", "ChestPainType", "FastingBS", "RestingECG", "ExerciseAngina", "ST_Slope"]

def train_model(data, selected_features):
    model = Logistic_Regression()
    x, y = model.datapreprocessing(data[selected_features + [TARGET]].dropna().copy(), TARGET)
    x_train, x_test, y_train, y_test = model.test_train_splits(x, y, 0.8, random_state=42)
    model.fit(x_train, y_train, learning_rate=0.1, epochs=2000)
    test_pred, train_pred = model.predict(x_test), model.predict(x_train)
    return {"model": model, "features": selected_features, "actual": y_test, "predicted": test_pred, "train_accuracy": accuracy_score(y_train, train_pred), "test_accuracy": accuracy_score(y_test, test_pred)}

def show_overview(data, result):
    st.title("Heart Disease Prediction")
    st.caption("2021 Combined Dataset - Custom Logistic Regression")
    for col, (name, value) in zip(st.columns(4), [("Records", len(data)), ("Features", len(data.columns)-1), ("Selected", len(result["features"])), ("Accuracy", f"{result['test_accuracy']:.2%}")]): col.metric(name, value)
    st.subheader("Overview")
    st.write("918 patient records and 11 clinical features. `HeartDisease`: 0 = No Heart Disease, 1 = Heart Disease.")
    st.write("This is the custom Batch Gradient Descent Logistic Regression model. Features are standardized using the training mean and standard deviation.")
    st.dataframe(pd.DataFrame({"Feature": result["features"], "Type": [str(data[c].dtype) for c in result["features"]], "Example": [", ".join(map(str, data[c].dropna().unique()[:5])) for c in result["features"]]}), hide_index=True, use_container_width=True)

def show_explore(data, result):
    st.title("Explore the Data")
    first, second, third = st.tabs(["Preview", "Distributions", "Relationships"])
    with first:
        st.dataframe(data.head(15), use_container_width=True)
        st.dataframe(pd.DataFrame({"Data type": data.dtypes.astype(str), "Missing": data.isna().sum(), "Unique": data.nunique()}), use_container_width=True)
        st.dataframe(data[result["features"]].describe(include="all").transpose(), use_container_width=True)
    with second:
        counts = data[TARGET].value_counts().sort_index().rename_axis("Target").reset_index(name="Records")
        st.plotly_chart(px.bar(counts, x="Target", y="Records", color="Target", title="Target distribution"), use_container_width=True)
        feature = st.selectbox("Choose a feature", result["features"], key="combined_custom_feature")
        if feature in CATEGORICAL:
            chart = px.bar(data.groupby([feature, TARGET]).size().reset_index(name="Records"), x=feature, y="Records", color=TARGET, barmode="group")
        else: chart = px.histogram(data, x=feature, color=TARGET, marginal="box")
        st.plotly_chart(chart, use_container_width=True)
    with third:
        numeric = data[result["features"] + [TARGET]].select_dtypes(include=np.number)
        if numeric.shape[1] > 1: st.plotly_chart(px.imshow(numeric.corr(), text_auto=".2f", aspect="auto", color_continuous_scale="RdBu_r"), use_container_width=True)

def show_performance(result):
    st.title("Model Performance")
    actual, predicted = result["actual"], result["predicted"]
    values = {"Accuracy": accuracy_score(actual, predicted), "Precision": precision_score(actual, predicted, zero_division=0), "Recall": recall_score(actual, predicted, zero_division=0), "F1-score": f1_score(actual, predicted, zero_division=0)}
    for col, (name, value) in zip(st.columns(4), values.items()): col.metric(name, f"{value:.2%}")
    st.plotly_chart(px.bar(pd.DataFrame({"Split": ["Training", "Testing"], "Accuracy": [result["train_accuracy"], result["test_accuracy"]]}), x="Split", y="Accuracy", text_auto=".2%", range_y=[0, 1]), use_container_width=True)
    st.plotly_chart(px.imshow(confusion_matrix(actual, predicted), text_auto=True, x=["Predicted 0", "Predicted 1"], y=["Actual 0", "Actual 1"], title="Confusion Matrix"), use_container_width=True)
    st.dataframe(pd.DataFrame(classification_report(actual, predicted, output_dict=True, zero_division=0)).transpose(), use_container_width=True)

def show_prediction(data, result):
    st.title("Make a Prediction")
    with st.form("combined_custom_form"):
        values, columns = {}, st.columns(2)
        for i, feature in enumerate(result["features"]):
            series = data[feature]
            with columns[i % 2]:
                if feature in CATEGORICAL: values[feature] = st.selectbox(feature, sorted(series.dropna().unique().tolist()))
                elif pd.api.types.is_integer_dtype(series): values[feature] = st.number_input(feature, int(series.min()), int(series.max()), int(series.median()), step=1)
                else: values[feature] = st.number_input(feature, float(series.min()), float(series.max()), float(series.median()), step=0.1)
        submitted = st.form_submit_button("Predict", type="primary")
    if submitted:
        prediction = int(result["model"].predict(pd.DataFrame([values]))[0]); probability = float(result["model"].estimated_probability[0])
        (st.error if prediction else st.success)("Prediction: Heart Disease" if prediction else "Prediction: No Heart Disease")
        st.metric("Heart disease probability", f"{probability:.2%}")
    st.warning("Educational project only; this is not a medical diagnosis.")

def render(data, selected_features, section):
    result = train_model(data, selected_features)
    if section == "Overview": show_overview(data, result)
    elif section == "Explore the Data": show_explore(data, result)
    elif section == "Model Performance": show_performance(result)
    else: show_prediction(data, result)
