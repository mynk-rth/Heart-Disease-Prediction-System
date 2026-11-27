"""Complete Streamlit page: 2021 Combined dataset with Scikit-learn."""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "HeartDisease"
CATEGORICAL = ["Sex", "ChestPainType", "FastingBS", "RestingECG", "ExerciseAngina", "ST_Slope"]

def train_model(data, selected_features):
    x, y = data[selected_features], data[TARGET]
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)
    cats = [c for c in CATEGORICAL if c in selected_features]; nums = [c for c in selected_features if c not in cats]
    processor = ColumnTransformer([("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), nums), ("category", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", OneHotEncoder(handle_unknown="ignore"))]), cats)])
    model = Pipeline([("preprocessor", processor), ("classifier", LogisticRegression(max_iter=2000))])
    model.fit(x_train, y_train); test_pred, train_pred = model.predict(x_test), model.predict(x_train)
    return {"model": model, "features": selected_features, "actual": y_test, "predicted": test_pred, "train_accuracy": accuracy_score(y_train, train_pred), "test_accuracy": accuracy_score(y_test, test_pred)}

def show_overview(data, result):
    st.title("Heart Disease Prediction"); st.caption("2021 Combined Dataset - Scikit-learn Logistic Regression")
    for col, (name, value) in zip(st.columns(4), [("Records", len(data)), ("Features", len(data.columns)-1), ("Selected", len(result["features"])), ("Accuracy", f"{result['test_accuracy']:.2%}")]): col.metric(name, value)
    st.subheader("Overview"); st.write("918 patient records and 11 clinical features. `HeartDisease`: 0 = No Heart Disease, 1 = Heart Disease.")
    st.write("Numerical values are imputed and standardized; categorical values are imputed and one-hot encoded before Logistic Regression training.")
    st.dataframe(pd.DataFrame({"Feature": result["features"], "Type": [str(data[c].dtype) for c in result["features"]], "Example": [", ".join(map(str, data[c].dropna().unique()[:5])) for c in result["features"]]}), hide_index=True, use_container_width=True)

def show_explore(data, result):
    st.title("Explore the Data"); preview, plots, corr = st.tabs(["Preview", "Distributions", "Relationships"])
    with preview:
        st.dataframe(data.head(15), use_container_width=True); st.dataframe(pd.DataFrame({"Data type": data.dtypes.astype(str), "Missing": data.isna().sum(), "Unique": data.nunique()}), use_container_width=True)
    with plots:
        st.plotly_chart(px.bar(data[TARGET].value_counts().rename_axis("Target").reset_index(name="Records"), x="Target", y="Records", title="Target distribution"), use_container_width=True)
        feature = st.selectbox("Choose a feature", result["features"], key="combined_sklearn_feature")
        chart = px.bar(data.groupby([feature, TARGET]).size().reset_index(name="Records"), x=feature, y="Records", color=TARGET, barmode="group") if feature in CATEGORICAL else px.histogram(data, x=feature, color=TARGET, marginal="box")
        st.plotly_chart(chart, use_container_width=True)
    with corr:
        numeric = data[result["features"] + [TARGET]].select_dtypes(include=np.number)
        if numeric.shape[1] > 1: st.plotly_chart(px.imshow(numeric.corr(), text_auto=".2f", aspect="auto", color_continuous_scale="RdBu_r"), use_container_width=True)

def show_performance(result):
    st.title("Model Performance"); actual, predicted = result["actual"], result["predicted"]
    for col, (name, value) in zip(st.columns(4), {"Accuracy": accuracy_score(actual,predicted), "Precision": precision_score(actual,predicted,zero_division=0), "Recall": recall_score(actual,predicted,zero_division=0), "F1-score": f1_score(actual,predicted,zero_division=0)}.items()): col.metric(name, f"{value:.2%}")
    st.plotly_chart(px.bar(pd.DataFrame({"Split":["Training","Testing"],"Accuracy":[result["train_accuracy"],result["test_accuracy"]]}), x="Split",y="Accuracy", text_auto=".2%",range_y=[0,1]),use_container_width=True)
    st.plotly_chart(px.imshow(confusion_matrix(actual,predicted),text_auto=True,title="Confusion Matrix"),use_container_width=True); st.dataframe(pd.DataFrame(classification_report(actual,predicted,output_dict=True,zero_division=0)).transpose(),use_container_width=True)

def show_prediction(data, result):
    st.title("Make a Prediction")
    with st.form("combined_sklearn_form"):
        values, columns = {}, st.columns(2)
        for i, feature in enumerate(result["features"]):
            series=data[feature]
            with columns[i%2]:
                if feature in CATEGORICAL: values[feature]=st.selectbox(feature,sorted(series.dropna().unique().tolist()))
                elif pd.api.types.is_integer_dtype(series): values[feature]=st.number_input(feature,int(series.min()),int(series.max()),int(series.median()),step=1)
                else: values[feature]=st.number_input(feature,float(series.min()),float(series.max()),float(series.median()),step=0.1)
        submitted=st.form_submit_button("Predict",type="primary")
    if submitted:
        row=pd.DataFrame([values]); prediction=int(result["model"].predict(row)[0]); probability=float(result["model"].predict_proba(row)[0][1])
        (st.error if prediction else st.success)("Prediction: Heart Disease" if prediction else "Prediction: No Heart Disease"); st.metric("Heart disease probability",f"{probability:.2%}")
    st.warning("Educational project only; this is not a medical diagnosis.")

def render(data, selected_features, section):
    result=train_model(data,selected_features)
    if section=="Overview": show_overview(data,result)
    elif section=="Explore the Data": show_explore(data,result)
    elif section=="Model Performance": show_performance(result)
    else: show_prediction(data,result)
