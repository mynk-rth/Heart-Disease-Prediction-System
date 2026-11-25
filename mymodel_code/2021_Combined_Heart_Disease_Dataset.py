import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score

TARGET = "HeartDisease"
CATEGORICAL_COLUMNS = ['Sex', 'ChestPainType', 'RestingECG', 'ExerciseAngina', 'ST_Slope']
ZERO_AS_MISSING = ['RestingBP', 'Cholesterol']

def train_model(data, selected_features):
    if not selected_features:
        raise ValueError("Select at least one feature.")
    X = data[selected_features].copy()
    y = data[TARGET].copy()

    for column in ZERO_AS_MISSING:
        if column in X.columns:
            X[column] = X[column].replace(0, np.nan)

    categorical_columns = [col for col in selected_features if col in CATEGORICAL_COLUMNS]
    numerical_columns = [col for col in selected_features if col not in categorical_columns]

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    transformers = []
    if numerical_columns:
        transformers.append(("num", numerical_pipeline, numerical_columns))
    if categorical_columns:
        transformers.append(("cat", categorical_pipeline, categorical_columns))

    preprocessor = ColumnTransformer(transformers)
    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=2000))
    ])
    model.fit(x_train, y_train)
    train_pred = model.predict(x_train)
    test_pred = model.predict(x_test)

    return {
        "model": model,
        "preprocessor": model.named_steps["preprocessor"],
        "train_pred": train_pred,
        "test_pred": test_pred,
        "train_accuracy": accuracy_score(y_train, train_pred),
        "test_accuracy": accuracy_score(y_test, test_pred),
        "y_train": y_train,
        "y_test": y_test,
        "X_train": x_train,
        "X_test": x_test
    }
