import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score
from .Logistic_class import Logistic_Regression

TARGET = "HeartDisease"
CATEGORICAL_COLUMNS = ['Sex', 'ChestPainType', 'RestingECG', 'ExerciseAngina', 'ST_Slope']
ZERO_AS_MISSING = ['RestingBP', 'Cholesterol']

def train_model(data, selected_features):
    if not selected_features:
        raise ValueError("Select at least one feature.")

    # Selected features ko original custom class ke preprocessing flow mein dena
    X = data[selected_features].copy()
    y = data[TARGET].copy()
    for column in ZERO_AS_MISSING:
        if column in X.columns:
            X[column] = X[column].replace(0, np.nan)

    categorical_columns = [col for col in selected_features if col in CATEGORICAL_COLUMNS]
    numerical_columns = [col for col in selected_features if col not in categorical_columns]
    transformers = []
    if numerical_columns:
        transformers.append(("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median"))
        ]), numerical_columns))
    if categorical_columns:
        transformers.append(("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical_columns))
    preprocessor = ColumnTransformer(transformers)

    # Categorical columns ko one-hot karke original Logistic_Regression class ko dena
    transformed = preprocessor.fit_transform(X)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    feature_names = preprocessor.get_feature_names_out()
    prepared_data = pd.DataFrame(transformed, columns=feature_names)
    prepared_data[TARGET] = y.reset_index(drop=True)

    model = Logistic_Regression()
    Data_X, Data_Y = model.datapreprocessing(prepared_data, TARGET)
    x_train, x_test, y_train, y_test = model.test_train_splits(
        Data_X, Data_Y, train_size=0.8, random_state=42
    )
    model.fit(x_train, y_train, learning_rate=0.0001, epochs=5000)

    train_predictions = model.predict(x_train)
    test_predictions = model.predict(x_test)

    return {
        "model": model,
        "preprocessor": preprocessor,
        "train_pred": train_predictions,
        "test_pred": test_predictions,
        "train_accuracy": accuracy_score(y_train, train_predictions),
        "test_accuracy": accuracy_score(y_test, test_predictions),
        "y_train": y_train,
        "y_test": y_test,
        "X_train": x_train,
        "X_test": x_test
    }
