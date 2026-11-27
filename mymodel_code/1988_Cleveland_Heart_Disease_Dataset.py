
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix

# Load dataset
data = pd.read_csv("datasets/1988 – Cleveland Heart Disease Dataset.csv")

# Remove duplicate rows
data = data.drop_duplicates()

# Separate X and Y
X = data.drop("target", axis=1)
Y = data["target"]

# Categorical columns
cat_cols = ["cp", "restecg", "slope", "ca", "thal"]

# Numerical columns
num_cols = [col for col in X.columns if col not in cat_cols]

# Numerical preprocessing
num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical preprocessing
cat_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine preprocessing
preprocessor = ColumnTransformer([
    ("num", num_pipeline, num_cols),
    ("cat", cat_pipeline, cat_cols)
])

# Train test split
x_train, x_test, y_train, y_test = train_test_split(
    X, Y, test_size=0.2,
    random_state=42, stratify=Y
)

# Logistic Regression
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=2000))
])

model.fit(x_train, y_train)

mydata = {
    "age": 50,
    "sex": 0,
    "cp": 2,
    "trestbps": 120,
    "chol": 219,
    "fbs": 0,
    "restecg": 1,
    "thalach": 158,
    "exang": 0,
    "oldpeak": 1.6,
    "slope": 1,
    "ca": 0,
    "thal": 2
}
mydata = pd.DataFrame([mydata])
print(mydata)

new_prediction = model.predict(mydata)

print("New prediction : ", new_prediction)
print("Probability : ", model.predict_proba(mydata).tolist())


# ---------------------------------------------- Prediction -------------------------------------------


# Prediction
y_pred = model.predict(x_test)

print("Actual Values:")
print(y_test.values)

print("Predicted Values:")
print(y_pred)

# ---------------------------------------------- Model Performance (sklearn) -------------------------------------------
print("\n---------------- Model Performance ----------------")
# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy * 100)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print(cm)
