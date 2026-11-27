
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
data = pd.read_csv("datasets/2021 – Combined Heart Disease Dataset.csv")

# Separate X and Y
X = data.drop("HeartDisease", axis=1)
Y = data["HeartDisease"]

# Replace invalid zero values with NaN
X["RestingBP"] = X["RestingBP"].replace(0, np.nan)
X["Cholesterol"] = X["Cholesterol"].replace(0, np.nan)

# Categorical columns
cat_cols = [
    "Sex",
    "ChestPainType",
    "RestingECG",
    "ExerciseAngina",
    "ST_Slope"
]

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
    "Age": 54,
    "Sex": "M",
    "ChestPainType": "NAP",
    "RestingBP": 150,
    "Cholesterol": 195,
    "FastingBS": 0,
    "RestingECG": "Normal",
    "MaxHR": 122,
    "ExerciseAngina": "N",
    "Oldpeak": 0.0,
    "ST_Slope": "Up"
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

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy * 100)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print(cm)
