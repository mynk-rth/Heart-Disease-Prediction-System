import pandas as pd
import numpy as np
from Logistic_class import Logistic_Regression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report



#---------------------------------------------- Data Fetching -------------------------------------------
data = pd.read_csv(f"datasets/2021 – Combined Heart Disease Dataset.csv")
# print(data)
# print(data.columns)


#---------------------------------------------- Model -------------------------------------------
Model = Logistic_Regression()

Data_X, Data_Y = Model.datapreprocessing(data,"HeartDisease")                            # Data , target_column(data_Y column)

x_train,x_test,y_train,y_test = Model.test_train_splits(Data_X,Data_Y,0.8)  

Model.fit(x_train, y_train, learning_rate=0.1, epochs=2000)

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
Model.encoder(mydata)
print(mydata)

new_prediction = Model.predict(mydata)

print("New prediction : ", new_prediction)
print("Probability : ", Model.estimated_probability.tolist())


# ---------------------------------------------- Prediction -------------------------------------------

y_pred = Model.predict(x_test)
# print("Prediction of x_test : \n",y_pred)
# print(type(y_pred))


print("MSE : ",Model.MSE(y_test,y_pred))

# SHOW ACTUAL VS PREDICTED

result = pd.DataFrame({
    "Actual": y_test,
    "Predicted": y_pred
})

print("\nActual vs Predicted:")

print(result.head(10))


# ---------------------------------------------- Model Performance (sklearn) -------------------------------------------
accuracy = accuracy_score(y_test, y_pred)

# Dono print karne se pata chalta hai model overfit to nahi ho raha
train_pred = Model.predict(x_train)
train_acc = accuracy_score(y_train, train_pred)
test_acc = accuracy_score(y_test, y_pred)


conf_matrix = confusion_matrix(y_test, y_pred)
class_report = classification_report(y_test, y_pred, zero_division=0)

print("\n---------------- Model Performance ----------------")
print(f"Accuracy Score : {accuracy * 100:.2f}%\n")

print(f"Train Accuracy : {train_acc * 100:.2f}%")
print(f"Test Accuracy  : {test_acc * 100:.2f}%")

print("\nConfusion Matrix:")
print(conf_matrix)
print("\nClassification Report:")
print(class_report)











