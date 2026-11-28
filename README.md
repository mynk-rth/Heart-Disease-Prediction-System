# Heart Disease Prediction System

A Streamlit dashboard for exploring two heart-disease datasets and comparing custom and Scikit-learn Logistic Regression models.

## Features

- Choose between the 2021 Combined dataset and the 1988 Cleveland dataset.
- Select the input features used for training and prediction.
- Compare custom Logistic Regression with Scikit-learn Logistic Regression.
- Explore dataset previews, distributions, correlations, and missing values.
- Review accuracy, precision, recall, F1-score, confusion matrices, and classification reports.
- Enter feature values to generate an educational prediction and estimated probability.

> **Medical disclaimer:** This project is for education and machine-learning practice only. Its predictions are not a medical diagnosis and must not replace advice from a qualified healthcare professional.

## Requirements

- Python 3.10 or newer
- Packages listed in [`requirements.txt`](requirements.txt)

## Installation and running

Create and activate a virtual environment, then install the dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Start the dashboard from the project root:

```powershell
streamlit run app.py
```

## Project structure

```text
Heart project/
├── app.py                         # Streamlit entry point and dataset/model selection
├── datasets/                      # CSV files used by the dashboard
├── model_pages/                   # Streamlit pages for each dataset/model combination
│   ├── cleveland_custom.py        # 1988 Cleveland + custom Logistic Regression
│   ├── cleveland_sklearn.py       # 1988 Cleveland + Scikit-learn
│   ├── combined_custom.py         # 2021 Combined + custom Logistic Regression
│   └── combined_sklearn.py        # 2021 Combined + Scikit-learn
├── mymodel_code/                  # Custom model implementation and dataset helpers
│   └── Logistic_class.py
├── requirements.txt
└── README.md
```

## Datasets

- **2021 Combined Heart Disease Dataset:** 918 records with the `HeartDisease` target column. Source: [Kaggle](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction).
- **1988 Cleveland Heart Disease Dataset:** 303 records with the `target` column. Sources: [Kaggle](https://www.kaggle.com/datasets/ronitf/heart-disease-uci) and [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/45/heart+disease).

The dashboard handles preprocessing, missing values, categorical encoding, feature scaling, model training, evaluation, and prediction within the selected model page.
