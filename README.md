# Heart Disease Streamlit Dashboard

## Run
1. Extract the ZIP.
2. Install dependencies: `pip install -r requirements.txt`
3. Run: `streamlit run app.py`

## Structure
- `app.py`: dashboard navigation, selections and model dispatch.
- `model_pages/cleveland_sklearn.py`: 1988 Cleveland + Scikit-learn.
- `model_pages/cleveland_custom.py`: 1988 Cleveland + Custom Logistic Regression.
- `model_pages/combined_sklearn.py`: 2021 Combined + Scikit-learn.
- `model_pages/combined_custom.py`: 2021 Combined + Custom Logistic Regression.
- `model_pages/common.py`: shared preprocessing and training helper.
- `Logistic_class.py`: custom Logistic Regression implementation.
- `datasets/`: both CSV datasets.

The dashboard uses Streamlit's default theme. Light/Dark mode can be changed in Streamlit Settings.


## Original model implementations
The Streamlit model pages now call the training functions in `mymodel_code/`:
- `1988_Cleveland_Heart_Disease_Dataset.py` — original Scikit-learn pipeline for Cleveland
- `2021_Combined_Heart_Disease_Dataset.py` — original Scikit-learn pipeline for Combined
- `heart_1988.py` and `heart_2021.py` — custom models using `Logistic_class.py`
- The custom model wrappers use `datapreprocessing()`, `test_train_splits()`, `fit()`, and `predict()` from the original `Logistic_Regression` class.

The Streamlit pages and sidebar behavior are retained. The default dataset remains the 2021 Combined dataset, and all features are selected initially and after switching datasets.
