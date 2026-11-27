import pandas as pd
import numpy as np


class Logistic_Regression:
  def __init__(self):
    # Categorical columns ki mapping dictionary
    self.mappings = {}
    self.mean = None
    self.std = None

  # ---------------------------------------------- Train-Test Split -------------------------------------------
  def test_train_splits(self, data_x, data_y, train_size=0.8, random_state=42):
    # Data shuffle karke split karenge taaki target balance rahe
    combined = pd.concat([data_x, data_y], axis=1)
    shuffled = combined.sample(frac=1, random_state=random_state).reset_index(drop=True)

    target_col = data_y.name
    X_shuffled = shuffled.drop(target_col, axis=1)
    Y_shuffled = shuffled[target_col]

    split_index = int(len(shuffled) * train_size)

    x_train = X_shuffled.iloc[:split_index].reset_index(drop=True)
    x_test = X_shuffled.iloc[split_index:].reset_index(drop=True)
    y_train = Y_shuffled.iloc[:split_index].reset_index(drop=True)
    y_test = Y_shuffled.iloc[split_index:].reset_index(drop=True)

    return [x_train, x_test, y_train, y_test]

  # ---------------------------------------------- Find Categorical Columns -------------------------------------------
  def find_cat_cols(self, data):
    cat_cols = data.select_dtypes(include=['object', 'string']).columns
    return cat_cols.tolist()

  # ---------------------------------------------- Encoder -------------------------------------------
  def encoder(self, data, col_list=None):
    if col_list is None:
      col_list = self.cat_cols.tolist()

    # Mapping sirf first time banegi
    if not self.mappings:
      for col in col_list:
        T = sorted(data[col].unique())
        mapping = {}
        for i, V in enumerate(T):
          mapping[V] = i
        self.mappings[col] = mapping

    # Old mapping apply hogi
    for col in col_list:
      if col in data.columns and (data[col].dtype == object or str(data[col].dtype).startswith('str')):
        data[col] = data[col].map(self.mappings[col])

  # ---------------------------------------------- Super Encoder -------------------------------------------
  def datapreprocessing(self, data, target):
    target_column = target
    num_cols = data.select_dtypes(include=['int', 'float']).columns.drop(target_column, errors='ignore')
    self.cat_cols = data.select_dtypes(include=['object', 'string']).columns.drop(target_column, errors='ignore')

    data = data.dropna(subset=num_cols.tolist() + self.cat_cols.tolist() + [target_column])

    self.encoder(data)

    self.Data_X = data[num_cols.tolist() + self.cat_cols.tolist()]
    Data_y = data[target_column]

    return self.Data_X, Data_y

  # ---------------------------------------------- Fit (Batch Gradient Descent) -------------------------------------------
  def fit(self, x_train, y_train, learning_rate=0.0001, epochs=5000):
    # Feature scaling: every feature ko same scale par laate hain.
    self.mean = x_train.mean()
    self.std = x_train.std().replace(0, 1)
    X = (x_train - self.mean) / self.std
    X.insert(0, "intercept", 1)

    X = X.to_numpy(dtype=float)
    y = y_train.to_numpy(dtype=float)

    # Shuru me weights = 0
    self.A_cap = np.zeros(X.shape[1])

    for i in range(epochs):
      # Linear combination: z = X @ w
      z = X @ self.A_cap
      z = np.clip(z, -250, 250)

      # Sigmoid activation
      probability = 1 / (1 + np.exp(-z))

      # Error
      error = probability - y

      # Gradient
      gradient = (X.T @ error) / len(X)

      # Update coefficients
      self.A_cap = self.A_cap - learning_rate * gradient

    print("\n\t\tModel Training Completed\n")

  # ---------------------------------------------- Predict -------------------------------------------
  def predict(self, new_input):
    new_input = new_input.copy()

    # Categorical columns mapping
    if self.mappings:
      for col in self.mappings:
        if col in new_input.columns and (new_input[col].dtype == object or str(new_input[col].dtype).startswith('str')):
          new_input[col] = new_input[col].map(self.mappings[col])

    new_input = new_input[self.Data_X.columns]

    # Prediction ke liye training data wala hi scale use karo.
    if self.mean is not None and self.std is not None:
      new_input = (new_input - self.mean) / self.std

    new_input.insert(0, "intercept", 1)

    X = new_input.to_numpy(dtype=float)

    # Linear equation: z = X @ weights
    z = X @ self.A_cap
    z = np.clip(z, -250, 250)

    # Sigmoid function se probability
    self.estimated_probability = 1 / (1 + np.exp(-z))

    # Probability >= 0.5 to class 1, varna class 0
    prediction = (self.estimated_probability >= 0.5).astype(int)

    return prediction

  # ---------------------------------------------- Predict Proba -------------------------------------------
  def predict_proba(self, new_input):
    _ = self.predict(new_input)
    # returns 2D array [prob_0, prob_1]
    p1 = self.estimated_probability
    p0 = 1 - p1
    return np.column_stack([p0, p1])

  # ---------------------------------------------- MSE -------------------------------------------
  def MSE(self, y_test, y_pred):
    diff = y_test - y_pred
    sq = diff ** 2
    mse = sq.mean()
    return mse
