import pandas as pd
import numpy as np


class Logistic_Regression:
  def __init__(self):
    self.mappings = {}
    self.mean = None
    self.std = None

  # ---------------------------------------------- Train-Test Split -------------------------------------------
  def test_train_splits(self, data_x, data_y, train_size=0.8, random_state=42):
    # Data shuffle karke train aur test me split karna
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
  def datapreprocessing(self, data, target, categorical_columns=None):
    target_column = target
    num_cols = data.select_dtypes(include=['int', 'float']).columns.drop(target_column, errors='ignore')
    self.cat_cols = data.select_dtypes(include=['object', 'string']).columns.drop(target_column, errors='ignore')
    # Cleveland jaise datasets mein categories numeric codes mein hoti hain.
    if categorical_columns is not None:
      self.cat_cols = pd.Index([col for col in categorical_columns if col in data.columns and col != target_column])
      num_cols = num_cols.drop(self.cat_cols, errors='ignore')
    
    data = data.dropna(subset=num_cols.tolist() + self.cat_cols.tolist() + [target_column])

    self.encoder(data)

    self.Data_X = data[num_cols.tolist() + self.cat_cols.tolist()]
    Data_y = data[target_column]

    return self.Data_X, Data_y


  # ---------------------------------------------- Fit (Batch Gradient Descent) -------------------------------------------
  def fit(self, x_train, y_train, learning_rate=0.1, epochs=2000):
    # Feature Scaling: (X - mean) / std
    self.mean = x_train.mean()
    self.std = x_train.std().replace(0, 1)
    X = (x_train - self.mean) / self.std

    X.insert(0, "intercept", 1)

    X = X.to_numpy(dtype=float)
    y = y_train.to_numpy(dtype=float)

    # Initially coefficients = 0
    self.A_cap = np.zeros(X.shape[1])

    for i in range(epochs):
      # Linear equation
      z = X @ self.A_cap
      z = np.clip(z, -250, 250)

      # Sigmoid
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

    # Agar input me text categories hain to encode karna
    if self.mappings:
      for col in self.mappings:
        if col in new_input.columns and (new_input[col].dtype == object or str(new_input[col].dtype).startswith('str')):
          new_input[col] = new_input[col].map(self.mappings[col])

    new_input = new_input[self.Data_X.columns]

    # Feature Scaling: Training data ke mean aur std se scale karna
    if self.mean is not None and self.std is not None:
      new_input = (new_input - self.mean) / self.std

    new_input.insert(0, "intercept", 1)

    X = new_input.to_numpy(dtype=float)

    # Linear equation: z = X @ weights
    z = X @ self.A_cap
    z = np.clip(z, -250, 250)

    # Sigmoid function se probability nikalna
    self.estimated_probability = 1 / (1 + np.exp(-z))

    # Probability >= 0.5 to class 1, varna class 0
    prediction = (self.estimated_probability >= 0.5).astype(int)

    return prediction


  # ---------------------------------------------- MSE -------------------------------------------
  def MSE(self, y_test, y_pred):
    diff = y_test - y_pred
    sq = diff ** 2
    mse = sq.mean()
    return mse
