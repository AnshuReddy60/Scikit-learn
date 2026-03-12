# Import libraries
import numpy as np
import pandas as pd

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

import joblib


# 1. Load Dataset
data = fetch_california_housing()

X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target


# 2. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# 3. Train Model
model = LinearRegression()
model.fit(X_train, y_train)


# 4. Evaluate Model
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)

print("Model trained successfully")
print("Mean Squared Error:", mse)


# 5. Save Model
joblib.dump(model, "linear_regression_model.pkl")

print("Model saved as linear_regression_model.pkl")


# 6. Load Saved Model
loaded_model = joblib.load("linear_regression_model.pkl")

print("Model loaded successfully")


# 7. Test Loaded Model
sample = X_test.iloc[:5]
prediction = loaded_model.predict(sample)

print("Predictions from loaded model:")
print(prediction)

#joblib is preferred over pickle for large NumPy arrays and sklearn models because it is faster and more efficient.