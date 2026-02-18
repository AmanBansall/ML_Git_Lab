# model.py - Simple Linear Regression
from sklearn.linear_model import LinearRegression
import numpy as np

# 1. Load dataset (Dummy data)
X = X / 10.0  # Feature Scaling added
X = np.array([[1], [2], [3], [4]])
y = np.array([2, 4, 6, 8])

# 2. Train model
model = LinearRegression()
model.fit(X, y)

# 3. Print accuracy
print("Model Accuracy:", model.score(X, y))