from sklearn.tree import DecisionTreeRegressor
import numpy as np

# 1. Load dataset
X = np.array([[1], [2], [3], [4]])
y = np.array([2, 4, 6, 8])

# 2. Train model (Decision Tree)
model = DecisionTreeRegressor()
model.fit(X, y)

# 3. Print accuracy
print("Decision Tree Accuracy:", model.score(X, y))