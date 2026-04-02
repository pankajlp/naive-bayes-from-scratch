import numpy as np
from sklearn.datasets import load_iris
from src.naive_bayes import NaiveBayes

# Load dataset
data = load_iris()
X = data.data
y = data.target

# Train model
model = NaiveBayes()
model.fit(X, y)

# Predict
predictions = model.predict(X)

# Accuracy
accuracy = np.mean(predictions == y)
print("Accuracy:", accuracy)