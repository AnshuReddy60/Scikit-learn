import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression

# Dataset
X = np.array([
    [2,7],[3,6],[4,6],[5,5],[6,5],
    [7,4],[8,4],[9,3],[10,3]
])

y = np.array([40,45,50,55,65,70,80,85,95])

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X,y,test_size=0.2,random_state=42
)

# Model
model = LinearRegression()

# Train
model.fit(X_train,y_train)

# Predict
pred = model.predict(X_test)

print("Predictions:",pred)

# Cross validation
scores = cross_val_score(model,X,y,cv=3)

print("CV scores:",scores)
print("Average:",scores.mean())