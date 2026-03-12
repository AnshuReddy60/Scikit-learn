
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

# Feature Engineering
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import PolynomialFeatures

# Model
from sklearn.ensemble import RandomForestClassifier

# Evaluation
from sklearn.metrics import accuracy_score, f1_score


# Step 2: Load dataset
data = load_breast_cancer()

X = data.data
y = data.target
feature_names = data.feature_names


# Step 3: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# ==============================
# 1️⃣ Feature Selection (SelectKBest)
# ==============================

print("----- Feature Selection -----")

selector = SelectKBest(score_func=f_classif, k=10)

X_train_selected = selector.fit_transform(X_train, y_train)
X_test_selected = selector.transform(X_test)

print("Original feature count:", X.shape[1])
print("Selected feature count:", X_train_selected.shape[1])


# ==============================
# 2️⃣ Polynomial Features
# ==============================

print("\n----- Polynomial Features -----")

poly = PolynomialFeatures(degree=2)

X_train_poly = poly.fit_transform(X_train_selected)
X_test_poly = poly.transform(X_test_selected)

print("Features after polynomial:", X_train_poly.shape[1])


# ==============================
# 3️⃣ Train Model
# ==============================

print("\n----- Model Training -----")

model = RandomForestClassifier(random_state=42)

model.fit(X_train_poly, y_train)

y_pred = model.predict(X_test_poly)


# ==============================
# 4️⃣ Model Evaluation
# ==============================

print("\n----- Model Evaluation -----")

accuracy = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("Accuracy:", accuracy)
print("F1 Score:", f1)


# ==============================
# 5️⃣ Feature Importance
# ==============================

print("\n----- Feature Importance -----")

model2 = RandomForestClassifier(random_state=42)

model2.fit(X_train, y_train)

importances = model2.feature_importances_

for name, score in zip(feature_names, importances):
    print(f"{name} : {score:.4f}")