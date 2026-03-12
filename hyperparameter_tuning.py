# Step 1: Import libraries
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
# Step 2: Load dataset
data = load_breast_cancer()
X = data.data
y = data.target
# Step 3: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
# Step 4: Train Base Model (Before Tuning)
print("----- Baseline Model -----")
base_model = RandomForestClassifier(random_state=42)
base_model.fit(X_train, y_train)
y_pred = base_model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))

# Step 5: Define Hyperparameter Grid for GridSearchCV
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [None, 5, 10],
    'min_samples_split': [2, 5]
}

# Step 6: GridSearchCV
print("\n----- GridSearchCV -----")
grid_search = GridSearchCV(
    estimator=RandomForestClassifier(random_state=42),
    param_grid=param_grid,
    cv=5,
    scoring='f1'
)

grid_search.fit(X_train, y_train)

print("Best Parameters:", grid_search.best_params_)

best_grid_model = grid_search.best_estimator_

y_pred_grid = best_grid_model.predict(X_test)

print("GridSearch Accuracy:", accuracy_score(y_test, y_pred_grid))
print("GridSearch F1 Score:", f1_score(y_test, y_pred_grid))


# Step 7: Define Parameter Distribution for RandomizedSearchCV
param_dist = {
    'n_estimators': np.arange(50, 300),
    'max_depth': [None, 5, 10, 20],
    'min_samples_split': np.arange(2, 10)
}


# Step 8: RandomizedSearchCV
print("\n----- RandomizedSearchCV -----")

random_search = RandomizedSearchCV(
    estimator=RandomForestClassifier(random_state=42),
    param_distributions=param_dist,
    n_iter=10,
    cv=5,
    scoring='f1',
    random_state=42
)

random_search.fit(X_train, y_train)

print("Best Parameters:", random_search.best_params_)

best_random_model = random_search.best_estimator_

y_pred_random = best_random_model.predict(X_test)

print("RandomSearch Accuracy:", accuracy_score(y_test, y_pred_random))
print("RandomSearch F1 Score:", f1_score(y_test, y_pred_random))