import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
data=pd.read_csv("Titanic-Dataset.csv")
print(data.head())
print(data.info())
data = data[['Survived','Pclass','Sex','Age','SibSp','Parch','Fare','Embarked']]
X = data.drop("Survived", axis=1)
y = data["Survived"]
num_cols=['Age','Fare']
cat_cols=['Sex','Embarked']
num_imputer=SimpleImputer(strategy="mean")
X[num_cols]=num_imputer.fit_transform(X[num_cols])
cat_imputer=SimpleImputer(strategy="most_frequent")
X[cat_cols]=cat_imputer.fit_transform(X[cat_cols])
X=pd.get_dummies(X, columns=["Sex","Embarked"])
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)
scaler=StandardScaler()
X_train=scaler.fit_transform(X_train)
X_test=scaler.transform(X_test)
model=LogisticRegression()
model.fit(X_train, y_train)
y_pred=model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))
