import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score
data=pd.read_csv("housing.csv")
imputer = SimpleImputer(strategy="mean")
data["total_bedrooms"] = imputer.fit_transform(
    data[["total_bedrooms"]]
)
data=pd.get_dummies(data, drop_first=True)
X=data.drop("median_house_value",axis=1)
y=data["median_house_value"]
X_train, X_test, y_train, y_test=train_test_split(X,y, test_size=0.2,random_state=42)
model=LinearRegression()
model.fit(X_train, y_train)
predict=model.predict(X_test)
print(data.isnull().sum())
print("R2 score: ", r2_score(y_test, predict))