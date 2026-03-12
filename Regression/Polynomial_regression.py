import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score
data = pd.read_csv("housing.csv")
imputer=SimpleImputer(strategy="median")
data["total_bedrooms"]=imputer.fit_transform(data[["total_bedrooms"]])
data=pd.get_dummies(data, drop_first=True)
X = data.drop("median_house_value", axis=1)
y = data["median_house_value"]
poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(
    X_poly, y, test_size=0.2, random_state=42
)
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print("R2 Score:", r2_score(y_test, y_pred))