import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
data=pd.read_csv("StudentsPerformance.csv")
print(data.head())
data = pd.get_dummies(data)
X=data.drop("math score", axis=1)
y=data["math score"]
X_train,X_test,y_train, y_test=train_test_split(X,y,test_size=0.2,random_state=42)
model=LinearRegression()
model.fit(X_train,y_train)
pred=model.predict(X_test)
print("Predictions: ",pred)
Scores=cross_val_score(model,X,y,cv=4)
print("CV Scores: ", Scores)
print("Average: ", Scores.mean())

