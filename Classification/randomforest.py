import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
df = pd.read_csv("Titanic-Dataset.csv")
df = df[['Survived','Pclass','Sex','Age','Fare']]
df['Age'] = df['Age'].fillna(df['Age'].mean())
le = LabelEncoder()
df['Sex'] = le.fit_transform(df['Sex'])
X = df[['Pclass','Sex','Age','Fare']]
y = df['Survived']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model=RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))