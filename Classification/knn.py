import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
df = pd.read_csv("Titanic-Dataset.csv")
scaler = StandardScaler()
df = df[['Survived','Pclass','Sex','Age','Fare']]
df['Age'] = df['Age'].fillna(df['Age'].mean())
le = LabelEncoder()
df['Sex'] = le.fit_transform(df['Sex'])

X = df[['Pclass','Sex','Age','Fare']]
y = df['Survived']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
model=KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))