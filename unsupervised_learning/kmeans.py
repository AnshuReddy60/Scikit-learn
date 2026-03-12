import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
df = pd.read_csv("Mall_Customers.csv")
print(df.head())
le = LabelEncoder()
df["Gender"] = le.fit_transform(df["Gender"])
X = df[["Age","Annual Income (k$)","Spending Score (1-100)"]]
# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
# Elbow Method
wcss = []

for i in range(1,11):
    kmeans = KMeans(n_clusters=i, random_state=42)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

plt.plot(range(1,11), wcss)
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.title("Elbow Method")
plt.show()

# Final model
kmeans = KMeans(n_clusters=5, random_state=42)
labels = kmeans.fit_predict(X_scaled)

plt.scatter(X_scaled[:,1], X_scaled[:,2], c=labels)
plt.title("K-Means Clustering")
plt.show()
