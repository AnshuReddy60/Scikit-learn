import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN


df = pd.read_csv("Mall_Customers.csv")

print("Dataset Preview:")
print(df.head())

le = LabelEncoder()
df["Gender"] = le.fit_transform(df["Gender"])


X = df[["Age", "Annual Income (k$)", "Spending Score (1-100)"]]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply DBSCAN

dbscan = DBSCAN(eps=0.8, min_samples=5)

labels = dbscan.fit_predict(X_scaled)

print("\nCluster Labels:")
print(labels)
# Add Clusters to DataFrame

df["Cluster"] = labels

print("\nClustered Dataset:")
print(df.head())


plt.figure(figsize=(8,6))

plt.scatter(
    X_scaled[:,1],   # Annual Income
    X_scaled[:,2],   # Spending Score
    c=labels,
)

plt.xlabel("Annual Income (scaled)")
plt.ylabel("Spending Score (scaled)")
plt.title("DBSCAN Clustering")

plt.show()

# Check Noise Points


noise_points = list(labels).count(-1)

print("\nNumber of Noise Points:", noise_points)