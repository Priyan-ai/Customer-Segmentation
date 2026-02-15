import numpy as np
from sklearn.cluster import KMeans
import joblib

# Load features
X = np.load("customer_features.npy")

# Train KMeans
kmeans = KMeans(n_clusters=4, random_state=42)
kmeans.fit(X)

# Save model
joblib.dump(kmeans, "customer_cluster_model.pkl")

print("Model trained and saved!")
