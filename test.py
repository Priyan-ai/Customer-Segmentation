import joblib

# Load the trained model
kmeans = joblib.load("customer_cluster_model.pkl")

labels = kmeans.labels_
print(labels[:10])
