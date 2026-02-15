import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

# Load dataset
data = pd.read_csv("Dataset/Train.csv")

# Drop ID, Var_1, and Segmentation (target column)
data = data.drop(["ID", "Var_1", "Segmentation"], axis=1)

# Handle missing values
data.ffill(inplace=True)

# Label Encoding categorical columns
cat_cols = data.select_dtypes(include='object').columns

le = LabelEncoder()
for col in cat_cols:
    data[col] = le.fit_transform(data[col])

# Scaling
scaler = StandardScaler()
scaled_data = scaler.fit_transform(data)

# Save processed data
import numpy as np
np.save("customer_features.npy", scaled_data)

print("Preprocessing Done! File saved as customer_features.npy")
