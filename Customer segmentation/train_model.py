# =========================================
# TRAIN K-MEANS MODEL
# =========================================

import pandas as pd
from sklearn.cluster import KMeans
import pickle

# -------------------------------
# 1. LOAD DATASET
# -------------------------------
file_path = r"C:\Users\HP\OneDrive\Desktop\Customer segmentation\dataset\Mall_Customers.csv"
df = pd.read_csv("dataset/Mall_Customers.csv")

# -------------------------------
# 2. SELECT FEATURES
# -------------------------------
X = df[["Annual Income (k$)", "Spending Score (1-100)"]]

# -------------------------------
# 3. TRAIN MODEL
# -------------------------------
model = KMeans(n_clusters=5, random_state=42)
model.fit(X)

# -------------------------------
# 4. SAVE MODEL
# -------------------------------
pickle.dump(model, open("kmeans_model.pkl", "wb"))

print("Model trained and saved successfully!")