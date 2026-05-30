import pandas as pd

from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler

# Load data

df = pd.read_csv("data/raw/Customer-Churn.csv")

# Remove customer id

df.drop("customerID", axis=1, inplace=True)

# Convert TotalCharges

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

# Missing values

df.fillna(df.median(numeric_only=True), inplace=True)

# Classification target

df["Churn"] = LabelEncoder().fit_transform(
    df["Churn"]
)

# Encode categorical columns

categorical_cols = df.select_dtypes(
    include=["object"]
).columns

for col in categorical_cols:
    df[col] = LabelEncoder().fit_transform(df[col])

# Scaling

scaler = StandardScaler()

feature_cols = df.drop(
    ["Churn"],
    axis=1
).columns

df[feature_cols] = scaler.fit_transform(
    df[feature_cols]
)

# Classification dataset

classification_df = df.copy()

classification_df.to_csv(
    "data/processed/churn_classification.csv",
    index=False
)

# Regression dataset

regression_df = df.copy()

regression_df.to_csv(
    "data/processed/churn_regression.csv",
    index=False
)

print("Preprocessing completed")