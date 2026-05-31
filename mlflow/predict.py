import mlflow
import pandas as pd
# Load champion model
model = mlflow.pyfunc.load_model("models:/customer_churn_classifier@champion")

# Load sample data — same preprocessing as training
data = pd.read_csv("../data/processed/churn_classification.csv")
sample = data.drop("Churn", axis=1).iloc[:5]

# Run inference
predictions = model.predict(sample)
print("Predictions:", predictions)