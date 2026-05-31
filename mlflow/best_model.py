import mlflow
from mlflow import MlflowClient
import pandas as pd

EXPERIMENT_NAME = "Classification"
client = MlflowClient()

experiment = client.get_experiment_by_name(EXPERIMENT_NAME)

runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id])

best_run = runs.sort_values("metrics.f1_score", ascending=False).iloc[0]

best_run_id = best_run["run_id"]

MODEL_NAME = "customer_churn_classifier"
model_uri = f"runs:/{best_run_id}/model"
registered_model = mlflow.register_model(model_uri=model_uri, name=MODEL_NAME)


print(f"Model registered with name: {registered_model.name} and version: {registered_model.version}")
print(f"Best Run ID: {best_run_id}")
print(f"Best Run F1 Score: {best_run['metrics.f1_score']}")

client.set_registered_model_alias(
    name=MODEL_NAME,
    alias="champion",
    version=registered_model.version
)
print(f"Model version {registered_model.version} promoted to champion alias")

# Load champion model
model = mlflow.pyfunc.load_model("models:/customer_churn_classifier@champion")

# Load sample data — same preprocessing as training
data = pd.read_csv("../data/processed/churn_classification.csv")
sample = data.drop("Churn", axis=1).iloc[:5]

# Run inference
predictions = model.predict(sample)
print("Predictions:", predictions)

