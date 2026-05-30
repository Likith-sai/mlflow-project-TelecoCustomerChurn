import mlflow
from mlflow import MlflowClient

EXPERIMENT_NAME = "Classification"
client = MlflowClient()

experiment = client.get_experiment_by_name(EXPERIMENT_NAME)

runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id])

best_run = runs.sort_values("metrics.f1_score", ascending=False).iloc[0]

best_run_id = best_run["run_id"]

MODEL_NAME = "customer_churn_classifier"
model_uri = f"runs:/{best_run_id}/model"
registered_model = mlflow.register_model(model_uri=model_uri, name=MODEL_NAME)

print(model_uri)
print(f"Model registered with name: {registered_model.name} and version: {registered_model.version}")
print(f"Best Run ID: {best_run_id}")
print(f"Best Run F1 Score: {best_run['metrics.f1_score']}")