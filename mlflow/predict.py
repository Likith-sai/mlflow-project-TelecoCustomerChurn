import mlflow

model = mlflow.pyfunc.load_model("models:/customer_churn_classifier@champion")

print(model)