import sys
import yaml
import mlflow
import mlflow.sklearn
import mlflow.xgboost
from mlflow.models import infer_signature
import pandas as pd
import argparse

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.linear_model import LinearRegression

from sklearn.ensemble import(RandomForestClassifier, RandomForestRegressor)
from xgboost import XGBClassifier, XGBRegressor
from sklearn.metrics import(
     accuracy_score, 
     mean_squared_error, 
     precision_score, 
     recall_score, 
     f1_score, 
     mean_absolute_error,
     r2_score)

MODEL_FACTORY = {
    "logistic_regression": LogisticRegression,
    "random_forest_classifier": RandomForestClassifier,
    "xgboost_classifier": XGBClassifier,
    "linear_regression": LinearRegression,
    "random_forest_regressor": RandomForestRegressor,
    "xgboost_regressor": XGBRegressor
}


parser = argparse.ArgumentParser(description="Train MLflow models from config")
parser.add_argument("--config", "-c", required=True, help="Path to config YAML")
args = parser.parse_args()

with open(args.config) as f:
    config = yaml.safe_load(f)

data = pd.read_csv(config["dataset"])
target = config["target"]
X = data.drop(target, axis=1)
y = data[target]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

mlflow.set_experiment(config["experiment_name"])

is_classification = "classification" in config["experiment_name"].lower()


def log_classification_metrics(y_true, y_pred):
    mlflow.log_metric("accuracy", accuracy_score(y_true, y_pred))
    mlflow.log_metric("precision", precision_score(y_true, y_pred))
    mlflow.log_metric("recall", recall_score(y_true, y_pred))
    mlflow.log_metric("f1_score", f1_score(y_true, y_pred))

def log_regression_metrics(y_true, y_pred):
    mlflow.log_metric("mse", mean_squared_error(y_true, y_pred))
    mlflow.log_metric("mae", mean_absolute_error(y_true, y_pred))
    mlflow.log_metric("r2_score", r2_score(y_true, y_pred))


for model_name, details in config["models"].items():
    ModelClass = MODEL_FACTORY[model_name]
    print(f"Running Parent Run : {model_name}")
    print(f"Training {model_name} with parameters: {details['parameters']}")
    with mlflow.start_run(run_name=model_name) as parent_run:
        mlflow.set_tag("run_type", "parent")
        mlflow.log_param("model_family",model_name)
        parameter_sets = details["parameters"]
        for run_number, params in enumerate(parameter_sets,start=1):
            child_run_name = (f"{model_name}_run_{run_number}")
            print(f"   Running Child Run : {params}")
            with mlflow.start_run(run_name=child_run_name, nested=True):
                model = ModelClass(**params)
                model.fit(X_train,y_train)
                predictions = model.predict(X_test)
                # Parameters
                mlflow.log_params(params)
                # Metrics
                if is_classification:
                    log_classification_metrics(y_test,predictions)
                else:
                    log_regression_metrics(y_test,predictions)

                predictions = model.predict(X_test)
                signature = infer_signature(X_test, predictions)
                # Model Logging
                if "xgboost" in model_name:
                    mlflow.xgboost.log_model(model,name="model", signature=signature)
                else:
                    mlflow.sklearn.log_model(model,name="model", signature=signature)
                mlflow.set_tag("run_type","child")