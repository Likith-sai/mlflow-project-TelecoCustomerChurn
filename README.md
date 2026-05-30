# MLflow Customer Churn Prediction Project

An end-to-end MLOps project for predicting customer churn using MLflow for model tracking, versioning, and serving.

## Project Overview

This project demonstrates a complete machine learning workflow using MLflow to:
- **Track experiments** with multiple models and hyperparameter combinations
- **Compare model performance** across classification and regression tasks
- **Register and version** the best-performing models
- **Serve models** in production using MLflow serving

The project focuses on **customer churn prediction** using the Customer Churn dataset with both classification (predicting churn) and regression (predicting monthly charges) approaches.

## Project Structure

```
mlflow-project/
├── README.md                          # Project documentation
├── requirements.txt                   # Python dependencies
├── .gitignore                         # Git ignore rules
├── configs/
│   ├── classification.yaml            # Configuration for classification models
│   └── regression.yaml                # Configuration for regression models
├── data/
│   ├── raw/
│   │   └── Customer-Churn.csv         # Original dataset
│   └── processed/
│       ├── churn_classification.csv   # Processed data for classification
│       └── churn_regression.csv       # Processed data for regression
├── data_science/
│   └── preprocess.py                  # Data preprocessing script
└── mlflow/
    ├── train.py                       # Model training script
    ├── best_model.py                  # Register best model script
    └── predict.py                     # Model prediction script
```

## Requirements

The project uses the following dependencies:

- **mlflow** - MLOps platform for tracking, versioning, and serving models
- **pandas** - Data manipulation and analysis
- **numpy** - Numerical computing
- **scikit-learn** - Machine learning algorithms
- **xgboost** - Gradient boosting framework
- **pyyaml** - YAML file handling

## Installation & Setup

1. **Clone or navigate to the project directory:**
   ```bash
   cd mlflow-project
   ```

2. **Create a virtual environment:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Data

### Raw Data
- **Location:** `data/raw/Customer-Churn.csv`
- **Contains:** Customer demographic and service information with churn status

### Data Processing
The `data_science/preprocess.py` script performs:
- Removes customer ID column
- Converts `TotalCharges` to numeric
- Handles missing values using median imputation
- Encodes categorical variables using LabelEncoder
- Applies StandardScaler normalization
- Creates two separate datasets for classification and regression tasks

### Processed Data
- **Classification Dataset:** `data/processed/churn_classification.csv` (target: Churn)
- **Regression Dataset:** `data/processed/churn_regression.csv` (target: MonthlyCharges)

## Workflow

### 1. Data Preprocessing
```bash
python data_science/preprocess.py
```
This creates processed datasets for both classification and regression tasks.

### 2. Model Training
The training script supports both classification and regression experiments:

**Classification Training:**
```bash
python mlflow/train.py configs/classification.yaml
```

**Regression Training:**
```bash
python mlflow/train.py configs/regression.yaml
```

The training pipeline:
- Loads configuration from YAML files
- Splits data into train/test sets (80/20 split)
- Creates parent runs for each model family
- Runs nested child runs for different hyperparameter combinations
- Logs parameters, metrics, and models to MLflow
- Supports multiple frameworks: scikit-learn and XGBoost

### 3. Register Best Model
```bash
python mlflow/best_model.py
```
- Queries the Classification experiment (Need to do the same for Regression Experiments)
- Finds the run with the highest F1 score 
- Registers the model as "customer_churn_classifier"
- Creates versioned model artifacts for production use

### 4. Make Predictions
```bash
python mlflow/predict.py
```
- Loads the champion model (latest production version)
- Can be used for batch predictions or serving integration

### 5. Serve Models
```bash
mlflow models serve -m models:/customer_churn_classifier@champion -p 5001
```
- Serves the champion version of the registered model
- Available at `http://localhost:5001/invocations` for predictions

## Configuration Files

### Classification Configuration (`configs/classification.yaml`)
Defines the classification experiment with:
- **Experiment Name:** Classification
- **Dataset:** Processed classification data
- **Target:** Churn (binary classification)
- **Models:**
  - Logistic Regression (C: 0.1, 1, 10)
  - Random Forest Classifier (n_estimators: 100, 200, 300)
  - XGBoost Classifier (max_depth: 3, 5, 7)

### Regression Configuration (`configs/regression.yaml`)
Defines the regression experiment with:
- **Experiment Name:** Regression
- **Dataset:** Processed regression data
- **Target:** MonthlyCharges (continuous prediction)
- **Models:**
  - Linear Regression (fit_intercept variations)
  - Random Forest Regressor (n_estimators: 50, 100, 200)
  - XGBoost Regressor (max_depth: 3, 5, 7)

## Models & Metrics

### Classification Metrics
- Accuracy
- Precision
- Recall
- F1 Score

### Regression Metrics
- Mean Squared Error (MSE)
- Mean Absolute Error (MAE)
- R² Score

## MLflow Features Used

- **Experiment Tracking:** Track all model runs with parameters and metrics
- **Nested Runs:** Organize parent runs (model families) with child runs (hyperparameters)
- **Model Registry:** Register and version the best performing model
- **Model Serving:** Deploy models for real-time predictions
- **Model Signature:** Infer input/output signatures for serving

## Usage Example

1. Preprocess the data:
   ```bash
   python data_science/preprocess.py
   ```

2. Train classification models:
   ```bash
   python mlflow/train.py configs/classification.yaml
   ```

3. Register the best model:
   ```bash
   python mlflow/best_model.py
   ```

4. View MLflow UI to compare experiments:
   ```bash
   mlflow ui
   ```
   Navigate to `http://localhost:5000` to explore runs, models, and metrics.

5. Serve the model:
   ```bash
   mlflow models serve -m models:/customer_churn_classifier@champion -p 5001
   ```

6. Make predictions (in another terminal):
   ```bash
   python mlflow/predict.py
   ```

## MLflow UI

Track and compare all experiments by running:
```bash
mlflow ui
```
Then open `http://localhost:5000` to:
- View all experiment runs
- Compare model metrics and parameters
- Track nested runs and hyperparameter tuning
- Manage registered models and versions

## Git Configuration

CSV files in the `data/` directory are ignored by git (see `.gitignore`):
```
data/**/*.csv
```

This prevents large data files from being committed to the repository.

## Notes
- Created the model only for Classification Experiment. Will extend it to Regression Experiment in future.
- Models are logged with inferred signatures for proper serving
- Nested runs allow hierarchical organization of hyperparameter experiments
- The best model (highest F1 score) is registered and available for production serving
- All metrics are automatically tracked in MLflow for experiment comparison
