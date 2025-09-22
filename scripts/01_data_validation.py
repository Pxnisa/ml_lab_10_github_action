import pandas as pd
from sklearn.datasets import load_breast_cancer
import mlflow
def validate_breast_cancer_data():
    """
    Loads the Breast Cancer dataset, performs basic validation
    checks,
    and logs the results to MLflow.
    """
    # Set the experiment name
    mlflow.set_experiment("Breast Cancer - Data Validation")
    with mlflow.start_run():
        print("Starting Breast Cancer data validation run...")
        mlflow.set_tag("ml.step", "data_validation")
        # 1. Load Breast Cancer dataset
        bc_data = load_breast_cancer(as_frame=True)
        df_features = bc_data.data # features
        df_target = bc_data.target # target (binary)
        df = pd.concat([df_features, df_target], axis=1)
        print("Data loaded successfully.")
        print(df.head())
        # 2. Perform simple validation checks
        num_rows, num_cols = df.shape
        num_features = df_features.shape[1]
        num_classes = df_target.nunique()
        missing_values = df.isnull().sum().sum()
        print(f"Dataset shape: {num_rows} rows, {num_cols} columns")
        print(f"Number of features: {num_features}")
        print(f"Number of classes: {num_classes}")
        print(f"Missing values: {missing_values}")
        # 3. Log validation results to MLflow
        mlflow.log_metric("num_rows", num_rows)
        mlflow.log_metric("num_cols", num_cols)
        mlflow.log_metric("missing_values", missing_values)
        mlflow.log_param("num_features", num_features)
        mlflow.log_param("num_classes", num_classes)
        # Check if the data passes our defined criteria
        validation_status = "Success"
        if missing_values > 0 or num_classes < 2:
            validation_status = "Failed"
        mlflow.log_param("validation_status", validation_status)
        print(f"Validation status: {validation_status}")
        print("Breast Cancer data validation run finished.")
if __name__ == "__main__":
    validate_breast_cancer_data()