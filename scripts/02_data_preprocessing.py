import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_breast_cancer
import mlflow
def preprocess_breast_cancer_data(test_size=0.25, random_state=42):
    """
    Loads the Breast Cancer dataset, splits it into training and
    testing sets,
    and logs the resulting datasets as artifacts in MLflow.
    """
    # ตั้งชื่อ experiment
    mlflow.set_experiment("Breast Cancer - Data Preprocessing")
    with mlflow.start_run() as run:
        run_id = run.info.run_id
        print(f"Starting Breast Cancer data preprocessing run with run_id: {run_id}")
        mlflow.set_tag("ml.step", "data_preprocessing")
        # 1. โหลด Breast Cancer dataset
        bc_data = load_breast_cancer(as_frame=True)
        X = bc_data.data # features
        y = bc_data.target # target (binary)
        df = pd.concat([X, y], axis=1)
        print("Data loaded successfully.")
        print(df.head())
        # 2. Split train/test
        X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state,
        stratify=y
        )
        # 3. สร้างโฟลเดอร์เก็บไฟล์ processed data
        processed_data_dir = "processed_breast_cancer_data"
        os.makedirs(processed_data_dir, exist_ok=True)
        # 4. รวม features + target แล้วบันทึกเป็น CSV
        pd.concat([X_train, y_train], axis=1).to_csv(
        os.path.join(processed_data_dir, "train.csv"),
        index=False
        )
        pd.concat([X_test, y_test], axis=1).to_csv(
        os.path.join(processed_data_dir, "test.csv"),
        index=False
        )
        print(f"Saved processed data to '{processed_data_dir}'directory.")
        # 5. Log parameters และ metrics
        mlflow.log_param("test_size", test_size)
        mlflow.log_metric("training_set_rows", len(X_train))
        mlflow.log_metric("test_set_rows", len(X_test))
        mlflow.log_param("num_features", X.shape[1])
        mlflow.log_param("num_classes", y.nunique())

        # 6. Log processed data directory เป็น artifact
        mlflow.log_artifacts(processed_data_dir,
        artifact_path="processed_data")
        print("Logged processed data as artifacts in MLflow.")
        print("-" * 50)
        print(f"Data preprocessing run finished. Please use thefollowing Run ID for the next step:")
        print(f"Preprocessing Run ID: {run_id}")
        print("-" * 50)

# Write run_id to GITHUB_OUTPUT for other steps in the workflow to use
        if "GITHUB_OUTPUT" in os.environ:
            with open(os.environ["GITHUB_OUTPUT"], "a") as f:
                print(f"run_id={run_id}", file=f)

        if __name__ == "__main__":
    # This line correctly calls the function to ensure the script runs
            preprocess_data()

if __name__ == "__main__":
    preprocess_breast_cancer_data()