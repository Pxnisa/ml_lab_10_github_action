import sys
import os
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import mlflow
import mlflow.sklearn
from mlflow.artifacts import download_artifacts

def train_evaluate_register_breast_cancer(preprocessing_run_id, n_estimators=100):
    """
    Train a RandomForestClassifier on the Breast Cancer dataset from preprocessed artifacts,
    log the model to MLflow, and register it if accuracy meets threshold.
    """
    ACCURACY_THRESHOLD = 0.95
    MODEL_NAME = "breast-cancer-classifier-prod"

    mlflow.set_experiment("Breast Cancer - Model Training")
    with mlflow.start_run(run_name=f"rf_bc_{n_estimators}") as run:
        print(f"Starting training with run_id={preprocessing_run_id}, n_estimators={n_estimators}")
        mlflow.set_tag("ml.step", "model_training_evaluation")
        mlflow.log_param("preprocessing_run_id", preprocessing_run_id)
        mlflow.log_param("n_estimators", n_estimators)

        # 1. Download preprocessed data artifacts
        try:
            artifact_path = download_artifacts(run_id=preprocessing_run_id, artifact_path="processed_data")
            train_df = pd.read_csv(os.path.join(artifact_path, "train.csv"))
            test_df = pd.read_csv(os.path.join(artifact_path, "test.csv"))
            print("Successfully loaded training and testing data from artifacts.")
        except Exception as e:
            print(f"Error loading artifacts: {e}")
            sys.exit(1)

        X_train = train_df.drop("target", axis=1)
        y_train = train_df["target"]
        X_test = test_df.drop("target", axis=1)
        y_test = test_df["target"]

        # 2. Train model
        pipeline = Pipeline([
            ('model', RandomForestClassifier(n_estimators=n_estimators, random_state=42))
        ])
        pipeline.fit(X_train, y_train)

        # 3. Evaluate
        y_pred = pipeline.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        print(f"Accuracy: {acc:.4f}")
        mlflow.log_metric("accuracy", acc)

        # 4. Log model
        mlflow.sklearn.log_model(pipeline, "breast_cancer_classifier_pipeline")

        # 5. Register model if accuracy meets threshold
        if acc >= ACCURACY_THRESHOLD:
            print(f"Model accuracy ({acc:.4f}) meets threshold. Registering model...")
            model_uri = f"runs:/{run.info.run_id}/breast_cancer_classifier_pipeline"
            registered_model = mlflow.register_model(model_uri, MODEL_NAME)
            print(f"Model registered as '{registered_model.name}' version {registered_model.version}")
        else:
            print(f"Model accuracy ({acc:.4f}) below threshold. Not registering.")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python scripts/03_train_evaluate_register.py <preprocessing_run_id> [n_estimators]")
        sys.exit(1)

    preprocessing_run_id = sys.argv[1]
    n_estimators = int(float(sys.argv[2])) if len(sys.argv) > 2 else 100
    train_evaluate_register_breast_cancer(preprocessing_run_id, n_estimators)
