import sys
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
import mlflow
import mlflow.sklearn

def train_evaluate_register_breast_cancer(test_size=0.25, random_state=42, n_estimators=100):
    """
    Train a RandomForestClassifier on the Breast Cancer dataset,
    log the model to MLflow, and register it for alias transition.
    """
    ACCURACY_THRESHOLD = 0.95
    MODEL_NAME = "breast-cancer-classifier-prod"  # ✅ ต้องใช้ชื่อเดียวกับ 04_transition_model.py

    mlflow.set_experiment("Breast Cancer - Model Training")
    with mlflow.start_run(run_name=f"rf_bc_{n_estimators}") as run:
        print("Starting Breast Cancer model training run...")
        mlflow.set_tag("ml.step", "model_training_evaluation")
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("test_size", test_size)

        # 1. Load data
        bc_data = load_breast_cancer(as_frame=True)
        X = bc_data.data
        y = bc_data.target
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        # 2. Train model
        pipeline = Pipeline([
            ('model', RandomForestClassifier(n_estimators=n_estimators, random_state=random_state))
        ])
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        print(f"Accuracy: {acc:.4f}")
        mlflow.log_metric("accuracy", acc)

        # 3. Log model
        mlflow.sklearn.log_model(pipeline, "breast_cancer_classifier_pipeline")

        # 4. Register model if accuracy meets threshold
        if acc >= ACCURACY_THRESHOLD:
            print(f"Model accuracy ({acc:.4f}) meets threshold. Registering model...")
            model_uri = f"runs:/{run.info.run_id}/breast_cancer_classifier_pipeline"
            registered_model = mlflow.register_model(model_uri, MODEL_NAME)
            print(f"Model registered as '{registered_model.name}' version {registered_model.version}")
        else:
            print(f"Model accuracy ({acc:.4f}) below threshold. Not registering.")

if __name__ == "__main__":
    n_estimators = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    train_evaluate_register_breast_cancer(n_estimators=n_estimators)
