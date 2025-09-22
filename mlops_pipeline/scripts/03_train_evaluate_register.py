import sys
import os
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

if len(sys.argv) < 3:
    print("Usage: python 03_train_evaluate_register.py <run_id> <n_estimators>")
    sys.exit(1)

# รับ arguments
run_id = sys.argv[1]              # MLflow run_id
n_estimators = int(sys.argv[2])   # จำนวน trees สำหรับ RandomForest

print(f"Starting training with run_id={run_id}, n_estimators={n_estimators}")

# โหลด artifact ของ run ก่อนหน้า
client = mlflow.tracking.MlflowClient()
artifact_path = client.download_artifacts(run_id, "processed_breast_cancer_data/processed_data.csv")

print(f"Loaded artifact from {artifact_path}")

# โหลดข้อมูล
data = pd.read_csv(artifact_path)
X = data.drop("target", axis=1)
y = data["target"]

# แบ่ง train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# เทรนโมเดล
model = RandomForestClassifier(n_estimators=n_estimators, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"Accuracy: {accuracy:.4f}")
print("Classification report:")
print(classification_report(y_test, y_pred))

# Log with MLflow
with mlflow.start_run(run_id=run_id, nested=True) as run:
    mlflow.log_param("n_estimators", n_estimators)
    mlflow.log_metric("accuracy", accuracy)
    mlflow.sklearn.log_model(model, "model")

    # Register model
    mlflow.register_model(
        model_uri=f"runs:/{run.info.run_id}/model",
        name="BreastCancerClassifier"
    )

print("Training, evaluation, and model registration completed successfully.")
