# ==========================
# 01_predict_breast_cancer.py
# ==========================
import pandas as pd
import mlflow
from sklearn.datasets import load_breast_cancer

def load_and_predict_breast_cancer():
    """
    Loads a Breast Cancer model from MLflow Model Registry
    and makes a prediction on a sample data row.
    """
    MODEL_NAME = "breast-cancer-classifier-prod"
    MODEL_STAGE = "Staging"  # หรือ "Production"

    print(f"Loading model '{MODEL_NAME}' from stage '{MODEL_STAGE}'...")

    try:
        model = mlflow.pyfunc.load_model(model_uri=f"models:/{MODEL_NAME}/{MODEL_STAGE}")
    except mlflow.exceptions.MlflowException as e:
        print(f"\nError loading model: {e}")
        print(f"Please make sure a model version is in the '{MODEL_STAGE}' stage in the MLflow UI.")
        return

    # Load Breast Cancer dataset (ตัวอย่าง data สำหรับ prediction)
    bc_data = load_breast_cancer(as_frame=True)
    df_features = bc_data.data
    df_target = bc_data.target

    # ใช้แถวแรกเป็นตัวอย่าง
    sample_data = df_features.iloc[0:1]  # DataFrame
    actual_label = df_target.iloc[0]

    # ทำ prediction
    prediction = model.predict(sample_data)

    print("-" * 30)
    print(f"Sample Data Features:\n{sample_data}")
    print(f"Actual Label: {actual_label}")
    print(f"Predicted Label: {prediction[0]}")
    print("-" * 30)

if __name__ == "__main__":
    load_and_predict_breast_cancer()


# ==========================
# 04_transition_model.py
# ==========================
import sys
from mlflow.tracking import MlflowClient

def transition_model_alias(model_name, alias):
    """
    Sets an alias for the latest version of a registered model.
    This replaces the deprecated "stage" functionality.
    """
    client = MlflowClient()
    try:
        # Find the latest version of the model by searching and sorting
        versions = client.search_model_versions(f"name='{model_name}'")
        if not versions:
            print(f"Error: No versions found for model '{model_name}'.")
            sys.exit(1)

        latest_version = max(versions, key=lambda mv: int(mv.version))
        version_number = latest_version.version
        print(f"Found latest model version: {version_number}")

        # Set the alias for the latest version
        print(f"Setting alias '{alias}' for model version {version_number}...")
        client.set_registered_model_alias(
            name=model_name,
            alias=alias,
            version=version_number
        )
        print(f"Successfully set alias '{alias}' for model '{model_name}' version {version_number}.")
    except Exception as e:
        print(f"An error occurred while setting the model alias: {e}")
        sys.exit(1)

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python scripts/04_transition_model.py breast-cancer-classifier-prod <alias>")
        sys.exit(1)

    model_name_arg = sys.argv[1]
    target_alias_arg = sys.argv[2]
    transition_model_alias(model_name_arg, target_alias_arg)
