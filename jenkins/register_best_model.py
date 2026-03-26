import os
import mlflow
import shutil
import json
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / '.env')

DAGSHUB_USERNAME = os.getenv('DAGSHUB_USERNAME', 'MLOps_PFA')
DAGSHUB_REPO = os.getenv('DAGSHUB_REPO_NAME', 'PFA')
MLFLOW_TRACKING_URI = os.getenv('MLFLOW_TRACKING_URI', f"https://dagshub.com/{DAGSHUB_USERNAME}/{DAGSHUB_REPO}.mlflow")
EXPERIMENT_NAME = "continuous_training_pipeline"

DEST_DIR = BASE_DIR / "artifacts" / "mlflow" / "Best_Fraud_LightGBM"
DEST_PATH = DEST_DIR / "production.pkl"

MODEL_REGISTRY_DIR = BASE_DIR / "artifacts" / "mlflow" / "Best_Fraud_LightGBM" / "1.0.0"
MODEL_REGISTRY_PATH = MODEL_REGISTRY_DIR / "model.pkl"

def main():
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    print(f"📡 Connecting to MLflow: {MLFLOW_TRACKING_URI}")
    
    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    if not experiment:
        print(f"❌ Experiment '{EXPERIMENT_NAME}' not found.")
        return

    print("🔍 Searching for best model...")
    df = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="metrics.roc_auc > 0.5",
        order_by=["metrics.roc_auc DESC"],
        max_results=1
    )

    if df.empty:
        print("❌ No runs found.")
        return

    best_run = df.iloc[0]
    run_id = best_run.run_id
    model_name = best_run['params.model_name']
    roc_auc = best_run['metrics.roc_auc']

    print(f"🏆 Best Run Found:")
    print(f"   - Run ID: {run_id}")
    print(f"   - Model: {model_name}")
    print(f"   - ROC-AUC: {roc_auc:.4f}")

    # Register Model
    model_uri = f"runs:/{run_id}/model"
    try:
        print(f"📝 Registering model as 'Fraud_Detection_Production'...")
        mlflow.register_model(model_uri, "Fraud_Detection_Production")
    except Exception as e:
        print(f"⚠️ Registration warning: {e}")

    # Download Model
    print(f"⬇️ Downloading model artifact...")
    local_path = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="model/model.pkl")
    print(f"   - Artifact downloaded to: {local_path}")

    # 1. Sauvegarder production.pkl
    os.makedirs(DEST_DIR, exist_ok=True)
    shutil.copy2(local_path, DEST_PATH)
    print(f"✅ Model saved to {DEST_PATH}")

    # 2. Sauvegarder model.pkl pour l'API Docker
    os.makedirs(MODEL_REGISTRY_DIR, exist_ok=True)
    shutil.copy2(local_path, MODEL_REGISTRY_PATH)
    print(f"✅ Model saved to {MODEL_REGISTRY_PATH}")

    # ✅ NOUVEAU : Sauvegarder metadata.json avec le vrai nom du modèle
    metadata = {
        "model_name": f"Best_Fraud_{model_name}",
        "version": "1.0.0",
        "run_id": run_id,
        "roc_auc": float(roc_auc),
        "algorithm": model_name,
    }
    with open(MODEL_REGISTRY_DIR / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"✅ Metadata saved → Best_Fraud_{model_name}")

if __name__ == "__main__":
    main()