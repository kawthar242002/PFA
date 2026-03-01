"""
Register Best Model dans MLflow Model Registry
- Cherche le meilleur run (priorité aux challengers tagués)
- Enregistre dans le Model Registry
- Sauvegarde le .pkl en local

CORRECTIONS:
- Fix: priorité aux runs tagués 'challenger = true' (évite de prendre un ancien run)
- Fix: fallback si aucun challenger n'est trouvé
- Fix: sys.exit au lieu de exit() (best practice en scripts)
"""
import os
import sys
import shutil
import mlflow
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / '.env')

DAGSHUB_USERNAME    = os.getenv('DAGSHUB_USERNAME', 'MLOps_PFA')
DAGSHUB_REPO        = os.getenv('DAGSHUB_REPO_NAME', 'PFA')
DAGSHUB_TOKEN       = os.getenv('DAGSHUB_TOKEN') or os.getenv('MLFLOW_TRACKING_PASSWORD')
MLFLOW_TRACKING_URI = os.getenv(
    'MLFLOW_TRACKING_URI',
    f"https://dagshub.com/{DAGSHUB_USERNAME}/{DAGSHUB_REPO}.mlflow"
)
EXPERIMENT_NAME = "continuous_training_pipeline"

os.environ['MLFLOW_TRACKING_URI']      = MLFLOW_TRACKING_URI
os.environ['MLFLOW_TRACKING_USERNAME'] = os.getenv('MLFLOW_TRACKING_USERNAME', DAGSHUB_USERNAME)
os.environ['MLFLOW_TRACKING_PASSWORD'] = DAGSHUB_TOKEN or ''

DEST_DIR  = BASE_DIR / "artifacts" / "mlflow" / "Best_Fraud_LightGBM"
DEST_PATH = DEST_DIR / "production.pkl"


def main():
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    print(f"📡 Connecting to MLflow: {MLFLOW_TRACKING_URI}")

    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    if not experiment:
        print(f"❌ Experiment '{EXPERIMENT_NAME}' not found.")
        sys.exit(1)

    # FIX: chercher d'abord parmi les challengers tagués explicitement
    print("🔍 Searching for best challenger model...")
    df = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="metrics.roc_auc > 0.5 and tags.challenger = 'true'",
        order_by=["metrics.roc_auc DESC"],
        max_results=1
    )

    # FIX: fallback sur tous les runs si aucun challenger tagué
    if df.empty:
        print("⚠️  No tagged challengers found, falling back to all runs...")
        df = mlflow.search_runs(
            experiment_ids=[experiment.experiment_id],
            filter_string="metrics.roc_auc > 0.5",
            order_by=["metrics.roc_auc DESC"],
            max_results=1
        )

    if df.empty:
        print("❌ No runs found.")
        sys.exit(1)

    best_run   = df.iloc[0]
    run_id     = best_run.run_id
    model_name = best_run['params.model_name']
    roc_auc    = best_run['metrics.roc_auc']

    print(f"🏆 Best Run:")
    print(f"   Run ID : {run_id}")
    print(f"   Model  : {model_name}")
    print(f"   ROC-AUC: {roc_auc:.4f}")

    # Register in MLflow Model Registry
    model_uri      = f"runs:/{run_id}/model"
    reg_model_name = "Fraud_Detection_Production"
    try:
        print(f"📝 Registering model as '{reg_model_name}'...")
        mlflow.register_model(model_uri, reg_model_name)
        print(f"✅ Model registered.")
    except Exception as e:
        print(f"⚠️  Registration warning (non-blocking): {e}")

    # Download model.pkl artifact
    DEST_DIR.mkdir(parents=True, exist_ok=True)
    print("⬇️  Downloading model artifact...")

    try:
        local_path = mlflow.artifacts.download_artifacts(
            run_id=run_id, artifact_path="model/model.pkl"
        )
    except Exception:
        try:
            local_path = mlflow.artifacts.download_artifacts(
                run_id=run_id, artifact_path="model"
            )
            candidates = list(Path(local_path).rglob("*.pkl"))
            if not candidates:
                print("❌ No .pkl artifact found in run.")
                sys.exit(1)
            local_path = str(candidates[0])
        except Exception as e:
            print(f"❌ Failed to download model artifact: {e}")
            sys.exit(1)

    shutil.copy2(local_path, DEST_PATH)
    print(f"✅ Model saved to {DEST_PATH}")


if __name__ == "__main__":
    main()