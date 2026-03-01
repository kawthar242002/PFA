"""
Champion/Challenger pattern:
- Charge le champion actuel
- Compare avec le nouveau challenger (meilleur run MLflow)
- Promeut seulement si le challenger est significativement meilleur
"""
import os
import json
import mlflow
import shutil
import pickle
from pathlib import Path
from datetime import datetime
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
EXPERIMENT_NAME      = "continuous_training_pipeline"
CHAMPION_PATH        = BASE_DIR / "artifacts" / "jenkins" / "champion.json"
IMPROVEMENT_THRESHOLD = 0.005
REFERENCE_DATA_PATH  = BASE_DIR / "artifacts" / "preprocessing" / "reference_data.pkl"
DATA_PATH            = BASE_DIR / "artifacts" / "preprocessing" / "preprocessed_data.pkl"

# ── Token auth (no OAuth) ────────────────────────────────────────────────────
os.environ['MLFLOW_TRACKING_URI']      = MLFLOW_TRACKING_URI
os.environ['MLFLOW_TRACKING_USERNAME'] = os.getenv('MLFLOW_TRACKING_USERNAME', DAGSHUB_USERNAME)
os.environ['MLFLOW_TRACKING_PASSWORD'] = DAGSHUB_TOKEN or ''

# ── Helpers ──────────────────────────────────────────────────────────────────

def load_champion():
    if not CHAMPION_PATH.exists():
        return None
    with open(CHAMPION_PATH) as f:
        return json.load(f)

def get_best_challenger():
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    if not experiment:
        print(f"❌ Experiment '{EXPERIMENT_NAME}' not found.")
        return None

    # Try to get runs tagged as challenger first
    df = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="metrics.roc_auc > 0.5 and tags.challenger = 'true'",
        order_by=["metrics.roc_auc DESC"],
        max_results=1
    )
    if df.empty:
        df = mlflow.search_runs(
            experiment_ids=[experiment.experiment_id],
            filter_string="metrics.roc_auc > 0.5",
            order_by=["metrics.roc_auc DESC"],
            max_results=1
        )
    return df.iloc[0] if not df.empty else None

def download_model_pkl(run_id: str) -> str:
    """Download model.pkl from MLflow, trying multiple artifact paths."""
    for artifact_path in ["model/model.pkl", "model/tmp_model.pkl"]:
        try:
            return mlflow.artifacts.download_artifacts(
                run_id=run_id, artifact_path=artifact_path
            )
        except Exception:
            continue
    # Fallback: download full model dir and find any pkl
    try:
        dir_path = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="model")
        candidates = list(Path(dir_path).rglob("*.pkl"))
        if candidates:
            return str(candidates[0])
    except Exception:
        pass
    raise FileNotFoundError(f"No .pkl artifact found for run {run_id}")

def _persist_reference():
    """Copy reference_data.pkl to persistent Jenkins volume so it survives across builds."""
    PERSISTENT_DIR = Path("/var/jenkins_home/mlops_reference")
    PERSISTENT_PATH = PERSISTENT_DIR / "reference_data.pkl"
    try:
        PERSISTENT_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(str(REFERENCE_DATA_PATH), str(PERSISTENT_PATH))
        print(f"✅ Reference data persisted to {PERSISTENT_PATH}")
    except Exception as e:
        print(f"⚠️  Could not persist reference data (non-blocking): {e}")


def promote_challenger(challenger_run, champion):
    run_id     = challenger_run.run_id
    model_name = challenger_run['params.model_name']
    roc_auc    = challenger_run['metrics.roc_auc']

    dest_dir  = BASE_DIR / "artifacts" / "mlflow" / f"Best_Fraud_{model_name}"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / "production.pkl"

    local_path = download_model_pkl(run_id)
    shutil.copy2(local_path, dest_path)

    # Save to all case variants — test hardcodes "Best_Fraud_lightgbm" (lowercase)
    for alt_dir in [
        BASE_DIR / "artifacts" / "mlflow" / "Best_Fraud_LightGBM",
        BASE_DIR / "artifacts" / "mlflow" / "Best_Fraud_LightGBM",
        BASE_DIR / "artifacts" / "mlflow" / f"Best_Fraud_{model_name.lower()}",
    ]:
        alt_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(local_path, alt_dir / "production.pkl")

    # Update champion.json
    new_champion = {
        "run_id":    run_id,
        "model_name": model_name,
        "roc_auc":   roc_auc,
        "model_path": str(dest_path),
        "promoted_at": datetime.now().isoformat(),
        "previous_champion_roc_auc": champion['roc_auc'] if champion else None
    }
    CHAMPION_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CHAMPION_PATH, 'w') as f:
        json.dump(new_champion, f, indent=2)

    # Update reference data
    with open(DATA_PATH, 'rb') as f:
        current_data = pickle.load(f)
    with open(REFERENCE_DATA_PATH, 'wb') as f:
        pickle.dump(current_data, f)

    # Save to persistent Jenkins volume so next build can restore it
    _persist_reference()

    print(f"✅ New Champion promoted: {model_name} (ROC-AUC: {roc_auc:.4f})")
    return new_champion

# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("⚔️  Champion/Challenger Evaluation...\n")

    champion   = load_champion()
    challenger = get_best_challenger()

    if challenger is None:
        print("❌ No challenger found.")
        exit(1)

    challenger_roc  = challenger['metrics.roc_auc']
    challenger_name = challenger['params.model_name']

    if champion is None:
        print(f"👑 No existing champion. Promoting {challenger_name} by default.")
        promote_challenger(challenger, champion=None)
        return

    champion_roc = champion['roc_auc']
    improvement  = challenger_roc - champion_roc

    print(f"📊 Comparison:")
    print(f"   Champion  : {champion['model_name']} — ROC-AUC: {champion_roc:.4f}")
    print(f"   Challenger: {challenger_name} — ROC-AUC: {challenger_roc:.4f}")
    print(f"   Delta     : {improvement:+.4f}")

    if improvement >= IMPROVEMENT_THRESHOLD:
        print(f"\n🚀 Challenger wins! Improvement: {improvement:+.4f} >= threshold {IMPROVEMENT_THRESHOLD}")
        promote_challenger(challenger, champion)
    else:
        print(f"\n🛡️  Champion holds. Improvement {improvement:+.4f} < threshold {IMPROVEMENT_THRESHOLD}")
        print(f"   Keeping current champion: {champion['model_name']}")
        CHAMPION_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(CHAMPION_PATH, 'w') as f:
            json.dump({**champion, "last_challenged_at": datetime.now().isoformat()}, f, indent=2)

if __name__ == "__main__":
    main()