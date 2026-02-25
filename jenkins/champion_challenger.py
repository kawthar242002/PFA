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

DAGSHUB_USERNAME = os.getenv('DAGSHUB_USERNAME')
DAGSHUB_REPO = os.getenv('DAGSHUB_REPO_NAME')
MLFLOW_TRACKING_URI = os.getenv('MLFLOW_TRACKING_URI')
EXPERIMENT_NAME = "continuous_training_pipeline"
CHAMPION_PATH = BASE_DIR /"artifacts" /"jenkins" / "champion.json"
IMPROVEMENT_THRESHOLD = 0.005  # Le challenger doit être meilleur d'au moins 0.5%
REFERENCE_DATA_PATH = BASE_DIR / "artifacts" / "preprocessing" / "reference_data.pkl"
DATA_PATH = BASE_DIR / "artifacts" / "preprocessing" / "preprocessed_data.pkl"

def load_champion():
    if not CHAMPION_PATH.exists():
        return None
    with open(CHAMPION_PATH) as f:
        return json.load(f)

def get_best_challenger():
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    
    df = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="metrics.roc_auc > 0.5 and tags.challenger = 'true'",
        order_by=["metrics.roc_auc DESC"],
        max_results=1
    )
    if df.empty:
        # Fallback: prendre le meilleur run récent
        df = mlflow.search_runs(
            experiment_ids=[experiment.experiment_id],
            filter_string="metrics.roc_auc > 0.5",
            order_by=["metrics.roc_auc DESC"],
            max_results=1
        )
    return df.iloc[0] if not df.empty else None

def promote_challenger(challenger_run, champion):
    run_id = challenger_run.run_id
    model_name = challenger_run['params.model_name']
    roc_auc = challenger_run['metrics.roc_auc']

    # Télécharger le modèle challenger
    dest_dir = BASE_DIR / "artifacts" / "mlflow" / f"Best_Fraud_{model_name}"
    os.makedirs(dest_dir, exist_ok=True)
    dest_path = dest_dir / "production.pkl"

    local_path = mlflow.artifacts.download_artifacts(
        run_id=run_id, artifact_path="model/model.pkl"
    )
    shutil.copy2(local_path, dest_path)

    # Mettre à jour champion.json
    new_champion = {
        "run_id": run_id,
        "model_name": model_name,
        "roc_auc": roc_auc,
        "model_path": str(dest_path),
        "promoted_at": datetime.now().isoformat(),
        "previous_champion_roc_auc": champion['roc_auc'] if champion else None
    }
    with open(CHAMPION_PATH, 'w') as f:
        json.dump(new_champion, f, indent=2)

    # Mettre à jour les données de référence
    import pickle
    with open(DATA_PATH, 'rb') as f:
        current_data = pickle.load(f)
    with open(REFERENCE_DATA_PATH, 'wb') as f:
        pickle.dump(current_data, f)

    print(f"✅ New Champion promoted: {model_name} (ROC-AUC: {roc_auc:.4f})")
    return new_champion

def main():
    print("⚔️  Champion/Challenger Evaluation...")
    
    champion = load_champion()
    challenger = get_best_challenger()

    if challenger is None:
        print("❌ No challenger found.")
        exit(1)

    challenger_roc = challenger['metrics.roc_auc']
    challenger_name = challenger['params.model_name']

    if champion is None:
        print(f"👑 No existing champion. Promoting {challenger_name} by default.")
        promote_challenger(challenger, champion=None)
        return

    champion_roc = champion['roc_auc']
    improvement = challenger_roc - champion_roc

    print(f"\n📊 Comparison:")
    print(f"   Champion  : {champion['model_name']} — ROC-AUC: {champion_roc:.4f}")
    print(f"   Challenger: {challenger_name} — ROC-AUC: {challenger_roc:.4f}")
    print(f"   Delta     : {improvement:+.4f}")

    if improvement >= IMPROVEMENT_THRESHOLD:
        print(f"\n🚀 Challenger wins! Improvement: {improvement:+.4f} >= threshold {IMPROVEMENT_THRESHOLD}")
        promote_challenger(challenger, champion)
    else:
        print(f"\n🛡️  Champion holds. Improvement {improvement:+.4f} < threshold {IMPROVEMENT_THRESHOLD}")
        print(f"   Keeping current champion: {champion['model_name']}")
        # Ne pas échouer — le champion reste en prod
        with open(CHAMPION_PATH, 'w') as f:
            json.dump({**champion, "last_challenged_at": datetime.now().isoformat()}, f, indent=2)

if __name__ == "__main__":
    main()