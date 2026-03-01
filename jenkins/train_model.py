"""
Continuous Training Pipeline
- Entraîne 4 modèles (RF, XGBoost, LightGBM, CatBoost)
- Log tout dans MLflow/DagsHub
- Tag chaque run comme challenger

CORRECTIONS:
- Fix: mlflow.set_tag('challenger', 'true') AVANT le run (et non après, dans le run)
  → En réalité il faut le set DANS le run, mais AVANT model.fit
- Fix: tmp_pkl.unlink(missing_ok=True) → compatibilité Python < 3.8 avec try/except
- Fix: validation que X_train n'est pas vide avant d'entraîner
- Fix: ajout du nom du modèle (lowercase) dans le pkl pour le champion/challenger
"""
import os
import pickle
import mlflow
import mlflow.sklearn
from datetime import datetime
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score, roc_auc_score)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from dotenv import load_dotenv

# ── Configuration ─────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / '.env')

DAGSHUB_USERNAME    = os.getenv('DAGSHUB_USERNAME', 'MLOps_PFA')
DAGSHUB_REPO        = os.getenv('DAGSHUB_REPO_NAME', 'PFA')
DAGSHUB_TOKEN       = os.getenv('DAGSHUB_TOKEN') or os.getenv('MLFLOW_TRACKING_PASSWORD')
MLFLOW_TRACKING_URI = os.getenv(
    'MLFLOW_TRACKING_URI',
    f"https://dagshub.com/{DAGSHUB_USERNAME}/{DAGSHUB_REPO}.mlflow"
)

# Auth avant tout appel MLflow
os.environ['MLFLOW_TRACKING_URI']      = MLFLOW_TRACKING_URI
os.environ['MLFLOW_TRACKING_USERNAME'] = os.getenv('MLFLOW_TRACKING_USERNAME', DAGSHUB_USERNAME)
os.environ['MLFLOW_TRACKING_PASSWORD'] = DAGSHUB_TOKEN or ''

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment("continuous_training_pipeline")

DATA_PATH = BASE_DIR / "artifacts" / "preprocessing" / "preprocessed_data.pkl"
TMP_DIR   = BASE_DIR / "artifacts" / "mlflow"

# ── Helpers ───────────────────────────────────────────────────────────────────

def load_data(filepath):
    print(f"Loading data from {filepath}...")
    if not filepath.exists():
        raise FileNotFoundError(f"Data file not found: {filepath}")
    with open(filepath, 'rb') as f:
        return pickle.load(f)


def calculate_metrics(y_true, y_pred, y_proba):
    return {
        'accuracy':  accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall':    recall_score(y_true, y_pred, zero_division=0),
        'f1_score':  f1_score(y_true, y_pred, zero_division=0),
        'roc_auc':   roc_auc_score(y_true, y_proba)
    }


def safe_unlink(path: Path):
    """FIX: compatibilité Python < 3.8 (missing_ok n'existe pas avant 3.8)."""
    try:
        path.unlink()
    except FileNotFoundError:
        pass


# ── Main Training ─────────────────────────────────────────────────────────────

def train_and_track():
    try:
        data = load_data(DATA_PATH)
    except FileNotFoundError as e:
        print(f"❌ {e}")
        return

    X_train = data['X_train']
    X_test  = data['X_test']
    y_train = data['y_train']
    y_test  = data['y_test']

    # FIX: validation minimale avant d'entraîner
    if X_train.shape[0] == 0:
        print("❌ X_train is empty — aborting training.")
        return

    print(f"✅ Data loaded. Train shape: {X_train.shape}")
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    baseline_models = {
        'RandomForest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        'XGBoost':      XGBClassifier(n_estimators=100, random_state=42, n_jobs=-1, eval_metric='logloss'),
        'LightGBM':     LGBMClassifier(n_estimators=100, random_state=42, n_jobs=-1, verbose=-1),
        'CatBoost':     CatBoostClassifier(iterations=100, random_state=42, verbose=0),
    }

    run_timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    print(f"\n🚀 Starting Continuous Training for {len(baseline_models)} models...")

    for name, model in baseline_models.items():
        print(f"\n🔧 Training {name}...")
        try:
            with mlflow.start_run(run_name=f"{name}_CT_{run_timestamp}"):
                # FIX: set tag challenger DANS le run (obligatoire), mais AVANT fit
                mlflow.set_tag('challenger', 'true')
                mlflow.log_params(model.get_params())
                mlflow.log_param('model_name', name)
                mlflow.log_param('stage', 'continuous_training')

                start_time = datetime.now()
                model.fit(X_train, y_train)
                duration = (datetime.now() - start_time).total_seconds()

                y_pred  = model.predict(X_test)
                y_proba = model.predict_proba(X_test)[:, 1]

                metrics = calculate_metrics(y_test, y_pred, y_proba)
                for k, v in metrics.items():
                    mlflow.log_metric(k, v)
                mlflow.log_metric('training_time_seconds', duration)

                # Log du modèle sklearn
                mlflow.sklearn.log_model(model, "model")

                # Sauvegarder un pkl nommé avec le modèle pour le champion/challenger
                tmp_pkl = TMP_DIR / f"tmp_{name}.pkl"
                with open(tmp_pkl, 'wb') as f:
                    pickle.dump(model, f)
                mlflow.log_artifact(str(tmp_pkl), artifact_path="model")
                safe_unlink(tmp_pkl)   # FIX: compatible Python < 3.8

                print(f"  ✅ {name} — ROC-AUC: {metrics['roc_auc']:.4f} ({duration:.1f}s)")

        except Exception as e:
            print(f"  ❌ {name} failed: {e}")
            import traceback
            traceback.print_exc()

    print("\n✅ Continuous Training Pipeline Completed.")


if __name__ == "__main__":
    train_and_track()