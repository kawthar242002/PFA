import os
import pandas as pd
import numpy as np
import pickle
import mlflow
import mlflow.sklearn
from datetime import datetime
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from dotenv import load_dotenv

# --- Configuration ---
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / '.env')

DAGSHUB_USERNAME = os.getenv('DAGSHUB_USERNAME', 'MLOps_PFA')
DAGSHUB_REPO     = os.getenv('DAGSHUB_REPO_NAME', 'PFA')
DAGSHUB_TOKEN    = os.getenv('DAGSHUB_TOKEN') or os.getenv('MLFLOW_TRACKING_PASSWORD')
MLFLOW_TRACKING_URI = os.getenv(
    'MLFLOW_TRACKING_URI',
    f"https://dagshub.com/{DAGSHUB_USERNAME}/{DAGSHUB_REPO}.mlflow"
)

# ── Auth: set env vars BEFORE any mlflow call (no OAuth popup) ──────────────
os.environ['MLFLOW_TRACKING_URI']      = MLFLOW_TRACKING_URI
os.environ['MLFLOW_TRACKING_USERNAME'] = os.getenv('MLFLOW_TRACKING_USERNAME', DAGSHUB_USERNAME)
os.environ['MLFLOW_TRACKING_PASSWORD'] = DAGSHUB_TOKEN or ''

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment("continuous_training_pipeline")

# --- Functions ---

def load_data(filepath):
    print(f"Loading data from {filepath}...")
    if not os.path.exists(filepath):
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

def train_and_track():
    DATA_PATH = BASE_DIR / "artifacts" / "preprocessing" / "preprocessed_data.pkl"

    try:
        data = load_data(DATA_PATH)
    except FileNotFoundError as e:
        print(f"❌ {e}")
        return

    X_train = data['X_train']
    X_test  = data['X_test']
    y_train = data['y_train']
    y_test  = data['y_test']

    print(f"✅ Data loaded. Train shape: {X_train.shape}")

    baseline_models = {
        'RandomForest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        'XGBoost':      XGBClassifier(n_estimators=100, random_state=42, n_jobs=-1, eval_metric='logloss'),
        'LightGBM':     LGBMClassifier(n_estimators=100, random_state=42, n_jobs=-1, verbose=-1),
        'CatBoost':     CatBoostClassifier(iterations=100, random_state=42, verbose=0)
    }

    run_timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    print(f"\n🚀 Starting Continuous Training for {len(baseline_models)} models...")

    for name, model in baseline_models.items():
        print(f"\n🔧 Training {name}...")
        try:
            with mlflow.start_run(run_name=f"{name}_CT_{run_timestamp}"):
                # Log params
                mlflow.log_params(model.get_params())
                mlflow.log_param('model_name', name)
                mlflow.log_param('stage', 'continuous_training')
                mlflow.set_tag('challenger', 'true')

                # Train
                start_time = datetime.now()
                model.fit(X_train, y_train)
                duration = (datetime.now() - start_time).total_seconds()

                # Predict
                y_pred  = model.predict(X_test)
                y_proba = model.predict_proba(X_test)[:, 1]

                # Metrics
                metrics = calculate_metrics(y_test, y_pred, y_proba)
                for k, v in metrics.items():
                    mlflow.log_metric(k, v)
                mlflow.log_metric('training_time_seconds', duration)

                # Log model
                mlflow.sklearn.log_model(model, "model")

                # Save model.pkl inside the artifact for champion/challenger script
                tmp_pkl = BASE_DIR / "artifacts" / "mlflow" / f"tmp_{name}.pkl"
                tmp_pkl.parent.mkdir(parents=True, exist_ok=True)
                with open(tmp_pkl, 'wb') as f:
                    pickle.dump(model, f)
                mlflow.log_artifact(str(tmp_pkl), artifact_path="model")
                tmp_pkl.unlink(missing_ok=True)

                print(f"  ✅ {name} — ROC-AUC: {metrics['roc_auc']:.4f} ({duration:.1f}s)")

        except Exception as e:
            print(f"  ❌ {name} failed: {e}")
            import traceback
            traceback.print_exc()

    print("\n✅ Continuous Training Pipeline Completed.")

if __name__ == "__main__":
    train_and_track()