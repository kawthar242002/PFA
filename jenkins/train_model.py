import os
import gzip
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
import numpy as np


# --- Configuration ---
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / '.env')

DAGSHUB_USERNAME = os.getenv('DAGSHUB_USERNAME', 'MLOps_PFA')
DAGSHUB_REPO = os.getenv('DAGSHUB_REPO_NAME', 'PFA')
MLFLOW_TRACKING_URI = os.getenv('MLFLOW_TRACKING_URI', f"https://dagshub.com/{DAGSHUB_USERNAME}/{DAGSHUB_REPO}.mlflow")

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment("continuous_training_pipeline")

# --- Functions ---

def load_data(filepath):
    """Charge les données preprocessées (supporte gzip et pickle normal)."""
    print(f"Chargement des données depuis {filepath}...")
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Fichier de données non trouvé: {filepath}")
    try:
        # Essai avec gzip (fichier compressé)
        with gzip.open(filepath, 'rb') as f:
            data = pickle.load(f)
        print("   ✅ Fichier chargé (format gzip compressé)")
    except Exception:
        # Fallback pickle normal
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        print("   ✅ Fichier chargé (format pickle normal)")
    return data

def calculate_metrics(y_true, y_pred, y_proba):
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred),
        'recall': recall_score(y_true, y_pred),
        'f1_score': f1_score(y_true, y_pred),
        'roc_auc': roc_auc_score(y_true, y_proba)
    }

def train_and_track():
    """Fonction principale d'entraînement."""
    
    DATA_PATH = BASE_DIR / "artifacts" / "preprocessing" / "preprocessed_data.pkl"
    
    # 1. Chargement
    try:
        data = load_data(DATA_PATH)
    except FileNotFoundError:
        print(f"Error: Data file not found at {DATA_PATH}")
        return

    X_train = data['X_train']
    X_test = data['X_test']
    y_train = data['y_train']
    y_test = data['y_test']

    print(f"Data loaded. Train shape: {X_train.shape}")

    print(f"y_train distribution: {np.bincount(y_train.astype(int))}")
    print(f"y_test distribution: {np.bincount(y_test.astype(int))}")
    print(f"Fraud rate train: {y_train.mean():.4f}")
    print(f"Fraud rate test: {y_test.mean():.4f}")

    # 2. Définition des modèles
    baseline_models = {
    'RandomForest': RandomForestClassifier(n_estimators=50, max_depth=10, class_weight='balanced', random_state=42, n_jobs=-1),
    'XGBoost': XGBClassifier(n_estimators=100, random_state=42, n_jobs=-1, eval_metric='logloss', scale_pos_weight=677),
    'LightGBM': LGBMClassifier(n_estimators=100, random_state=42, n_jobs=-1, verbose=-1, class_weight='balanced'),
    'CatBoost': CatBoostClassifier(iterations=100, random_state=42, verbose=0, auto_class_weights='Balanced')
}

    # 3. Entraînement et Tracking
    run_timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    print(f"🚀 Starting Continuous Training for {len(baseline_models)} models...")

    for name, model in baseline_models.items():
        print(f"Training {name}...")
        
        with mlflow.start_run(run_name=f"{name}_CT_{run_timestamp}"):
            mlflow.log_params(model.get_params())
            mlflow.log_param('model_name', name)
            mlflow.log_param('stage', 'continuous_training')
            mlflow.log_param('data_source', str(DATA_PATH))
            
            start_time = datetime.now()
            model.fit(X_train, y_train)
            duration = (datetime.now() - start_time).total_seconds()
            
            y_pred = model.predict(X_test)
            y_proba = model.predict_proba(X_test)[:, 1]
            
            metrics = calculate_metrics(y_test, y_pred, y_proba)
            
            for k, v in metrics.items():
                mlflow.log_metric(k, v)
            mlflow.log_metric('training_time_seconds', duration)
            
            print(f"  --> {name} finished. ROC-AUC: {metrics['roc_auc']:.4f} ({duration:.1f}s)")
            
            mlflow.sklearn.log_model(model, "model")

    print("\n✅ Continuous Training Pipeline Completed.")

if __name__ == "__main__":
    train_and_track()