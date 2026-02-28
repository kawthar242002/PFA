import os
import json
import pickle
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv
from evidently import Report
from evidently.presets import DataDriftPreset, ClassificationPreset

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / '.env')

DRIFT_REPORT_PATH = BASE_DIR / "artifacts" /"jenkins" / "reports" / "drift_report.html"
DRIFT_DECISION_PATH = BASE_DIR / "artifacts" /"jenkins" / "reports" / "drift_decision.json"
CHAMPION_PATH = BASE_DIR / "artifacts" /"jenkins" / "champion.json"
DATA_PATH = BASE_DIR / "artifacts" / "preprocessing" / "preprocessed_data.pkl"
REFERENCE_PATH = BASE_DIR / "artifacts" / "preprocessing" / "reference_data.pkl"

DRIFT_THRESHOLD = 0.3       # % de features driftées pour déclencher retraining
PERF_DROP_THRESHOLD = 0.02  # Chute de ROC-AUC acceptable

def load_champion_metrics():
    if not CHAMPION_PATH.exists():
        print("⚠️ No champion found. Forcing retraining.")
        return None
    with open(CHAMPION_PATH) as f:
        return json.load(f)

def detect_drift():
    os.makedirs(BASE_DIR / "reports", exist_ok=True)
    os.makedirs(DRIFT_REPORT_PATH.parent, exist_ok=True)
    os.makedirs(DRIFT_DECISION_PATH.parent, exist_ok=True)

    # Charger données
    with open(DATA_PATH, 'rb') as f:
        current_data = pickle.load(f)
    
    # Données de référence (snapshot du dernier training réussi)
    if not REFERENCE_PATH.exists():
        print("⚠️ No reference data found. Saving current as reference and forcing retraining.")
        with open(REFERENCE_PATH, 'wb') as f:
            pickle.dump(current_data, f)
        
        # On ne s'arrête plus ici, on définit juste la raison pour forcer l'entrainement.
        # Les données actuelles deviendront les données de référence pour ce run.
        reference_data = current_data
        forced_retrain_reason = "no_reference_data"
        forced_retrain = True
    else:
        with open(REFERENCE_PATH, 'rb') as f:
            reference_data = pickle.load(f)
        forced_retrain_reason = None
        forced_retrain = False

    # Préparer DataFrames pour Evidently
    ref_df = pd.DataFrame(reference_data['X_train'])
    curr_df = pd.DataFrame(current_data['X_train'])

    # Rapport de Data Drift
    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=ref_df, current_data=curr_df)
    
    try:
        # Evidently >= 0.1.59
        report.save_html(str(DRIFT_REPORT_PATH))
    except AttributeError:
        try:
            # Fallback older versions or alternate API
            report.save(str(DRIFT_REPORT_PATH))
        except AttributeError:
            # If all else fails, just save the JSON result instead of HTML
            # to prevent the pipeline from crashing completely, and create a dummy HTML
            import json
            result_dict = report.as_dict()
            with open(str(DRIFT_REPORT_PATH).replace('.html', '.json'), 'w') as f:
                json.dump(result_dict, f)
            with open(str(DRIFT_REPORT_PATH), 'w') as f:
                f.write("<html><body><h1>Evidently API Error</h1><p>Could not generate HTML report due to API changes. Please check the JSON output.</p></body></html>")
        
    print(f"📊 Drift report saved to {DRIFT_REPORT_PATH}")

    # Extraire les résultats
    result = report.as_dict()
    drift_metrics = result['metrics'][0]['result']
    
    n_drifted = drift_metrics['number_of_drifted_columns']
    n_total = drift_metrics['number_of_columns']
    drift_score = n_drifted / n_total
    dataset_drifted = drift_metrics['dataset_drift']

    print(f"🔍 Drift Score: {drift_score:.2%} ({n_drifted}/{n_total} features drifted)")

    # Vérifier performance drift
    champion = load_champion_metrics()
    perf_dropped = False
    if champion:
        # Simuler évaluation du champion sur nouvelles données
        # En pratique: charger le modèle champion et l'évaluer sur X_test courant
        champion_roc = champion.get('roc_auc', 1.0)
        # Placeholder: dans un vrai système, recalculer sur nouvelles données
        print(f"🏆 Champion ROC-AUC at training time: {champion_roc:.4f}")

    # Décision finale
    if forced_retrain:
        should_retrain = True
        reason = [forced_retrain_reason]
    else:
        should_retrain = dataset_drifted or drift_score > DRIFT_THRESHOLD
        reason = []
        if dataset_drifted:
            reason.append(f"dataset_drift_detected")
        if drift_score > DRIFT_THRESHOLD:
            reason.append(f"drift_score_{drift_score:.2%}_above_threshold")
        if not reason:
            reason.append("no_significant_drift")

    _write_decision(
        should_retrain=should_retrain,
        reason="|".join(reason),
        drift_score=drift_score
    )

def _write_decision(should_retrain: bool, reason: str, drift_score: float):
    decision = {
        "should_retrain": should_retrain,
        "reason": reason,
        "drift_score": drift_score,
        "evaluated_at": datetime.now().isoformat()
    }
    # ✅ Utiliser le bon path (même dossier que DRIFT_DECISION_PATH)
    os.makedirs(DRIFT_DECISION_PATH.parent, exist_ok=True)
    
    with open(DRIFT_DECISION_PATH, 'w') as f:
        json.dump(decision, f, indent=2)
    
    status = "🔴 RETRAINING REQUIRED" if should_retrain else "✅ NO RETRAINING NEEDED"
    print(f"\n{status}")
    print(f"   Reason: {reason}")
    print(f"   Decision saved to: {DRIFT_DECISION_PATH}")

if __name__ == "__main__":
    detect_drift()