"""
Drift Detection avec Evidently >= 0.5.0
- Compare les données actuelles avec les données de référence
- Décide si un ré-entraînement est nécessaire
- Génère un rapport HTML et un fichier de décision JSON
"""
import os
import json
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv

# ─── Chemins ──────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / '.env')

DATA_PATH           = BASE_DIR / "artifacts" / "preprocessing" / "preprocessed_data.pkl"
REFERENCE_DATA_PATH = BASE_DIR / "artifacts" / "preprocessing" / "reference_data.pkl"
REPORTS_DIR         = BASE_DIR / "artifacts" / "jenkins" / "reports"
DRIFT_REPORT_PATH   = REPORTS_DIR / "drift_report.html"
DRIFT_DECISION_PATH = REPORTS_DIR / "drift_decision.json"

DRIFT_THRESHOLD     = 0.3   # % de features en drift pour déclencher le retraining
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# ─── Helpers ──────────────────────────────────────────────────────────────────

def load_pkl(path):
    with open(path, 'rb') as f:
        return pickle.load(f)

def save_decision(should_retrain: bool, reason: str, details: dict = None):
    decision = {
        "should_retrain": should_retrain,
        "reason": reason,
        "timestamp": datetime.now().isoformat(),
        "details": details or {}
    }
    with open(DRIFT_DECISION_PATH, 'w') as f:
        json.dump(decision, f, indent=2)
    print(f"\n📄 Decision saved: should_retrain={should_retrain} | {reason}")
    return decision

def force_retrain(reason: str):
    """Force retraining and save current data as reference."""
    data = load_pkl(DATA_PATH)
    with open(REFERENCE_DATA_PATH, 'wb') as f:
        pickle.dump(data, f)
    
    # Generate an empty placeholder HTML report
    html = f"<html><body><h1>Drift Report</h1><p>{reason}</p><p>Generated: {datetime.now()}</p></body></html>"
    with open(DRIFT_REPORT_PATH, 'w') as f:
        f.write(html)
    
    return save_decision(True, reason)

# ─── Main ─────────────────────────────────────────────────────────────────────

def detect_drift():
    print("🔍 Drift Detection starting...\n")

    # ── Vérifier que les données existent ─────────────────────────────────────
    if not DATA_PATH.exists():
        print(f"❌ ERREUR CRITIQUE: Data file not found → {DATA_PATH}")
        exit(1)

    # ── Pas de données de référence → premier run ──────────────────────────────
    if not REFERENCE_DATA_PATH.exists():
        print("⚠️  No reference data found. Saving current as reference and forcing retraining.")
        force_retrain("No reference data — first run, forcing initial training.")
        return

    # ── Charger les données ────────────────────────────────────────────────────
    print("📦 Loading data...")
    current_data   = load_pkl(DATA_PATH)
    reference_data = load_pkl(REFERENCE_DATA_PATH)

    X_current   = pd.DataFrame(current_data['X_train'])
    X_reference = pd.DataFrame(reference_data['X_train'])
    y_current   = pd.Series(current_data['y_train'], name='target')
    y_reference = pd.Series(reference_data['y_train'], name='target')

    # Aligner les colonnes
    X_current.columns   = [str(c) for c in X_current.columns]
    X_reference.columns = [str(c) for c in X_reference.columns]

    ref_df = X_reference.copy()
    ref_df['target'] = y_reference.values

    cur_df = X_current.copy()
    cur_df['target'] = y_current.values

    print(f"   Reference shape : {ref_df.shape}")
    print(f"   Current shape   : {cur_df.shape}")

    # ── Détection de drift avec Evidently ─────────────────────────────────────
    try:
        # Nouvelle API Evidently >= 0.5.0
        from evidently.report import Report
        from evidently.metric_preset import DataDriftPreset, TargetDriftPreset

        report = Report(metrics=[
            DataDriftPreset(),
            TargetDriftPreset(),
        ])

        report.run(reference_data=ref_df, current_data=cur_df)

        # Sauvegarder le rapport HTML — nouvelle API
        report.save_html(str(DRIFT_REPORT_PATH))
        print(f"✅ HTML report saved to {DRIFT_REPORT_PATH}")

        # Extraire les métriques du rapport
        report_dict = report.as_dict()
        
        # Compter les features en drift
        metrics_list = report_dict.get('metrics', [])
        
        n_drifted    = 0
        n_total      = 0
        drift_share  = 0.0
        dataset_drift = False

        for metric in metrics_list:
            metric_id = metric.get('metric', '')
            result    = metric.get('result', {})
            
            if 'DatasetDriftMetric' in metric_id:
                dataset_drift = result.get('dataset_drift', False)
                drift_share   = result.get('share_of_drifted_columns', 0.0)
                n_drifted     = result.get('number_of_drifted_columns', 0)
                n_total       = result.get('number_of_columns', 0)
                break

        print(f"\n📊 Drift Summary:")
        print(f"   Features analysed : {n_total}")
        print(f"   Features drifted  : {n_drifted}")
        print(f"   Drift share       : {drift_share:.1%}")
        print(f"   Dataset drift     : {dataset_drift}")

        should_retrain = dataset_drift or (drift_share >= DRIFT_THRESHOLD)
        
        if should_retrain:
            reason = f"Drift detected: {drift_share:.1%} of features drifted (threshold: {DRIFT_THRESHOLD:.1%})"
            print(f"\n🚨 {reason}")
        else:
            reason = f"No significant drift: {drift_share:.1%} of features drifted (threshold: {DRIFT_THRESHOLD:.1%})"
            print(f"\n✅ {reason}")

        save_decision(should_retrain, reason, {
            "drift_share": drift_share,
            "n_drifted": n_drifted,
            "n_total": n_total,
            "dataset_drift": dataset_drift
        })

    except ImportError as e:
        print(f"⚠️  Evidently import error: {e}")
        print("   Falling back to manual drift detection (KS test)...")
        _manual_drift_detection(ref_df, cur_df)

    except Exception as e:
        print(f"⚠️  Evidently error: {e}")
        print("   Falling back to manual drift detection...")
        _manual_drift_detection(ref_df, cur_df)


def _manual_drift_detection(ref_df: pd.DataFrame, cur_df: pd.DataFrame):
    """Fallback: détection de drift manuelle avec KS test (scipy)."""
    from scipy import stats

    feature_cols = [c for c in ref_df.columns if c != 'target']
    n_drifted    = 0
    n_total      = len(feature_cols)
    drifted_cols = []

    for col in feature_cols:
        try:
            ref_vals = ref_df[col].dropna().values
            cur_vals = cur_df[col].dropna().values
            if len(ref_vals) == 0 or len(cur_vals) == 0:
                continue
            _, p_value = stats.ks_2samp(ref_vals, cur_vals)
            if p_value < 0.05:
                n_drifted += 1
                drifted_cols.append(col)
        except Exception:
            continue

    drift_share   = n_drifted / n_total if n_total > 0 else 0
    should_retrain = drift_share >= DRIFT_THRESHOLD

    print(f"\n📊 Manual Drift Summary (KS test):")
    print(f"   Features analysed : {n_total}")
    print(f"   Features drifted  : {n_drifted}")
    print(f"   Drift share       : {drift_share:.1%}")

    # Générer un rapport HTML simple
    drifted_html = "".join(f"<li>{c}</li>" for c in drifted_cols[:20])
    html = f"""<html><head><title>Drift Report</title>
    <style>body{{font-family:sans-serif;padding:2rem}}h1{{color:#333}}
    .ok{{color:green}}.warn{{color:red}}</style></head>
    <body><h1>Drift Detection Report (KS Test)</h1>
    <p>Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
    <h2>Summary</h2>
    <p>Features analysed: <b>{n_total}</b></p>
    <p>Features drifted: <b class="{'warn' if should_retrain else 'ok'}">{n_drifted} ({drift_share:.1%})</b></p>
    <p>Threshold: {DRIFT_THRESHOLD:.1%}</p>
    <p>Decision: <b class="{'warn' if should_retrain else 'ok'}">{'⚠️ RETRAIN' if should_retrain else '✅ NO RETRAIN'}</b></p>
    <h2>Drifted Features</h2><ul>{drifted_html}</ul>
    </body></html>"""

    with open(DRIFT_REPORT_PATH, 'w') as f:
        f.write(html)
    print(f"✅ HTML report saved to {DRIFT_REPORT_PATH}")

    if should_retrain:
        reason = f"Drift detected (KS test): {drift_share:.1%} of features drifted"
    else:
        reason = f"No significant drift (KS test): {drift_share:.1%} drifted"

    save_decision(should_retrain, reason, {
        "method": "ks_test",
        "drift_share": drift_share,
        "n_drifted": n_drifted,
        "n_total": n_total,
        "drifted_columns": drifted_cols[:20]
    })


if __name__ == "__main__":
    detect_drift()