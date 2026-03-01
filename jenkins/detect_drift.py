"""
Drift Detection avec Evidently >= 0.5.0
- Compare les données actuelles avec les données de référence
- Décide si un ré-entraînement est nécessaire
- Génère un rapport HTML et un fichier de décision JSON

CORRECTIONS:
- Fix API Evidently >= 0.5: TargetDriftPreset remplacé par ColumnDriftMetric
- Fix parsing du rapport dict (structure metrics changée en v0.5+)
- Imports au top du fichier (best practice)
- Meilleure gestion des exceptions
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

DRIFT_THRESHOLD = 0.3   # % de features en drift pour déclencher le retraining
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

    html = (
        f"<html><body><h1>Drift Report</h1>"
        f"<p>{reason}</p>"
        f"<p>Generated: {datetime.now()}</p></body></html>"
    )
    with open(DRIFT_REPORT_PATH, 'w') as f:
        f.write(html)

    return save_decision(True, reason)


# ─── Main ─────────────────────────────────────────────────────────────────────

def detect_drift():
    print("🔍 Drift Detection starting...\n")

    if not DATA_PATH.exists():
        print(f"❌ ERREUR CRITIQUE: Data file not found → {DATA_PATH}")
        exit(1)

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
    y_current   = pd.Series(current_data['y_train'],   name='target')
    y_reference = pd.Series(reference_data['y_train'], name='target')

    X_current.columns   = [str(c) for c in X_current.columns]
    X_reference.columns = [str(c) for c in X_reference.columns]

    ref_df = X_reference.copy()
    ref_df['target'] = y_reference.values

    cur_df = X_current.copy()
    cur_df['target'] = y_current.values

    print(f"   Reference shape : {ref_df.shape}")
    print(f"   Current shape   : {cur_df.shape}")

    try:
        _evidently_drift(ref_df, cur_df)
    except ImportError as e:
        print(f"⚠️  Evidently import error: {e}")
        print("   Falling back to manual drift detection (KS test)...")
        _manual_drift_detection(ref_df, cur_df)
    except Exception as e:
        print(f"⚠️  Evidently error: {e}")
        import traceback
        traceback.print_exc()
        print("   Falling back to manual drift detection...")
        _manual_drift_detection(ref_df, cur_df)


def _evidently_drift(ref_df: pd.DataFrame, cur_df: pd.DataFrame):
    """
    Détection avec Evidently >= 0.5.0
    CORRECTION: TargetDriftPreset remplacé par ColumnDriftMetric sur la colonne 'target'
                Le parsing du dict a changé en v0.5 — on utilise maintenant result_json
    """
    from evidently.report import Report
    from evidently.metric_preset import DataDriftPreset
    # FIX: TargetDriftPreset n'existe plus en >= 0.5 — on utilise ColumnDriftMetric
    from evidently.metrics import ColumnDriftMetric

    report = Report(metrics=[
        DataDriftPreset(),
        ColumnDriftMetric(column_name='target'),   # ← FIX: remplace TargetDriftPreset
    ])

    report.run(reference_data=ref_df, current_data=cur_df)

    # Sauvegarder le rapport HTML
    report.save_html(str(DRIFT_REPORT_PATH))
    print(f"✅ HTML report saved to {DRIFT_REPORT_PATH}")

    # ── FIX: parsing correct pour Evidently >= 0.5 ────────────────────────────
    report_dict = report.as_dict()
    metrics_list = report_dict.get('metrics', [])

    n_drifted     = 0
    n_total       = 0
    drift_share   = 0.0
    dataset_drift = False

    for metric in metrics_list:
        # En v0.5+ la clé est 'metric_id' ou 'metric', selon la version exacte
        metric_id = metric.get('metric_id', metric.get('metric', ''))
        result    = metric.get('result', {})

        # FIX: chercher DatasetDriftMetric (inclus dans DataDriftPreset)
        if 'DatasetDrift' in metric_id or metric_id == 'DatasetDriftMetric':
            dataset_drift = result.get('dataset_drift', False)
            drift_share   = result.get('share_of_drifted_columns', 0.0)
            n_drifted     = result.get('number_of_drifted_columns', 0)
            n_total       = result.get('number_of_columns', 0)
            break

    # FIX: fallback si le parsing ci-dessus ne trouve rien (structure v0.5 vary)
    if n_total == 0:
        for metric in metrics_list:
            result = metric.get('result', {})
            if 'share_of_drifted_columns' in result:
                dataset_drift = result.get('dataset_drift', False)
                drift_share   = result.get('share_of_drifted_columns', 0.0)
                n_drifted     = result.get('number_of_drifted_columns', 0)
                n_total       = result.get('number_of_columns', len(ref_df.columns))
                break

    print(f"\n📊 Drift Summary (Evidently):")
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
        "method": "evidently",
        "drift_share": drift_share,
        "n_drifted": n_drifted,
        "n_total": n_total,
        "dataset_drift": dataset_drift
    })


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

    drift_share    = n_drifted / n_total if n_total > 0 else 0
    should_retrain = drift_share >= DRIFT_THRESHOLD

    print(f"\n📊 Manual Drift Summary (KS test):")
    print(f"   Features analysed : {n_total}")
    print(f"   Features drifted  : {n_drifted}")
    print(f"   Drift share       : {drift_share:.1%}")

    drifted_html = "".join(f"<li>{c}</li>" for c in drifted_cols[:20])
    status_class = 'warn' if should_retrain else 'ok'
    html = f"""<!DOCTYPE html>
<html>
<head>
  <title>Drift Report (KS Test)</title>
  <style>
    body  {{ font-family: Arial, sans-serif; padding: 2rem; max-width: 900px; margin: auto; }}
    h1    {{ color: #2c3e50; }}
    h2    {{ color: #34495e; margin-top: 2rem; }}
    .ok   {{ color: #27ae60; font-weight: bold; }}
    .warn {{ color: #e74c3c; font-weight: bold; }}
    table {{ border-collapse: collapse; width: 100%; }}
    th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
    th    {{ background-color: #2c3e50; color: white; }}
    tr:nth-child(even) {{ background-color: #f2f2f2; }}
  </style>
</head>
<body>
  <h1>🔍 Drift Detection Report (KS Test)</h1>
  <p><b>Generated:</b> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>

  <h2>Summary</h2>
  <table>
    <tr><th>Metric</th><th>Value</th></tr>
    <tr><td>Features analysed</td><td>{n_total}</td></tr>
    <tr><td>Features drifted</td>
        <td class="{status_class}">{n_drifted} ({drift_share:.1%})</td></tr>
    <tr><td>Threshold</td><td>{DRIFT_THRESHOLD:.1%}</td></tr>
    <tr><td>Decision</td>
        <td class="{status_class}">{'⚠️ RETRAIN REQUIRED' if should_retrain else '✅ NO RETRAIN NEEDED'}</td></tr>
  </table>

  <h2>Drifted Features</h2>
  {"<ul>" + drifted_html + "</ul>" if drifted_cols else "<p class='ok'>No drifted features detected.</p>"}
</body>
</html>"""

    with open(DRIFT_REPORT_PATH, 'w') as f:
        f.write(html)
    print(f"✅ HTML report saved to {DRIFT_REPORT_PATH}")

    reason = (
        f"Drift detected (KS test): {drift_share:.1%} of features drifted"
        if should_retrain
        else f"No significant drift (KS test): {drift_share:.1%} drifted"
    )

    save_decision(should_retrain, reason, {
        "method": "ks_test",
        "drift_share": drift_share,
        "n_drifted": n_drifted,
        "n_total": n_total,
        "drifted_columns": drifted_cols[:20]
    })


if __name__ == "__main__":
    detect_drift()