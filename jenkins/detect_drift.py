"""
Data Drift Detection
- Compare reference vs current data
- Génère un rapport HTML
- Décide si retraining nécessaire
Compatible Evidently 0.3.2
"""

import os
import json
import pickle
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset

# ───────────────────────────────────────────────────────────────
# Paths
# ───────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

REPORT_DIR = BASE_DIR / "artifacts" / "jenkins" / "reports"
DRIFT_REPORT_PATH = REPORT_DIR / "drift_report.html"
DRIFT_DECISION_PATH = REPORT_DIR / "drift_decision.json"
CHAMPION_PATH = BASE_DIR / "artifacts" / "jenkins" / "champion.json"

DATA_PATH = BASE_DIR / "artifacts" / "preprocessing" / "preprocessed_data.pkl"
REFERENCE_PATH = BASE_DIR / "artifacts" / "preprocessing" / "reference_data.pkl"

DRIFT_THRESHOLD = 0.3  # % features driftées

# ───────────────────────────────────────────────────────────────
# Helpers
# ───────────────────────────────────────────────────────────────
def load_champion_metrics():
    if not CHAMPION_PATH.exists():
        print("⚠️ No champion found.")
        return None
    with open(CHAMPION_PATH) as f:
        return json.load(f)


def write_decision(should_retrain: bool, reason: str, drift_score: float):
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    decision = {
        "should_retrain": should_retrain,
        "reason": reason,
        "drift_score": drift_score,
        "evaluated_at": datetime.now().isoformat(),
    }

    with open(DRIFT_DECISION_PATH, "w") as f:
        json.dump(decision, f, indent=2)

    status = "🔴 RETRAINING REQUIRED" if should_retrain else "✅ NO RETRAINING NEEDED"
    print(f"\n{status}")
    print(f"Reason: {reason}")
    print(f"Decision saved to: {DRIFT_DECISION_PATH}")


# ───────────────────────────────────────────────────────────────
# Main Drift Logic
# ───────────────────────────────────────────────────────────────
def detect_drift():
    print("🔍 Starting Data Drift Detection...\n")

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Missing data file: {DATA_PATH}")

    # Charger données actuelles
    with open(DATA_PATH, "rb") as f:
        current_data = pickle.load(f)

    # Si pas de référence → initialiser
    if not REFERENCE_PATH.exists():
        print("⚠️ No reference data found. Initializing reference snapshot.")
        with open(REFERENCE_PATH, "wb") as f:
            pickle.dump(current_data, f)

        write_decision(
            should_retrain=True,
            reason="no_reference_data",
            drift_score=1.0,
        )
        return

    # Charger référence
    with open(REFERENCE_PATH, "rb") as f:
        reference_data = pickle.load(f)

    ref_df = pd.DataFrame(reference_data["X_train"])
    curr_df = pd.DataFrame(current_data["X_train"])

    # ─────────────────────────────
    # Run Evidently Drift Report
    # ─────────────────────────────
    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=ref_df, current_data=curr_df)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report.save_html(str(DRIFT_REPORT_PATH))
    print(f"📊 Drift report saved to {DRIFT_REPORT_PATH}")

    result = report.as_dict()
    drift_metrics = result["metrics"][0]["result"]

    n_drifted = drift_metrics.get("number_of_drifted_columns", 0)
    n_total = drift_metrics.get("number_of_columns", 1)

    drift_score = n_drifted / n_total if n_total > 0 else 0.0
    dataset_drifted = drift_metrics.get("dataset_drift", False)

    print(f"Drift Score: {drift_score:.2%} ({n_drifted}/{n_total} features drifted)")

    # ─────────────────────────────
    # Decision
    # ─────────────────────────────
    should_retrain = dataset_drifted or drift_score > DRIFT_THRESHOLD

    reason = []
    if dataset_drifted:
        reason.append("dataset_drift_detected")
    if drift_score > DRIFT_THRESHOLD:
        reason.append(f"drift_score_{drift_score:.2%}_above_threshold")
    if not reason:
        reason.append("no_significant_drift")

    write_decision(
        should_retrain=should_retrain,
        reason="|".join(reason),
        drift_score=drift_score,
    )


if __name__ == "__main__":
    detect_drift()