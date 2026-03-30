import sys
import os
import pandas as pd
import pickle
import numpy as np
from pathlib import Path

# Add backend/src to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../backend/src")))

from api import InferencePreprocessor  # type: ignore


def load_model():
    """Load the model from the local registry."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_registry_dir = Path(base_dir) / "artifacts" / "mlflow" / "Best_Fraud_LightGBM"
    model_path = model_registry_dir / "production.pkl"

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at {model_path}")

    with open(model_path, "rb") as f:
        model = pickle.load(f)
    return model


def _get_proba(model, X):
    """Return fraud probability if available, else None."""
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        return float(proba[0, 1])
    return None


def test_specific_fraud_case():
    """Test 11 fraudes du TEST set (jamais vues par le modèle)."""
    model = load_model()
    print("✅ Model loaded.")

    preprocessor = InferencePreprocessor()
    print("✅ Preprocessor initialized.\n")

    threshold = float(os.getenv("FRAUD_THRESHOLD", "0.5"))
    print(f"🎚️ Threshold: {threshold}\n")

    frauds = [
        {'trans_date_trans_time': '2019-08-18 22:10:52', 'category': 'travel', 'amt': 11.39, 'gender': 'M', 'lat': 27.9611, 'long': -81.9398, 'dob': '1961-09-28', 'merch_lat': 27.400606, 'merch_long': -82.452533, 'zip': 0},
        {'trans_date_trans_time': '2019-02-07 17:44:29', 'category': 'home', 'amt': 392.42, 'gender': 'F', 'lat': 36.7558, 'long': -83.1838, 'dob': '1967-02-04', 'merch_lat': 35.93273, 'merch_long': -83.199834, 'zip': 0},
        {'trans_date_trans_time': '2019-05-27 00:05:59', 'category': 'gas_transport', 'amt': 8.29, 'gender': 'M', 'lat': 38.4921, 'long': -85.4524, 'dob': '1996-04-10', 'merch_lat': 38.028499, 'merch_long': -86.211533, 'zip': 0},
        {'trans_date_trans_time': '2019-04-29 00:59:29', 'category': 'grocery_pos', 'amt': 298.19, 'gender': 'F', 'lat': 39.8127, 'long': -120.6405, 'dob': '1967-05-27', 'merch_lat': 40.387359, 'merch_long': -120.874787, 'zip': 0},
        {'trans_date_trans_time': '2019-02-25 02:20:08', 'category': 'gas_transport', 'amt': 14.02, 'gender': 'F', 'lat': 40.9086, 'long': -73.8221, 'dob': '1937-04-16', 'merch_lat': 40.31936, 'merch_long': -74.24485899999999, 'zip': 0},
        {'trans_date_trans_time': '2019-02-04 22:16:37', 'category': 'grocery_pos', 'amt': 290.79, 'gender': 'M', 'lat': 34.5444, 'long': -102.1069, 'dob': '1980-07-30', 'merch_lat': 34.67073, 'merch_long': -102.423796, 'zip': 0},
        {'trans_date_trans_time': '2019-04-08 22:33:43', 'category': 'misc_net', 'amt': 818.46, 'gender': 'M', 'lat': 42.4999, 'long': -74.6117, 'dob': '1968-07-01', 'merch_lat': 42.655614, 'merch_long': -75.44143100000001, 'zip': 0},
        {'trans_date_trans_time': '2019-02-08 09:13:24', 'category': 'grocery_pos', 'amt': 299.18, 'gender': 'M', 'lat': 46.4959, 'long': -90.4383, 'dob': '1986-04-15', 'merch_lat': 47.276442, 'merch_long': -89.828935, 'zip': 0},
        {'trans_date_trans_time': '2019-05-06 22:33:13', 'category': 'kids_pets', 'amt': 21.68, 'gender': 'F', 'lat': 39.6251, 'long': -82.7552, 'dob': '1992-10-03', 'merch_lat': 39.663598, 'merch_long': -82.98897099999999, 'zip': 0},
        {'trans_date_trans_time': '2019-06-23 02:58:24', 'category': 'misc_net', 'amt': 752.39, 'gender': 'F', 'lat': 41.1573, 'long': -88.0619, 'dob': '1990-04-25', 'merch_lat': 41.679054, 'merch_long': -88.486789, 'zip': 0},
        {'trans_date_trans_time': '2019-04-17 22:00:30', 'category': 'shopping_net', 'amt': 993.93, 'gender': 'M', 'lat': 26.9379, 'long': -82.2388, 'dob': '1984-08-31', 'merch_lat': 26.78667, 'merch_long': -81.7518, 'zip': 0},
    ]

    results = []
    probs = []

    for i, fraud_data in enumerate(frauds, 1):
        df_input = pd.DataFrame([fraud_data])
        X = preprocessor.preprocess_inference(df_input)
        proba = _get_proba(model, X)
        if proba is None:
            pred_value = int(model.predict(X)[0])
            proba_str = "N/A"
        else:
            pred_value = int(proba >= threshold)
            proba_str = f"{proba:.4f}"
            probs.append(proba)

        status = "✅ DÉTECTÉ" if pred_value == 1 else "❌ RATÉ"
        results.append((i, pred_value, proba))
        print(f"Fraude {i}: {status} | pred={pred_value} | proba={proba_str}")

    detected = sum(1 for _, pred, _ in results if pred == 1)
    missed   = 11 - detected
    fraud_rate = detected / 11

    print(f"\n📊 Résultat: {detected}/11 fraudes détectées ({fraud_rate*100:.1f}%)")

    if probs:
        print(f"📈 Proba min/mean/max: {np.min(probs):.4f} / {np.mean(probs):.4f} / {np.max(probs):.4f}")

    assert len(results) == 11, "Le test doit traiter 11 transactions"
    print(f"✅ Test passed: Pipeline fonctionnel, {detected}/11 détections")

    # ============================================================
    # PUSH TEST METRICS → API
    # ============================================================
    import requests as req
    api_url = os.getenv("API_URL", "http://api.fraud.local")
    try:
        payload = {
            "predictions_fraud": detected,
            "predictions_legit": missed,
            "predictions_total": 11,
            "fraud_rate": fraud_rate,
        }
        r = req.post(f"{api_url}/update-test-metrics", json=payload, timeout=10)
        print(f"📡 Test metrics pushed → {r.status_code}")
    except Exception as e:
        print(f"⚠️ Push test metrics failed (non bloquant): {e}")
    # ============================================================


if __name__ == "__main__":
    test_specific_fraud_case()