import os
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv
from evidently import Report
from evidently.presets import DataDriftPreset
import requests  # AJOUT

# --- Configuration ---
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / '.env')

REFERENCE_DATA_PATH = BASE_DIR / "data" / "raws" / "fraud_600k.csv"
NEW_DATA_PATH = BASE_DIR / "data" / "raws" / "new_data.csv"
REPORT_PATH = BASE_DIR / "artifacts" / "jenkins" / "drift_report.html"
FEATURES = ['amt', 'category', 'gender', 'city_pop', 'merch_lat', 'merch_long']
DRIFT_THRESHOLD = 0.3


def load_data(path, label):
    print(f"📂 Chargement {label} depuis {path}...")
    if not os.path.exists(path):
        raise FileNotFoundError(f"❌ Fichier non trouvé: {path}")
    df = pd.read_csv(path)
    print(f"   ✅ {label} chargé : {df.shape[0]} lignes, {df.shape[1]} colonnes")
    return df


def write_result(value):
    os.makedirs(BASE_DIR / "artifacts" / "jenkins", exist_ok=True)
    with open(BASE_DIR / "artifacts" / "jenkins" / "drift_result.txt", "w") as f:
        f.write(value)


def main():
    print("=" * 50)
    print("🔍 Data Drift Detection - Evidently AI")
    print("=" * 50)

    # 1. Charger les données
    try:
        reference_df = load_data(REFERENCE_DATA_PATH, "Reference Data (fraud_600k)")
        new_df = load_data(NEW_DATA_PATH, "New Data")
    except FileNotFoundError as e:
        print(e)
        print("⚠️  Pas de nouvelles données trouvées. Pas de drift détecté.")
        print("DRIFT_DETECTED=false")
        write_result("false")

        # AJOUT : notifier l'API même en cas d'absence de données
        try:
            api_url = os.getenv("API_URL", "http://fraud-backend-service.fraud-detection.svc.cluster.local:8000")
            requests.post(f"{api_url}/update-drift-metrics", json={
                "drift_detected": False,
                "drift_score": 0.0,
                "drifted_features_count": 0,
            }, timeout=5)
        except Exception:
            pass

        return

    # 2. Garder seulement les features utiles
    reference_df = reference_df[FEATURES]
    new_df = new_df[FEATURES]

    # 3. Lancer le rapport Evidently
    print("\n📊 Calcul du drift avec Evidently...")
    report = Report([DataDriftPreset()])
    my_eval = report.run(new_df, reference_df)

    # 4. Sauvegarder le rapport HTML
    os.makedirs(REPORT_PATH.parent, exist_ok=True)
    my_eval.save_html(str(REPORT_PATH))
    print(f"📄 Rapport HTML sauvegardé : {REPORT_PATH}")

    # 5. Extraire le résultat du drift
    result = my_eval.dict()

    drift_share = 0
    drifted = 0
    total = len(FEATURES)

    # Chercher DriftedColumnsCount dans les métriques
    for metric in result.get('metrics', []):
        metric_name = metric.get('metric_name', '')
        if 'DriftedColumnsCount' in metric_name:
            value = metric.get('value', {})
            drift_share = value.get('share', 0)
            drifted = int(value.get('count', 0))
            break

    print(f"\n📈 Résultats :")
    print(f"   - Features analysées     : {total}")
    print(f"   - Features driftées      : {drifted}")
    print(f"   - Share of drift         : {drift_share:.2%}")
    print(f"   - Seuil configuré        : {DRIFT_THRESHOLD:.2%}")

    # 6. Décision
    if drift_share > DRIFT_THRESHOLD:
        print("\n🚨 DRIFT DÉTECTÉ ! → Réentraînement nécessaire.")
        drift_detected = "true"
    else:
        print("\n✅ Pas de drift significatif. → Réentraînement non nécessaire.")
        drift_detected = "false"

    write_result(drift_detected)
    print(f"\nDRIFT_DETECTED={drift_detected}")

    # ── Sauvegarder drift_summary.json ──
    import json
    summary = {
        "drift_score": round(float(drift_share), 4),
        "drifted_features": drifted
    }
    with open(BASE_DIR / "artifacts" / "jenkins" / "drift_summary.json", "w") as f:
        json.dump(summary, f)
    print(f"📄 drift_summary.json sauvegardé")

    # ── AJOUT : notifier l'API pour mettre à jour les métriques Prometheus ──
    try:
        api_url = os.getenv("API_URL", "http://fraud-backend-service.fraud-detection.svc.cluster.local:8000")
        payload = {
            "drift_detected": drift_detected == "true",
            "drift_score": round(float(drift_share), 4),
            "drifted_features_count": drifted,
        }
        resp = requests.post(f"{api_url}/update-drift-metrics", json=payload, timeout=5)
        print(f"📡 Métriques Prometheus mises à jour : {resp.status_code}")
    except Exception as e:
        print(f"⚠️  Impossible de notifier l'API ({e}) — les métriques seront mises à jour au prochain /drift-status")
    # ── FIN AJOUT ──

    print("=" * 50)


if __name__ == "__main__":
    main()