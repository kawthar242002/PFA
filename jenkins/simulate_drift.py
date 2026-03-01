"""
simulate_drift.py
─────────────────────────────────────────────────────────────────────────────
Script de simulation de drift pour tester le pipeline MLOps.

Usage:
    python simulate_drift.py                  # drift fort (défaut)
    python simulate_drift.py --level mild     # drift léger (~20% features)
    python simulate_drift.py --level medium   # drift moyen (~40% features)
    python simulate_drift.py --level strong   # drift fort (~70% features) ← défaut
    python simulate_drift.py --reset          # restaure les données originales

Ce script :
  1. Charge preprocessed_data.pkl
  2. Sauvegarde une copie originale (backup)
  3. Applique des perturbations statistiques contrôlées
  4. Écrase preprocessed_data.pkl avec les données driftées
  5. Lance detect_drift.py → génère drift_report.html + drift_decision.json
  6. Affiche le résumé

Pour simuler le pipeline complet (avec retraining) :
    python simulate_drift.py && python jenkins/detect_drift.py
─────────────────────────────────────────────────────────────────────────────
"""
import argparse
import pickle
import shutil
import subprocess
import sys
import json
import numpy as np
from pathlib import Path
from datetime import datetime

# ── Configuration ─────────────────────────────────────────────────────────────
BASE_DIR       = Path(__file__).resolve().parent
DATA_PATH      = BASE_DIR / "artifacts" / "preprocessing" / "preprocessed_data.pkl"
REFERENCE_PATH = BASE_DIR / "artifacts" / "preprocessing" / "reference_data.pkl"
BACKUP_PATH    = BASE_DIR / "artifacts" / "preprocessing" / "preprocessed_data_ORIGINAL.pkl"
DECISION_PATH  = BASE_DIR / "artifacts" / "jenkins" / "reports" / "drift_decision.json"

DRIFT_LEVELS = {
    "mild":   {"n_features_pct": 0.20, "shift_factor": 0.5, "scale_factor": 1.2},
    "medium": {"n_features_pct": 0.40, "shift_factor": 1.5, "scale_factor": 1.8},
    "strong": {"n_features_pct": 0.70, "shift_factor": 3.0, "scale_factor": 2.5},
}


def load_data(path):
    with open(path, 'rb') as f:
        return pickle.load(f)


def save_data(data, path):
    with open(path, 'wb') as f:
        pickle.dump(data, f)


def backup_original():
    """Sauvegarde les données originales si pas encore fait."""
    if not BACKUP_PATH.exists():
        shutil.copy2(str(DATA_PATH), str(BACKUP_PATH))
        print(f"💾 Backup créé: {BACKUP_PATH.name}")
    else:
        print(f"💾 Backup existant: {BACKUP_PATH.name}")


def restore_original():
    """Restaure les données originales depuis le backup."""
    if not BACKUP_PATH.exists():
        print("❌ Aucun backup trouvé. Impossible de restaurer.")
        sys.exit(1)
    shutil.copy2(str(BACKUP_PATH), str(DATA_PATH))
    print("✅ Données originales restaurées.")


def apply_drift(data: dict, level: str) -> dict:
    """
    Applique des perturbations statistiques aux données d'entraînement.

    Techniques de drift :
    - Mean shift : décale la moyenne de certaines features
    - Variance expansion : augmente l'écart-type
    - Outlier injection : injecte des valeurs aberrantes
    - Feature corruption : ajoute du bruit gaussien important
    """
    cfg = DRIFT_LEVELS[level]
    rng = np.random.default_rng(seed=42)

    X_train = np.array(data['X_train'], dtype=float)
    n_samples, n_features = X_train.shape

    # Nombre de features à perturber
    n_drift = max(1, int(n_features * cfg["n_features_pct"]))
    drift_indices = rng.choice(n_features, size=n_drift, replace=False)

    print(f"\n🎯 Drift configuration [{level.upper()}]:")
    print(f"   Features totales       : {n_features}")
    print(f"   Features perturbées    : {n_drift} ({cfg['n_features_pct']:.0%})")
    print(f"   Mean shift factor      : {cfg['shift_factor']}")
    print(f"   Scale factor           : {cfg['scale_factor']}")

    X_drifted = X_train.copy()

    for idx in drift_indices:
        col = X_train[:, idx]
        col_mean = np.mean(col)
        col_std  = np.std(col) + 1e-8  # éviter division par zéro

        # 1. Mean shift : décale la distribution
        shift = col_std * cfg["shift_factor"]
        X_drifted[:, idx] = col + shift

        # 2. Variance expansion : étire la distribution
        X_drifted[:, idx] = (
            col_mean
            + (X_drifted[:, idx] - col_mean) * cfg["scale_factor"]
        )

        # 3. Outlier injection (5% des samples) pour renforcer le drift
        n_outliers = max(1, int(n_samples * 0.05))
        outlier_idx = rng.choice(n_samples, size=n_outliers, replace=False)
        X_drifted[outlier_idx, idx] = col_mean + col_std * cfg["shift_factor"] * 5

    drifted_data = dict(data)  # shallow copy
    drifted_data['X_train'] = X_drifted

    # Optionnel: perturber aussi X_test légèrement
    X_test   = np.array(data['X_test'], dtype=float)
    X_test_d = X_test.copy()
    for idx in drift_indices[:max(1, n_drift // 2)]:
        col = X_test[:, idx]
        col_std = np.std(col) + 1e-8
        X_test_d[:, idx] = col + col_std * cfg["shift_factor"] * 0.5
    drifted_data['X_test'] = X_test_d

    # Ajouter métadonnées pour traçabilité
    drifted_data['_drift_metadata'] = {
        "applied_at": datetime.now().isoformat(),
        "level": level,
        "n_features_drifted": n_drift,
        "drifted_feature_indices": drift_indices.tolist(),
        "config": cfg,
    }

    return drifted_data


def run_drift_detection():
    """Lance detect_drift.py et affiche le résultat."""
    print("\n" + "="*60)
    print("🔍 Lancement de la détection de drift...")
    print("="*60 + "\n")

    # Chercher detect_drift.py
    detect_script = BASE_DIR / "jenkins" / "detect_drift.py"
    if not detect_script.exists():
        detect_script = BASE_DIR / "detect_drift.py"
    if not detect_script.exists():
        print("⚠️  detect_drift.py non trouvé dans jenkins/ ou racine.")
        print("   Vous pouvez le lancer manuellement: python jenkins/detect_drift.py")
        return

    result = subprocess.run(
        [sys.executable, str(detect_script)],
        capture_output=False,   # afficher en temps réel
        text=True
    )

    if result.returncode != 0:
        print(f"\n⚠️  detect_drift.py s'est terminé avec code {result.returncode}")

    # Afficher le résumé depuis drift_decision.json
    print_decision_summary()


def print_decision_summary():
    """Affiche un résumé de la décision de drift."""
    if not DECISION_PATH.exists():
        print("⚠️  drift_decision.json non trouvé.")
        return

    with open(DECISION_PATH) as f:
        decision = json.load(f)

    print("\n" + "="*60)
    print("📋 RÉSUMÉ DE LA DÉCISION DRIFT")
    print("="*60)
    print(f"  Retraining requis : {'🚨 OUI' if decision['should_retrain'] else '✅ NON'}")
    print(f"  Raison            : {decision['reason']}")
    print(f"  Timestamp         : {decision['timestamp']}")
    details = decision.get('details', {})
    if details:
        print(f"\n  Détails:")
        for k, v in details.items():
            if isinstance(v, float):
                print(f"    {k:25s}: {v:.4f}")
            elif isinstance(v, list) and len(v) > 5:
                print(f"    {k:25s}: {v[:5]}... ({len(v)} items)")
            else:
                print(f"    {k:25s}: {v}")
    print("="*60)

    report_path = BASE_DIR / "artifacts" / "jenkins" / "reports" / "drift_report.html"
    if report_path.exists():
        print(f"\n📊 Rapport HTML disponible: {report_path}")
    print()


def print_stats_comparison(original_data, drifted_data):
    """Compare les statistiques avant/après drift."""
    import pandas as pd

    X_orig    = np.array(original_data['X_train'])
    X_drifted = np.array(drifted_data['X_train'])

    meta = drifted_data.get('_drift_metadata', {})
    indices = meta.get('drifted_feature_indices', [])[:5]  # 5 premières features driftées

    print("\n📊 Comparaison statistique (5 features driftées):")
    print(f"{'Feature':>10} | {'Mean orig':>10} | {'Mean drift':>10} | {'Δ Mean':>10} | {'Std orig':>10} | {'Std drift':>10}")
    print("-" * 70)
    for idx in indices:
        orig_col  = X_orig[:, idx]
        drift_col = X_drifted[:, idx]
        print(
            f"  feat_{idx:04d} | "
            f"{np.mean(orig_col):10.3f} | "
            f"{np.mean(drift_col):10.3f} | "
            f"{np.mean(drift_col)-np.mean(orig_col):+10.3f} | "
            f"{np.std(orig_col):10.3f} | "
            f"{np.std(drift_col):10.3f}"
        )


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Simulate data drift for MLOps pipeline testing"
    )
    parser.add_argument(
        '--level',
        choices=['mild', 'medium', 'strong'],
        default='strong',
        help='Drift intensity level (default: strong)'
    )
    parser.add_argument(
        '--reset',
        action='store_true',
        help='Restore original data from backup'
    )
    parser.add_argument(
        '--no-detect',
        action='store_true',
        help='Skip running detect_drift.py (only apply drift)'
    )
    args = parser.parse_args()

    print("=" * 60)
    print("🧪 MLOps Drift Simulation Tool")
    print("=" * 60)

    # ── Reset ────────────────────────────────────────────────────────────────
    if args.reset:
        print("\n🔄 Mode: RESTORE ORIGINAL DATA")
        restore_original()
        sys.exit(0)

    # ── Vérifications ────────────────────────────────────────────────────────
    if not DATA_PATH.exists():
        print(f"❌ Données non trouvées: {DATA_PATH}")
        print("   Assurez-vous que le preprocessing a été lancé.")
        sys.exit(1)

    if not REFERENCE_PATH.exists():
        print("⚠️  Pas de reference_data.pkl — la première fois, on copie les données actuelles.")
        shutil.copy2(str(DATA_PATH), str(REFERENCE_PATH))
        print(f"   ✅ Reference créée depuis les données courantes.")

    # ── Appliquer le drift ───────────────────────────────────────────────────
    print(f"\n📂 Mode: APPLY DRIFT [{args.level.upper()}]")
    print(f"   Source: {DATA_PATH}")

    backup_original()
    original_data = load_data(DATA_PATH)

    print(f"\n   Train shape: {np.array(original_data['X_train']).shape}")
    print(f"   Test shape : {np.array(original_data['X_test']).shape}")

    drifted_data = apply_drift(original_data, args.level)

    print_stats_comparison(original_data, drifted_data)

    save_data(drifted_data, DATA_PATH)
    print(f"\n✅ Données driftées sauvegardées: {DATA_PATH}")

    # ── Lancer la détection ──────────────────────────────────────────────────
    if not args.no_detect:
        run_drift_detection()
    else:
        print("\n⏭️  Détection de drift ignorée (--no-detect).")
        print(f"   Lancez manuellement: python jenkins/detect_drift.py")

    print("\n💡 Pour restaurer les données originales:")
    print("   python simulate_drift.py --reset")


if __name__ == "__main__":
    main()