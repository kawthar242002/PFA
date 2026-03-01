"""
push_drift_to_dvc.py
─────────────────────────────────────────────────────────────────────────────
Simule un drift RÉEL visible par Jenkins :
  1. Charge preprocessed_data.pkl
  2. Applique un drift statistique fort
  3. Pousse les données driftées vers DVC (pour que Jenkins les voie)
  4. SUPPRIME reference_data.pkl du stockage persistant Jenkins
     → Jenkins sera forcé de comparer nouvelles données vs ancienne référence

Usage:
    python push_drift_to_dvc.py                  # applique drift + push DVC
    python push_drift_to_dvc.py --reset          # restaure données originales + push
    python push_drift_to_dvc.py --reset-ref      # supprime reference du volume Jenkins
    python push_drift_to_dvc.py --level medium   # drift moyen

IMPORTANT: Lancer depuis la racine du projet (là où .dvc/ existe)
─────────────────────────────────────────────────────────────────────────────
"""
import argparse
import os
import pickle
import shutil
import subprocess
import sys
import json
import numpy as np
from pathlib import Path
from datetime import datetime

BASE_DIR       = Path(__file__).resolve().parent
DATA_PATH      = BASE_DIR / "artifacts" / "preprocessing" / "preprocessed_data.pkl"
BACKUP_PATH    = BASE_DIR / "artifacts" / "preprocessing" / "preprocessed_data_ORIGINAL_BACKUP.pkl"
REFERENCE_PATH = BASE_DIR / "artifacts" / "preprocessing" / "reference_data.pkl"

# Volume Jenkins persistant — à adapter si différent
JENKINS_REF = Path("/var/jenkins_home/mlops_reference/reference_data.pkl")

DRIFT_LEVELS = {
    "mild":   {"n_features_pct": 0.25, "shift_factor": 1.0,  "scale_factor": 1.5},
    "medium": {"n_features_pct": 0.50, "shift_factor": 2.0,  "scale_factor": 2.0},
    "strong": {"n_features_pct": 0.80, "shift_factor": 4.0,  "scale_factor": 3.0},
}


# ── Drift Application ─────────────────────────────────────────────────────────

def apply_drift(data: dict, level: str) -> dict:
    cfg = DRIFT_LEVELS[level]
    rng = np.random.default_rng(seed=99)

    X_train = np.array(data['X_train'], dtype=float)
    n_samples, n_features = X_train.shape
    n_drift = max(1, int(n_features * cfg["n_features_pct"]))
    drift_indices = rng.choice(n_features, size=n_drift, replace=False)

    print(f"\n🎯 Drift [{level.upper()}]: {n_drift}/{n_features} features perturbées")

    X_drifted = X_train.copy()
    for idx in drift_indices:
        col      = X_train[:, idx]
        col_mean = np.mean(col)
        col_std  = np.std(col) + 1e-8

        # Mean shift + variance expansion
        shift = col_std * cfg["shift_factor"]
        X_drifted[:, idx] = col_mean + (col + shift - col_mean) * cfg["scale_factor"]

        # Outlier injection (3% des samples)
        n_out = max(1, int(n_samples * 0.03))
        out_idx = rng.choice(n_samples, size=n_out, replace=False)
        X_drifted[out_idx, idx] = col_mean + col_std * cfg["shift_factor"] * 6

    # Perturber aussi X_test (nécessaire pour que KS test détecte le drift)
    X_test = np.array(data['X_test'], dtype=float)
    X_drifted_test = X_test.copy()
    for idx in drift_indices:
        col = X_test[:, idx]
        col_std = np.std(col) + 1e-8
        X_drifted_test[:, idx] = col + col_std * cfg["shift_factor"] * 0.8

    print(f"   Exemples de shifts appliqués:")
    for idx in drift_indices[:3]:
        orig_mean  = np.mean(X_train[:, idx])
        drift_mean = np.mean(X_drifted[:, idx])
        print(f"     feat_{idx:03d}: mean {orig_mean:.3f} → {drift_mean:.3f}  (Δ={drift_mean-orig_mean:+.3f})")

    drifted = dict(data)
    drifted['X_train'] = X_drifted
    drifted['X_test']  = X_drifted_test
    drifted['_drift_metadata'] = {
        "applied_at": datetime.now().isoformat(),
        "level": level,
        "n_features_drifted": n_drift,
        "drifted_feature_indices": drift_indices.tolist(),
    }
    return drifted


# ── DVC Operations ────────────────────────────────────────────────────────────

def run_cmd(cmd: list, check=True):
    print(f"   $ {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.stdout.strip():
        print(f"   {result.stdout.strip()}")
    if result.returncode != 0:
        print(f"   ⚠️  stderr: {result.stderr.strip()}")
        if check:
            print(f"❌ Commande échouée: {' '.join(cmd)}")
            sys.exit(1)
    return result


def push_to_dvc():
    """Ajoute les données modifiées à DVC et pousse vers le remote."""
    print("\n📤 Push vers DVC...")

    if not (BASE_DIR / ".dvc").exists():
        print("❌ Pas de répertoire .dvc/ — êtes-vous à la racine du projet?")
        sys.exit(1)

    # dvc add
    run_cmd(["dvc", "add", str(DATA_PATH)])

    # git add les fichiers .dvc modifiés
    run_cmd(["git", "add",
             str(DATA_PATH) + ".dvc",
             "artifacts/preprocessing/.gitignore",
             ], check=False)

    # git commit
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M')
    run_cmd(["git", "commit", "-m",
             f"chore: inject drift simulation [{timestamp}]"],
            check=False)

    # dvc push
    run_cmd(["dvc", "push"])

    # git push
    run_cmd(["git", "push"], check=False)

    print("✅ Données driftées poussées vers DVC + Git")


def reset_jenkins_reference():
    """
    Supprime reference_data.pkl du volume Jenkins persistant.
    La prochaine fois que Jenkins tourne, il comparera les données
    driftées avec... rien → force un retraining.
    OU mieux : remplace la référence par les données ORIGINALES.
    """
    if not BACKUP_PATH.exists():
        print("⚠️  Pas de backup original. La référence ne peut pas être réinitialisée.")
        return

    print("\n🔄 Réinitialisation de la référence Jenkins...")

    # Copier les données ORIGINALES comme nouvelle référence locale
    shutil.copy2(str(BACKUP_PATH), str(REFERENCE_PATH))
    print(f"   ✅ reference_data.pkl local = données ORIGINALES (backup)")

    # Tenter de mettre à jour le volume Jenkins si accessible
    try:
        JENKINS_REF.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(str(BACKUP_PATH), str(JENKINS_REF))
        print(f"   ✅ reference_data.pkl Jenkins = données ORIGINALES")
    except PermissionError:
        print(f"   ⚠️  Accès refusé à {JENKINS_REF} — à faire manuellement:")
        print(f"       cp {BACKUP_PATH} {JENKINS_REF}")
    except Exception as e:
        print(f"   ⚠️  {e}")
        print(f"       Copier manuellement: cp {BACKUP_PATH} {JENKINS_REF}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Injecte un drift dans DVC pour tester Jenkins"
    )
    parser.add_argument('--level',
                        choices=['mild', 'medium', 'strong'],
                        default='strong')
    parser.add_argument('--reset',
                        action='store_true',
                        help='Restaure les données originales et pousse vers DVC')
    parser.add_argument('--reset-ref',
                        action='store_true',
                        help='Remet reference_data.pkl = données originales (Jenkins volume)')
    parser.add_argument('--no-push',
                        action='store_true',
                        help='Ne pas pousser vers DVC (test local uniquement)')
    args = parser.parse_args()

    print("=" * 65)
    print("🧪 MLOps Drift Injector — DVC Edition")
    print("=" * 65)

    # ── Reset : restaurer données originales ─────────────────────────────────
    if args.reset:
        if not BACKUP_PATH.exists():
            print("❌ Aucun backup original trouvé.")
            sys.exit(1)
        print("\n🔄 Restauration des données originales...")
        shutil.copy2(str(BACKUP_PATH), str(DATA_PATH))
        print(f"   ✅ {DATA_PATH.name} restauré depuis le backup")
        if not args.no_push:
            push_to_dvc()
        print("\n✅ Données originales restaurées et poussées.")
        print("   → Prochain build Jenkins: pas de drift attendu.")
        return

    # ── Reset référence seulement ────────────────────────────────────────────
    if args.reset_ref:
        reset_jenkins_reference()
        return

    # ── Vérifications ────────────────────────────────────────────────────────
    if not DATA_PATH.exists():
        print(f"❌ {DATA_PATH} introuvable.")
        sys.exit(1)

    # ── Backup si pas encore fait ─────────────────────────────────────────────
    if not BACKUP_PATH.exists():
        shutil.copy2(str(DATA_PATH), str(BACKUP_PATH))
        print(f"💾 Backup créé: {BACKUP_PATH.name}")
    else:
        print(f"💾 Backup existant: {BACKUP_PATH.name}")

    # ── Charger et drifter ────────────────────────────────────────────────────
    print(f"\n📂 Chargement: {DATA_PATH}")
    with open(DATA_PATH, 'rb') as f:
        original_data = pickle.load(f)

    print(f"   Train: {np.array(original_data['X_train']).shape}")
    print(f"   Test : {np.array(original_data['X_test']).shape}")

    drifted_data = apply_drift(original_data, args.level)

    # ── Sauvegarder les données driftées ─────────────────────────────────────
    with open(DATA_PATH, 'wb') as f:
        pickle.dump(drifted_data, f)
    print(f"\n✅ preprocessed_data.pkl remplacé par données driftées")

    # ── S'assurer que la référence = données ORIGINALES ──────────────────────
    # C'est la clé : reference = original, current = drifté → KS test détecte le drift
    print("\n🔑 Mise à jour de reference_data.pkl = données ORIGINALES...")
    shutil.copy2(str(BACKUP_PATH), str(REFERENCE_PATH))
    print(f"   ✅ reference_data.pkl local = données originales")

    # Mettre à jour le volume Jenkins
    try:
        JENKINS_REF.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(str(BACKUP_PATH), str(JENKINS_REF))
        print(f"   ✅ Volume Jenkins /var/jenkins_home/mlops_reference/reference_data.pkl = originales")
    except Exception as e:
        print(f"   ⚠️  Volume Jenkins inaccessible: {e}")
        print(f"       → Copier manuellement AVANT de lancer Jenkins:")
        print(f"         docker cp {BACKUP_PATH} <jenkins_container>:{JENKINS_REF}")

    # ── Push vers DVC ─────────────────────────────────────────────────────────
    if not args.no_push:
        push_to_dvc()
    else:
        print("\n⏭️  --no-push: DVC push ignoré.")
        print(f"   Données driftées disponibles localement: {DATA_PATH}")

    # ── Résumé final ─────────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("✅ DRIFT INJECTÉ — Prêt pour Jenkins")
    print("=" * 65)
    meta = drifted_data.get('_drift_metadata', {})
    print(f"  Niveau         : {args.level.upper()}")
    print(f"  Features driftées : {meta.get('n_features_drifted', '?')}/21")
    print(f"  Appliqué à     : {meta.get('applied_at', '?')}")
    print(f"\n  📋 Prochains steps:")
    print(f"  1. Déclencher le pipeline Jenkins")
    print(f"  2. Stage 'Drift Detection' doit afficher: should_retrain=True")
    print(f"  3. Stage 'Continuous Training' doit se lancer")
    print(f"  4. Stage 'Champion/Challenger' doit promouvoir le nouveau modèle")
    print(f"\n  Pour restaurer: python push_drift_to_dvc.py --reset")


if __name__ == "__main__":
    main()