"""
Data Validation — vérifie la qualité des données avant le training
Échoue le pipeline Jenkins si les données sont invalides.

CORRECTIONS:
- Fix: import pandas déplacé au top du fichier (évite ImportError silencieux en cours de validation)
- Fix: meilleur message d'erreur sur exit(1)
- Fix: ajout vérification que les clés requises existent dans le pickle
"""
import sys
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv

# ─── Chemins ──────────────────────────────────────────────────────────────────
BASE_DIR  = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / '.env')
DATA_PATH = BASE_DIR / "artifacts" / "preprocessing" / "preprocessed_data.pkl"

# ─── Règles de validation ─────────────────────────────────────────────────────
MIN_TRAIN_SAMPLES   = 1000
MAX_NAN_RATIO       = 0.05   # 5% max de valeurs manquantes
MAX_CLASS_IMBALANCE = 0.98   # La classe majoritaire ne peut dépasser 98%

REQUIRED_KEYS = {'X_train', 'X_test', 'y_train', 'y_test'}


def validate():
    print("🔎 Validation des données...\n")
    errors = []

    # ── Vérifier que le fichier existe ────────────────────────────────────────
    if not DATA_PATH.exists():
        print(f"❌ ERREUR CRITIQUE: Fichier introuvable → {DATA_PATH}")
        sys.exit(1)

    with open(DATA_PATH, 'rb') as f:
        data = pickle.load(f)

    # FIX: vérifier que toutes les clés requises sont présentes
    missing_keys = REQUIRED_KEYS - set(data.keys())
    if missing_keys:
        print(f"❌ ERREUR CRITIQUE: Clés manquantes dans le pickle: {missing_keys}")
        sys.exit(1)

    X_train = data['X_train']
    X_test  = data['X_test']
    y_train = data['y_train']
    y_test  = data['y_test']

    print(f"📊 Résumé des données:")
    print(f"   Train : {X_train.shape[0]} lignes × {X_train.shape[1]} features")
    print(f"   Test  : {X_test.shape[0]}  lignes × {X_test.shape[1]} features")

    # ── Règle 1: Nombre minimum d'échantillons ────────────────────────────────
    if X_train.shape[0] < MIN_TRAIN_SAMPLES:
        errors.append(
            f"Trop peu d'échantillons: {X_train.shape[0]} < {MIN_TRAIN_SAMPLES}"
        )

    # ── Règle 2: Cohérence des dimensions ─────────────────────────────────────
    if X_train.shape[1] != X_test.shape[1]:
        errors.append(
            f"Dimensions incohérentes: train={X_train.shape[1]} features, "
            f"test={X_test.shape[1]} features"
        )

    if len(y_train) != X_train.shape[0]:
        errors.append(
            f"Mismatch X_train/y_train: {X_train.shape[0]} vs {len(y_train)}"
        )

    # ── Règle 3: Valeurs manquantes ───────────────────────────────────────────
    # FIX: import pandas au top du fichier — pas dans la fonction
    nan_ratio_train = pd.DataFrame(X_train).isnull().sum().sum() / X_train.size
    nan_ratio_test  = pd.DataFrame(X_test).isnull().sum().sum() / X_test.size

    if nan_ratio_train > MAX_NAN_RATIO:
        errors.append(
            f"Trop de NaN dans X_train: {nan_ratio_train:.1%} > {MAX_NAN_RATIO:.1%}"
        )
    if nan_ratio_test > MAX_NAN_RATIO:
        errors.append(
            f"Trop de NaN dans X_test: {nan_ratio_test:.1%} > {MAX_NAN_RATIO:.1%}"
        )

    # ── Règle 4: Déséquilibre de classes ─────────────────────────────────────
    class_ratio = max(
        np.mean(y_train == 0),
        np.mean(y_train == 1)
    )
    fraud_rate = np.mean(y_train == 1)

    if class_ratio > MAX_CLASS_IMBALANCE:
        errors.append(
            f"Déséquilibre extrême: classe majoritaire = {class_ratio:.1%} > {MAX_CLASS_IMBALANCE:.1%}"
        )

    # ── Règle 5: Classes présentes dans y_train et y_test ────────────────────
    train_classes = set(np.unique(y_train))
    test_classes  = set(np.unique(y_test))
    if train_classes != {0, 1}:
        errors.append(f"Classes inattendues dans y_train: {train_classes}")
    if not test_classes.issubset({0, 1}):
        errors.append(f"Classes inattendues dans y_test: {test_classes}")

    # ── Rapport ───────────────────────────────────────────────────────────────
    print(f"\n📈 Statistiques:")
    print(f"   NaN ratio train : {nan_ratio_train:.2%}")
    print(f"   NaN ratio test  : {nan_ratio_test:.2%}")
    print(f"   Taux de fraude  : {fraud_rate:.2%}")
    print(f"   Classes train   : {sorted(train_classes)}")

    if errors:
        print(f"\n❌ VALIDATION ÉCHOUÉE — {len(errors)} erreur(s):")
        for err in errors:
            print(f"   • {err}")
        sys.exit(1)
    else:
        print(f"\n✅ Validation réussie — données prêtes pour le training.")


if __name__ == "__main__":
    validate()