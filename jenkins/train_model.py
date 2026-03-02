import os
import gzip
import pickle
import mlflow
import mlflow.sklearn
import numpy as np
from datetime import datetime
from pathlib import Path

from sklearn.ensemble import (
    RandomForestClassifier,
    VotingClassifier,
    StackingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score,
)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from dotenv import load_dotenv

# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

DAGSHUB_USERNAME  = os.getenv("DAGSHUB_USERNAME", "MLOps_PFA")
DAGSHUB_REPO      = os.getenv("DAGSHUB_REPO_NAME", "PFA")
MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    f"https://dagshub.com/{DAGSHUB_USERNAME}/{DAGSHUB_REPO}.mlflow",
)

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment("continuous_training_pipeline")

DATA_PATH = BASE_DIR / "artifacts" / "preprocessing" / "preprocessed_data.pkl"

# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def load_data(filepath):
    print(f"📂 Chargement des données depuis {filepath}…")
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Fichier non trouvé : {filepath}")
    try:
        with gzip.open(filepath, "rb") as f:
            data = pickle.load(f)
        print("   ✅ Format gzip")
    except Exception:
        with open(filepath, "rb") as f:
            data = pickle.load(f)
        print("   ✅ Format pickle")
    return data


def calculate_metrics(y_true, y_pred, y_proba):
    return {
        "accuracy":  accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall":    recall_score(y_true, y_pred, zero_division=0),
        "f1_score":  f1_score(y_true, y_pred, zero_division=0),
        "roc_auc":   roc_auc_score(y_true, y_proba),
    }


def log_and_register(run_name, model, metrics, params, stage_tag, data_path, register=False):
    """Lance un run MLflow, log params/metrics/model et retourne les métriques."""
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tag("stage", stage_tag)
        mlflow.log_params(params)
        mlflow.log_param("data_source", str(data_path))

        for k, v in metrics.items():
            mlflow.log_metric(k, v)

        mlflow.sklearn.log_model(model, "model")

        if register:
            model_uri = f"runs:/{run.info.run_id}/model"
            mlflow.register_model(model_uri, "best_fraud_model")
            print(f"   📦 Modèle enregistré dans le Registry MLflow.")

    return run.info.run_id


# ─────────────────────────────────────────────
# Stage 1 – Baselines
# ─────────────────────────────────────────────

BASELINE_MODELS = {
    "RandomForest": RandomForestClassifier(
        n_estimators=50, max_depth=10,
        class_weight="balanced", random_state=42, n_jobs=-1,
    ),
    "XGBoost": XGBClassifier(
        n_estimators=100, random_state=42, n_jobs=-1,
        eval_metric="logloss", scale_pos_weight=677,
    ),
    "LightGBM": LGBMClassifier(
        n_estimators=100, random_state=42, n_jobs=-1,
        verbose=-1, class_weight="balanced",
    ),
    "CatBoost": CatBoostClassifier(
        iterations=100, random_state=42, verbose=0,
        auto_class_weights="Balanced",
    ),
}

# ─────────────────────────────────────────────
# Stage 2 – Hyperparameter spaces (RandomizedSearchCV)
# ─────────────────────────────────────────────

TUNING_CONFIGS = {
    "XGBoost": {
        "model": XGBClassifier(
            random_state=42, n_jobs=-1,
            eval_metric="logloss", scale_pos_weight=677,
        ),
        "param_dist": {
            "n_estimators":     [100, 200, 300],
            "max_depth":        [3, 5, 7, 9],
            "learning_rate":    [0.01, 0.05, 0.1, 0.2],
            "subsample":        [0.6, 0.8, 1.0],
            "colsample_bytree": [0.6, 0.8, 1.0],
            "min_child_weight": [1, 3, 5],
        },
        "n_iter": 20,
    },
    "LightGBM": {
        "model": LGBMClassifier(
            random_state=42, n_jobs=-1,
            verbose=-1, class_weight="balanced",
        ),
        "param_dist": {
            "n_estimators":  [100, 200, 300],
            "max_depth":     [-1, 5, 10, 15],
            "learning_rate": [0.01, 0.05, 0.1, 0.2],
            "num_leaves":    [31, 63, 127],
            "subsample":     [0.6, 0.8, 1.0],
            "colsample_bytree": [0.6, 0.8, 1.0],
        },
        "n_iter": 20,
    },
    "CatBoost": {
        "model": CatBoostClassifier(
            random_state=42, verbose=0,
            auto_class_weights="Balanced",
        ),
        "param_dist": {
            "iterations":    [100, 200, 300],
            "depth":         [4, 6, 8, 10],
            "learning_rate": [0.01, 0.05, 0.1, 0.2],
            "l2_leaf_reg":   [1, 3, 5, 7],
        },
        "n_iter": 15,
    },
}

# ─────────────────────────────────────────────
# Main pipeline
# ─────────────────────────────────────────────

def train_and_track():
    # ── Chargement ──────────────────────────────
    data = load_data(DATA_PATH)
    X_train, X_test = data["X_train"], data["X_test"]
    y_train, y_test = data["y_train"], data["y_test"]

    print(f"Train shape : {X_train.shape} | Fraud rate : {y_train.mean():.4f}")
    print(f"Test  shape : {X_test.shape}  | Fraud rate : {y_test.mean():.4f}\n")

    run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    baseline_scores = {}   # {name: roc_auc}
    tuned_models    = {}   # {name: fitted_model}
    tuned_scores    = {}   # {name: roc_auc}

    # ══════════════════════════════════════════
    # STAGE 1 – Baselines
    # ══════════════════════════════════════════
    print("=" * 55)
    print("🔵  STAGE 1 – Baseline Models")
    print("=" * 55)

    for name, model in BASELINE_MODELS.items():
        t0 = datetime.now()
        model.fit(X_train, y_train)
        duration = (datetime.now() - t0).total_seconds()

        y_pred  = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        metrics = calculate_metrics(y_test, y_pred, y_proba)
        metrics["training_time_seconds"] = duration

        params = {**model.get_params(), "model_name": name}
        log_and_register(
            run_name=f"{name}_baseline_{run_ts}",
            model=model, metrics=metrics, params=params,
            stage_tag="baseline", data_path=DATA_PATH,
        )

        baseline_scores[name] = metrics["roc_auc"]
        print(f"   {name:15s} | ROC-AUC: {metrics['roc_auc']:.4f} | {duration:.1f}s")

    # ── Sélection top-3 pour le tuning ──────────
    top3 = sorted(baseline_scores, key=baseline_scores.get, reverse=True)[:3]
    print(f"\n   🏆 Top-3 pour tuning : {top3}\n")

    # ══════════════════════════════════════════
    # STAGE 2 – Tuned Models (RandomizedSearchCV)
    # ══════════════════════════════════════════
    print("=" * 55)
    print("🟡  STAGE 2 – Tuned Models (RandomizedSearchCV)")
    print("=" * 55)

    for name in top3:
        if name not in TUNING_CONFIGS:
            # RandomForest n'a pas de config → on le garde tel quel (baseline)
            tuned_models[name] = BASELINE_MODELS[name]
            tuned_scores[name] = baseline_scores[name]
            print(f"   {name:15s} | pas de config tuning → baseline conservé")
            continue

        cfg = TUNING_CONFIGS[name]
        search = RandomizedSearchCV(
            estimator=cfg["model"],
            param_distributions=cfg["param_dist"],
            n_iter=cfg["n_iter"],
            scoring="roc_auc",
            cv=cv,
            n_jobs=-1,
            random_state=42,
            verbose=0,
        )

        t0 = datetime.now()
        search.fit(X_train, y_train)
        duration = (datetime.now() - t0).total_seconds()

        best = search.best_estimator_
        y_pred  = best.predict(X_test)
        y_proba = best.predict_proba(X_test)[:, 1]
        metrics = calculate_metrics(y_test, y_pred, y_proba)
        metrics["training_time_seconds"] = duration
        metrics["cv_best_score"]         = search.best_score_

        params = {
            **search.best_params_,
            "model_name": name,
            "n_iter_search": cfg["n_iter"],
        }
        log_and_register(
            run_name=f"{name}_tuned_{run_ts}",
            model=best, metrics=metrics, params=params,
            stage_tag="tuned", data_path=DATA_PATH,
        )

        tuned_models[name] = best
        tuned_scores[name] = metrics["roc_auc"]
        print(f"   {name:15s} | ROC-AUC: {metrics['roc_auc']:.4f} "
              f"(CV best: {search.best_score_:.4f}) | {duration:.1f}s")

    # ── Top-2 pour Ensemble ──────────────────────
    top2 = sorted(tuned_scores, key=tuned_scores.get, reverse=True)[:2]
    print(f"\n   🏆 Top-2 pour Ensemble : {top2}\n")

    # ══════════════════════════════════════════
    # STAGE 3 – VotingClassifier (soft)
    # ══════════════════════════════════════════
    print("=" * 55)
    print("🟠  STAGE 3 – VotingClassifier (soft voting)")
    print("=" * 55)

    voting_estimators = [(name, tuned_models[name]) for name in top2]
    voting = VotingClassifier(estimators=voting_estimators, voting="soft", n_jobs=-1)

    t0 = datetime.now()
    voting.fit(X_train, y_train)
    duration = (datetime.now() - t0).total_seconds()

    y_pred  = voting.predict(X_test)
    y_proba = voting.predict_proba(X_test)[:, 1]
    metrics_v = calculate_metrics(y_test, y_pred, y_proba)
    metrics_v["training_time_seconds"] = duration

    log_and_register(
        run_name=f"VotingClassifier_{run_ts}",
        model=voting, metrics=metrics_v,
        params={"base_estimators": str(top2), "voting": "soft", "model_name": "VotingClassifier"},
        stage_tag="ensemble_voting", data_path=DATA_PATH,
    )
    print(f"   VotingClassifier   | ROC-AUC: {metrics_v['roc_auc']:.4f} | {duration:.1f}s")

    # ══════════════════════════════════════════
    # STAGE 4 – StackingClassifier
    # ══════════════════════════════════════════
    print("=" * 55)
    print("🔴  STAGE 4 – StackingClassifier (meta: LogisticRegression)")
    print("=" * 55)

    stacking_estimators = [(name, tuned_models[name]) for name in top2]
    meta_learner = LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=42
    )
    stacking = StackingClassifier(
        estimators=stacking_estimators,
        final_estimator=meta_learner,
        cv=cv,
        n_jobs=-1,
        passthrough=False,
    )

    t0 = datetime.now()
    stacking.fit(X_train, y_train)
    duration = (datetime.now() - t0).total_seconds()

    y_pred  = stacking.predict(X_test)
    y_proba = stacking.predict_proba(X_test)[:, 1]
    metrics_s = calculate_metrics(y_test, y_pred, y_proba)
    metrics_s["training_time_seconds"] = duration

    log_and_register(
        run_name=f"StackingClassifier_{run_ts}",
        model=stacking, metrics=metrics_s,
        params={
            "base_estimators": str(top2),
            "final_estimator": "LogisticRegression",
            "model_name": "StackingClassifier",
        },
        stage_tag="ensemble_stacking", data_path=DATA_PATH,
    )
    print(f"   StackingClassifier | ROC-AUC: {metrics_s['roc_auc']:.4f} | {duration:.1f}s")

    # ══════════════════════════════════════════
    # STAGE 5 – Sélection du meilleur modèle
    # ══════════════════════════════════════════
    print("=" * 55)
    print("🏁  STAGE 5 – Sélection du Best Model")
    print("=" * 55)

    all_scores = {
        **tuned_scores,
        "VotingClassifier":   metrics_v["roc_auc"],
        "StackingClassifier": metrics_s["roc_auc"],
    }
    all_models = {
        **tuned_models,
        "VotingClassifier":   voting,
        "StackingClassifier": stacking,
    }

    best_name  = max(all_scores, key=all_scores.get)
    best_model = all_models[best_name]
    best_score = all_scores[best_name]

    print(f"\n   🥇 Meilleur modèle : {best_name} (ROC-AUC = {best_score:.4f})")
    print(f"\n   Scores finaux :")
    for n, s in sorted(all_scores.items(), key=lambda x: -x[1]):
        marker = " ◀ BEST" if n == best_name else ""
        print(f"      {n:25s} | {s:.4f}{marker}")

    # Re-log + enregistrement dans le Registry
    y_pred  = best_model.predict(X_test)
    y_proba = best_model.predict_proba(X_test)[:, 1]
    best_metrics = calculate_metrics(y_test, y_pred, y_proba)

    log_and_register(
        run_name=f"BEST_{best_name}_{run_ts}",
        model=best_model, metrics=best_metrics,
        params={"model_name": best_name, "selected_as": "best"},
        stage_tag="best_model", data_path=DATA_PATH,
        register=True,
    )

    # Sauvegarde locale
    output_dir = BASE_DIR / "artifacts" / "models"
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "best_model.pkl"
    with open(out_path, "wb") as f:
        pickle.dump({"model": best_model, "name": best_name, "roc_auc": best_score}, f)
    print(f"\n   💾 Modèle sauvegardé localement : {out_path}")

    print("\n✅  Pipeline Continuous Training terminé.\n")
    return best_name, best_score


if __name__ == "__main__":
    train_and_track()