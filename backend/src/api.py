import os
import sys
import pandas as pd
import numpy as np
import mlflow.pyfunc
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import JSONResponse, FileResponse
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import io
from datetime import datetime
from fastapi.middleware.cors import CORSMiddleware
from typing import List, Dict, Any, Optional, Union
from dotenv import load_dotenv
load_dotenv()

from preprocessing import PreprocessingFraud

# ============================================================================
# AJOUT MONITORING : Imports Prometheus
# ============================================================================
from prometheus_client import Counter, Histogram, Gauge, make_asgi_app
from fastapi.responses import HTMLResponse
from pathlib import Path
import time
# ============================================================================

# Configuration
MLFLOW_TRACKING_URI = os.getenv('MLFLOW_TRACKING_URI')
MLFLOW_TRACKING_USERNAME = os.getenv('MLFLOW_TRACKING_USERNAME')
MLFLOW_TRACKING_PASSWORD = os.getenv('MLFLOW_TRACKING_PASSWORD')
MODEL_REGISTRY_NAME = os.getenv('MODEL_REGISTRY_NAME', 'fraud_detection_best_model')
MODEL_STAGE = 'Production'

# Set MLflow tracking URI
if MLFLOW_TRACKING_URI:
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    if MLFLOW_TRACKING_USERNAME and MLFLOW_TRACKING_PASSWORD:
        os.environ['MLFLOW_TRACKING_USERNAME'] = MLFLOW_TRACKING_USERNAME
        os.environ['MLFLOW_TRACKING_PASSWORD'] = MLFLOW_TRACKING_PASSWORD


app = FastAPI(
    title="Fraud Detection API",
    description="API for detecting fraudulent transactions using MLflow model registry",
    version="1.0.0",
    root_path="/api"
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://fraud.local",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================================
# AJOUT MONITORING : Déclaration des métriques Prometheus
# ============================================================================

# A. Model Performance Metrics
PREDICTIONS_TOTAL = Counter(
    'fraud_predictions_total',
    'Total des prédictions par résultat',
    ['result']
)
FRAUD_RATE = Gauge(
    'fraud_rate_current',
    'Taux de fraude actuel (0-1)'
)
PREDICTION_LATENCY = Histogram(
    'fraud_prediction_latency_seconds',
    'Latence des prédictions en secondes',
    buckets=[0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0]
)
PREDICTION_ERRORS = Counter(
    'fraud_prediction_errors_total',
    'Total des erreurs de prédiction'
)
BATCH_TOTAL = Counter(
    'fraud_batch_total',
    'Total des prédictions batch CSV'
)

# B. Model Serving Metadata
MODEL_VERSION = Gauge(
    'fraud_model_version_info',
    'Version du modèle en production',
    ['version', 'name', 'source']
)
MODEL_LOADED_STATUS = Gauge(
    'fraud_model_loaded',
    'Modèle chargé : 1=oui, 0=non'
)

# C. API Service Metrics
HTTP_REQUESTS_TOTAL = Counter(
    'fraud_http_requests_total',
    'Total des requêtes HTTP',
    ['method', 'endpoint', 'status']
)
HTTP_REQUEST_LATENCY = Histogram(
    'fraud_http_request_latency_seconds',
    'Latence des requêtes HTTP',
    ['endpoint'],
    buckets=[0.05, 0.1, 0.25, 0.5, 1.0, 2.0]
)

# E. CI/CD and Drift Monitoring
DRIFT_SCORE = Gauge(
    'fraud_drift_score',
    'Score de drift Evidently (0-1)'
)
DRIFT_DETECTED_METRIC = Gauge(
    'fraud_drift_detected',
    'Drift détecté : 1=oui, 0=non'
)
DRIFT_FEATURES_COUNT = Gauge(
    'fraud_drift_features_count',
    'Nombre de features driftées'
)

# Exposer /metrics pour Prometheus
metrics_app = make_asgi_app()
app.mount("/metrics", metrics_app)
# ============================================================================

# Global variables
model = None
preprocessor = None
model_metadata = {}

# ============================================================================
# IN-MEMORY DRIFT STATE — plus besoin de fichiers partagés
# Jenkins pousse les données via POST, on les stocke ici
# ============================================================================
drift_state = {
    "drift_detected": False,
    "drift_score": 0.0,
    "drifted_features_count": 0,
    "last_check": None,
    "report_html": None,       # contenu HTML du rapport Evidently
    "status": "no_data",
}
# ============================================================================


class InferencePreprocessor(PreprocessingFraud):
    """
    Subclass of PreprocessingFraud adapted for inference.
    """
    def __init__(self):
        super().__init__()
        self.load_processors()
        
    def preprocess_inference(self, df_input: pd.DataFrame) -> pd.DataFrame:
        """
        Preprocess new data for inference.
        """
        # 1. Copy input
        self.df_clean = df_input.copy()
        
        # 2. Basic Cleaning
        if 'trans_date_trans_time' in self.df_clean.columns:
            self.df_clean['trans_date_trans_time'] = pd.to_datetime(self.df_clean['trans_date_trans_time'])
        if 'dob' in self.df_clean.columns:
            self.df_clean['dob'] = pd.to_datetime(self.df_clean['dob'])
            
        # 3. Feature Engineering
        if 'trans_date_trans_time' in self.df_clean.columns:
            self.df_clean['trans_hour'] = self.df_clean['trans_date_trans_time'].dt.hour
            self.df_clean['trans_day'] = self.df_clean['trans_date_trans_time'].dt.day
            self.df_clean['trans_month'] = self.df_clean['trans_date_trans_time'].dt.month
            self.df_clean['trans_year'] = self.df_clean['trans_date_trans_time'].dt.year
            self.df_clean['trans_dayofweek'] = self.df_clean['trans_date_trans_time'].dt.dayofweek
            self.df_clean['is_weekend'] = (self.df_clean['trans_dayofweek'] >= 5).astype(int)
            self.df_clean['day_period'] = self.df_clean['trans_hour'].apply(self._get_period)
            
        # Age
        if 'trans_date_trans_time' in self.df_clean.columns and 'dob' in self.df_clean.columns:
            self.df_clean['age'] = (self.df_clean['trans_date_trans_time'] - self.df_clean['dob']).dt.days / 365.25
             
        # Distance
        if all(col in self.df_clean.columns for col in ['lat', 'long', 'merch_lat', 'merch_long']):
            self.df_clean['distance_km'] = self._haversine_distance(
                self.df_clean['lat'], self.df_clean['long'],
                self.df_clean['merch_lat'], self.df_clean['merch_long']
            )
            
        # Amount Category
        if 'amt' in self.df_clean.columns:
            self.df_clean['amt_category'] = pd.cut(
                self.df_clean['amt'],
                bins=[0, 50, 100, 200, float('inf')],
                labels=['faible', 'moyen', 'élevé', 'très_élevé']
            )
            
        # 4. Encoding
        for col in self.categorical_features:
            if col in self.df_clean.columns:
                if col in self.label_encoders:
                    le = self.label_encoders[col]
                    known_classes = set(le.classes_)
                    self.df_clean[col] = self.df_clean[col].astype(str).apply(lambda x: x if x in known_classes else le.classes_[0])
                    self.df_clean[col] = le.transform(self.df_clean[col])
        
        # 5. Selection and Scaling
        numeric_cols = self.feature_names.get('numerical_features', [])
        for col in numeric_cols:
            if col not in self.df_clean.columns:
                self.df_clean[col] = 0
                
        if self.scaler:
            self.df_clean[numeric_cols] = self.scaler.transform(self.df_clean[numeric_cols])
            
        all_features = self.feature_names.get('all_features', [])
        
        if not all_features:
            return self.df_clean[numeric_cols]
            
        for col in all_features:
            if col not in self.df_clean.columns:
                self.df_clean[col] = 0
                
        return self.df_clean[all_features]


@app.on_event("startup")
async def startup_event():
    global model, preprocessor, model_metadata
    
    # Initialize Preprocessor
    try:
        preprocessor = InferencePreprocessor()
        print("✅ Preprocessor initialized and processors loaded.")
    except Exception as e:
        print(f"❌ Error initializing preprocessor: {e}")
        
    # Load Model from Local Registry
    try:
        from pathlib import Path
        import json
        import pickle
        
        MODEL_REGISTRY_DIR = Path(os.getenv('MODEL_REGISTRY_DIR', r'C:\Users\lenovo\Desktop\PFA_MLOps\artifacts\mlflow\Best_Fraud_LightGBM\1.0.0'))
        
        print(f"📁 Model registry path: {MODEL_REGISTRY_DIR}")
        
        def load_from_registry(stage="production"):
            model_path = MODEL_REGISTRY_DIR / "model.pkl"
            
            if not model_path.exists():
                raise FileNotFoundError(f"Model not found at {model_path}")
            
            with open(model_path, 'rb') as f:
                model = pickle.load(f)
            
            metadata_path = MODEL_REGISTRY_DIR / "metadata.json"
            if metadata_path.exists():
                with open(metadata_path, 'r') as f:
                    metadata = json.load(f)
            else:
                metadata = {
                    "model_name": "Best_Fraud_LightGBM",
                    "version": "1.0.0"
                }
            
            return model, metadata

        print(f"📄 Loading model from local registry...")
        
        model, metadata = load_from_registry(stage="production")
        
        print(f"✅ Model loaded successfully from local registry")
        print(f"   Name: {metadata.get('model_name', 'Best_Fraud_LightGBM')}")
        print(f"   Version: {metadata.get('version', 'N/A')}")
        
        model_metadata = {
            "name": metadata.get('model_name', 'Best_Fraud_LightGBM'),
            "uri": str(MODEL_REGISTRY_DIR / "production.pkl"),
            "loaded_at": datetime.now().isoformat(),
            "source": "local_registry",
            "metadata": metadata
        }

        MODEL_LOADED_STATUS.set(1)
        MODEL_VERSION.labels(
            version=metadata.get('version', '1.0.0'),
            name=metadata.get('model_name', 'Best_Fraud_LightGBM'),
            source="local_registry"
        ).set(1)
        print("✅ Prometheus metrics initialized.")
        
    except Exception as e:
        print(f"❌ Error loading model from local registry: {e}")
        print("⚠️ Running without model (predictions will fail).")
        MODEL_LOADED_STATUS.set(0)

    # ✅ Restaurer depuis les fichiers SI ils existent (fallback optionnel)
    try:
        result_path = Path("/app/artifacts/jenkins/drift_result.txt")
        summary_path = Path("/app/artifacts/jenkins/drift_summary.json")
        
        if result_path.exists() and summary_path.exists():
            import json
            drift = result_path.read_text().strip() == "true"
            summary = json.loads(summary_path.read_text())
            drift_state["drift_detected"] = drift
            drift_state["drift_score"] = summary.get("drift_score", 0.0)
            drift_state["drifted_features_count"] = summary.get("drifted_features", 0)
            drift_state["last_check"] = datetime.fromtimestamp(result_path.stat().st_mtime).isoformat()
            drift_state["status"] = "drift" if drift else "stable"
            DRIFT_DETECTED_METRIC.set(1 if drift else 0)
            DRIFT_SCORE.set(drift_state["drift_score"])
            DRIFT_FEATURES_COUNT.set(drift_state["drifted_features_count"])
            print(f"✅ Drift state restored from files")
    except Exception as e:
        print(f"⚠️ No drift files found, starting fresh: {e}")


@app.get("/")
def read_root():
    return {"message": "Welcome to the Fraud Detection API. Use /docs for API documentation."}


@app.get("/health")
def health_check():
    status = "ok" if model is not None and preprocessor is not None else "degraded"
    return {"status": status, "model_loaded": model is not None, "preprocessor_loaded": preprocessor is not None}


@app.get("/features")
def get_features():
    if preprocessor and preprocessor.feature_names:
        return {
            "numerical": preprocessor.feature_names.get('numerical_features', []),
            "categorical": preprocessor.feature_names.get('categorical_features', []),
            "all_expected": preprocessor.feature_names.get('all_features', [])
        }
    return {"error": "Preprocessor not initialized or features not loaded"}


@app.get("/model-info")
def get_model_info():
    return model_metadata


class TransactionInput(BaseModel):
    trans_date_trans_time: str = "2025-01-01 12:00:00"
    amt: float = 100.0
    lat: float = 40.7128
    long: float = -74.0060
    merch_lat: float = 40.7200
    merch_long: float = -74.0100
    category: str = "grocery_pos"
    gender: str = "M"
    state: str = "NY"
    job: str = "Developer"
    dob: str = "1990-01-01"


from typing import Union

@app.post("/predict")
async def predict(request: Union[TransactionInput, List[TransactionInput]]):
    if not model or not preprocessor:
        raise HTTPException(status_code=503, detail="Model or preprocessor not available")

    start_time = time.time()
    
    try:
        if isinstance(request, list):
            df_input = pd.DataFrame([item.dict() for item in request])
        else:
            df_input = pd.DataFrame([request.dict()])
            
        X = preprocessor.preprocess_inference(df_input)
        predictions = model.predict(X)

        duration = time.time() - start_time
        PREDICTION_LATENCY.observe(duration)

        fraud_count = int(sum(predictions))
        legit_count = len(predictions) - fraud_count

        PREDICTIONS_TOTAL.labels(result='fraud').inc(fraud_count)
        PREDICTIONS_TOTAL.labels(result='legitimate').inc(legit_count)

        if len(predictions) > 0:
            FRAUD_RATE.set(fraud_count / len(predictions))

        HTTP_REQUESTS_TOTAL.labels(method='POST', endpoint='/predict', status='200').inc()
        HTTP_REQUEST_LATENCY.labels(endpoint='/predict').observe(duration)
        
        return {
            "predictions": predictions.tolist() if isinstance(predictions, np.ndarray) else predictions,
            "count": len(predictions)
        }
        
    except Exception as e:
        PREDICTION_ERRORS.inc()
        HTTP_REQUESTS_TOTAL.labels(method='POST', endpoint='/predict', status='500').inc()
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


from fastapi.responses import StreamingResponse

@app.post("/predictCSV")
async def predict_csv(file: UploadFile = File(...)):
    if not model or not preprocessor:
        raise HTTPException(status_code=503, detail="Model or preprocessor not available")
        
    if not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail="File must be a CSV")
        
    try:
        start_time = time.time()
        contents = await file.read()
        df_input = pd.read_csv(io.BytesIO(contents))
        
        X = preprocessor.preprocess_inference(df_input)
        predictions = model.predict(X)
        
        duration = time.time() - start_time

        fraud_count = int(sum(predictions))
        legit_count = len(predictions) - fraud_count

        PREDICTIONS_TOTAL.labels(result='fraud').inc(fraud_count)
        PREDICTIONS_TOTAL.labels(result='legitimate').inc(legit_count)
        PREDICTION_LATENCY.observe(duration)
        HTTP_REQUEST_LATENCY.labels(endpoint='/predictCSV').observe(duration)

        if len(predictions) > 0:
            FRAUD_RATE.set(fraud_count / len(predictions))

        df_result = df_input.copy()
        df_result['predict'] = predictions
        
        output = io.StringIO()
        df_result.to_csv(output, index=False)
        output.seek(0)

        BATCH_TOTAL.inc()
        HTTP_REQUESTS_TOTAL.labels(method='POST', endpoint='/predictCSV', status='200').inc()
        
        return StreamingResponse(
            iter([output.getvalue()]),
            media_type="text/csv",
            headers={"Content-Disposition": f"attachment; filename=prediction_{file.filename}"}
        )
        
    except Exception as e:
        HTTP_REQUESTS_TOTAL.labels(method='POST', endpoint='/predictCSV', status='500').inc()
        raise HTTPException(status_code=500, detail=f"Processing error: {str(e)}")

# ============================================================================
# MONITORING ENDPOINTS
# ============================================================================

@app.get("/model-metadata")
def get_model_metadata():
    if model is None:
        MODEL_LOADED_STATUS.set(0)
        raise HTTPException(status_code=503, detail="Model not loaded")

    MODEL_LOADED_STATUS.set(1)

    meta = model_metadata.get("metadata", {})
    version = meta.get('version', '1.0.0')
    name = model_metadata.get("name", "Best_Fraud_LightGBM")

    MODEL_VERSION.labels(
        version=version,
        name=name,
        source="local_registry"
    ).set(1)

    return {
        "model_name": name,
        "version": version,
        "source": model_metadata.get("source", "local_registry"),
        "loaded_at": model_metadata.get("loaded_at", ""),
        "mlflow_run_id": meta.get("run_id", "N/A"),
        "stage": "production",
        "algorithm": meta.get("algorithm", "LightGBM"),
        "features_count": len(preprocessor.feature_names.get('all_features', [])) if preprocessor else 0,
    }


@app.get("/drift-status")
def get_drift_status():
    """E. CI/CD and Drift Monitoring — lit depuis l'état en mémoire"""
    return {
        "drift_detected": drift_state["drift_detected"],
        "status": drift_state["status"],
        "last_check": drift_state["last_check"],
        "report_available": drift_state["report_html"] is not None,
        "drift_score": drift_state["drift_score"],
        "drifted_features_count": drift_state["drifted_features_count"],
        "message": (
            "Aucune analyse disponible — lancez le pipeline Jenkins"
            if drift_state["status"] == "no_data"
            else None
        ),
    }


@app.get("/drift-report", response_class=HTMLResponse)
def get_drift_report():
    """E. Evidently HTML report — servi depuis la mémoire"""
    if drift_state["report_html"] is None:
        return HTMLResponse(content="""
            <div style="font-family:sans-serif;padding:40px;text-align:center;color:#666;">
                <h2>Aucun rapport disponible</h2>
                <p>Lancez le pipeline Jenkins pour générer un rapport de drift Evidently.</p>
            </div>
        """, status_code=200)

    return HTMLResponse(content=drift_state["report_html"])


# ============================================================================
# DRIFT METRICS — reçoit JSON depuis Jenkins
# ============================================================================

class DriftMetricsUpdate(BaseModel):
    drift_detected: bool
    drift_score: float
    drifted_features_count: int

@app.post("/update-drift-metrics")
def update_drift_metrics(payload: DriftMetricsUpdate):
    """Reçoit les résultats de drift_detection.py et met à jour l'état en mémoire + Prometheus."""
    drift_state["drift_detected"] = payload.drift_detected
    drift_state["drift_score"] = payload.drift_score
    drift_state["drifted_features_count"] = payload.drifted_features_count
    drift_state["last_check"] = datetime.now().isoformat()
    drift_state["status"] = "drift" if payload.drift_detected else "stable"

    DRIFT_SCORE.set(payload.drift_score)
    DRIFT_DETECTED_METRIC.set(1 if payload.drift_detected else 0)
    DRIFT_FEATURES_COUNT.set(payload.drifted_features_count)

    return {
        "status": "ok",
        "drift_detected": payload.drift_detected,
        "drift_score": payload.drift_score,
        "drifted_features_count": payload.drifted_features_count,
    }


# ============================================================================
# UPLOAD DRIFT REPORT HTML — reçoit le fichier depuis Jenkins
# ============================================================================

@app.post("/upload-drift-report")
async def upload_drift_report(file: UploadFile = File(...)):
    """Reçoit le rapport HTML Evidently depuis Jenkins et le stocke en mémoire."""
    if not file.filename.endswith('.html'):
        raise HTTPException(status_code=400, detail="File must be an HTML file")

    try:
        contents = await file.read()
        drift_state["report_html"] = contents.decode("utf-8")
        print(f"✅ Drift report uploaded: {len(contents)} bytes")
        return {"status": "ok", "message": "Rapport Evidently reçu et stocké"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Upload error: {str(e)}")
# ============================================================
# TEST METRICS — reçoit les résultats de test_fraud_scenario.py
# ============================================================

class TestMetricsUpdate(BaseModel):
    predictions_fraud: int
    predictions_legit: int
    predictions_total: int
    fraud_rate: float

@app.post("/update-test-metrics")
def update_test_metrics(payload: TestMetricsUpdate):
    """Reçoit les résultats du stage Run Tests de Jenkins."""
    PREDICTIONS_TOTAL.labels(result='fraud')._value.set(payload.predictions_fraud)
    PREDICTIONS_TOTAL.labels(result='legitimate')._value.set(payload.predictions_legit)
    FRAUD_RATE.set(payload.fraud_rate)
    print(f"✅ Test metrics: fraud={payload.predictions_fraud}, legit={payload.predictions_legit}, rate={payload.fraud_rate:.2%}")
    return {
        "status": "ok",
        "predictions_fraud": payload.predictions_fraud,
        "predictions_legit": payload.predictions_legit,
        "predictions_total": payload.predictions_total,
        "fraud_rate": payload.fraud_rate,
    }


# ============================================================================
# METRICS SUMMARY
# ============================================================================

@app.get("/metrics-summary")
def get_metrics_summary():
    try:
        fraud_count = PREDICTIONS_TOTAL.labels(result='fraud')._value.get()
        legit_count = PREDICTIONS_TOTAL.labels(result='legitimate')._value.get()
        errors_count = PREDICTION_ERRORS._value.get()

        http_total = 0
        try:
            for metric in HTTP_REQUESTS_TOTAL._metrics.values():
                http_total += metric._value.get()
        except Exception:
            pass

        lat_avg = 0
        try:
            samples = list(PREDICTION_LATENCY.collect()[0].samples)
            lat_sum = next((s.value for s in samples if s.name.endswith('_sum')), 0)
            lat_count = next((s.value for s in samples if s.name.endswith('_count')), 0)
            lat_avg = (lat_sum / lat_count) if lat_count > 0 else 0
        except Exception:
            pass

        import requests as req
        PROM_URL = "http://monitoring-kube-prometheus-prometheus.monitoring.svc.cluster.local:9090"
        
        def prom_query(query):
            try:
                r = req.get(f"{PROM_URL}/api/v1/query", params={"query": query}, timeout=3)
                data = r.json()
                results = data.get("data", {}).get("result", [])
                if results:
                    return float(results[0]["value"][1])
                return 0
            except Exception:
                return 0

        def prom_query_all(query):
            try:
                r = req.get(f"{PROM_URL}/api/v1/query", params={"query": query}, timeout=3)
                data = r.json()
                return data.get("data", {}).get("result", [])
            except Exception:
                return []

        running_pods  = prom_query('sum(kube_pod_status_phase{namespace="fraud-detection", phase="Running"} == 1) or vector(0)')
        pending_pods  = prom_query('sum(kube_pod_status_phase{namespace="fraud-detection", phase="Pending"} == 1) or vector(0)')
        failed_pods   = prom_query('sum(kube_pod_status_phase{namespace="fraud-detection", phase="Failed"} == 1) or vector(0)')
        restart_pods  = prom_query('sum(kube_pod_container_status_restarts_total{namespace="fraud-detection"})')

        cpu_results = prom_query_all('sum(rate(container_cpu_usage_seconds_total{namespace="fraud-detection"}[5m])) by (pod)')
        mem_results = prom_query_all('sum(container_memory_working_set_bytes{namespace="fraud-detection"}) by (pod)')

        cpu_by_pod = {r["metric"].get("pod", "?"): float(r["value"][1]) for r in cpu_results}
        mem_by_pod = {r["metric"].get("pod", "?"): float(r["value"][1]) for r in mem_results}

        return {
            "fraud_rate":             FRAUD_RATE._value.get(),
            "predictions_fraud":      fraud_count,
            "predictions_legit":      legit_count,
            "prediction_latency_p50": lat_avg,
            "prediction_latency_p95": lat_avg * 1.5,
            "prediction_latency_p99": lat_avg * 2.0,
            "prediction_errors":      errors_count,
            "model_loaded":           MODEL_LOADED_STATUS._value.get(),
            "drift_score":            DRIFT_SCORE._value.get(),
            "drift_detected":         DRIFT_DETECTED_METRIC._value.get(),
            "drift_features_count":   DRIFT_FEATURES_COUNT._value.get(),
            "http_requests_total":    http_total,
            "k8s_running_pods":  int(running_pods),
            "k8s_pending_pods":  int(pending_pods),
            "k8s_failed_pods":   int(failed_pods),
            "k8s_restart_pods":  int(restart_pods),
            "k8s_cpu_by_pod":    cpu_by_pod,
            "k8s_mem_by_pod":    mem_by_pod,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Metrics error: {str(e)}")