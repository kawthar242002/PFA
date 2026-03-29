import sys
import requests

def push(build_status: int, pushgateway_url: str):
    metrics = f"""# HELP fraud_jenkins_build_status Last Jenkins ML pipeline build status
# TYPE fraud_jenkins_build_status gauge
fraud_jenkins_build_status {build_status}
"""
    url = f"http://{pushgateway_url}/metrics/job/jenkins_ml_pipeline"
    try:
        resp = requests.post(url, data=metrics, timeout=5)
        print(f"✅ Metrics pushed → {resp.status_code}")
    except Exception as e:
        print(f"⚠️ Push failed: {e}")

if __name__ == '__main__':
    status = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    push(status, "prometheus-pushgateway.monitoring.svc.cluster.local:9091")