import sys
import requests

def push(build_status: int):
    metrics = f"""# HELP fraud_jenkins_build_status Last Jenkins ML pipeline build status
# TYPE fraud_jenkins_build_status gauge
fraud_jenkins_build_status {build_status}
"""
    url = "http://prometheus-pushgateway.monitoring.svc.cluster.local:9091"
    try:
        resp = requests.post(
            f"{url}/metrics/job/jenkins_ml_pipeline",
            data=metrics,
            timeout=5
        )
        print(f"✅ Metrics pushed → {resp.status_code}")
    except Exception as e:
        print(f"⚠️ Push failed: {e}")
        print("⚠️ Jenkins Build Status non mis à jour")

if __name__ == '__main__':
    status = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    push(status)