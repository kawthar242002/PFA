'use client';

import { useState, useEffect } from 'react';

const API_URL = process.env.NEXT_PUBLIC_API_URL || 'http://api.fraud.local';
const GRAFANA_URL = 'http://localhost:3001';

type DriftStatus = {
  drift_detected: boolean;
  status: string;
  last_check: string | null;
  report_available: boolean;
};

type Tab = 'grafana' | 'drift' | 'report';

export default function MonitoringPage() {
  const [activeTab, setActiveTab] = useState<Tab>('grafana');
  const [driftStatus, setDriftStatus] = useState<DriftStatus | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    fetch(`${API_URL}/drift-status`)
      .then(r => r.json())
      .then(data => { setDriftStatus(data); setLoading(false); })
      .catch(() => setLoading(false));
  }, []);

  const tabs: { id: Tab; label: string; icon: string }[] = [
    { id: 'grafana', label: 'Grafana Dashboards', icon: '◈' },
    { id: 'drift', label: 'Drift Status', icon: '⬡' },
    { id: 'report', label: 'Evidently Report', icon: '⊞' },
  ];

  return (
    <div style={{ maxWidth: 1200, margin: '0 auto' }}>
      {/* Header */}
      <div style={{ marginBottom: 32 }}>
        <h1 className="section-title">
          <span style={{
            width: 42, height: 42, borderRadius: 12,
            background: 'rgba(45,91,227,0.1)',
            border: '1px solid rgba(45,91,227,0.25)',
            display: 'flex', alignItems: 'center', justifyContent: 'center',
            fontSize: 20, color: 'var(--accent)', flexShrink: 0,
          }}>◈</span>
          Monitoring
        </h1>
        <p className="section-subtitle">
          Real-time model performance, data drift detection and Evidently reports.
        </p>
      </div>

      {/* Drift Status Banner */}
      {!loading && driftStatus && (
        <div style={{
          display: 'flex', alignItems: 'center', gap: 12,
          padding: '12px 20px', borderRadius: 'var(--radius)',
          marginBottom: 24,
          background: driftStatus.drift_detected ? 'var(--fraud-bg)' : 'var(--safe-bg)',
          border: `1px solid ${driftStatus.drift_detected ? 'var(--fraud-border)' : 'var(--safe-border)'}`,
        }}>
          <span style={{ fontSize: 18 }}>{driftStatus.drift_detected ? '🚨' : '✅'}</span>
          <div>
            <span style={{
              fontWeight: 700, fontSize: 14,
              color: driftStatus.drift_detected ? 'var(--fraud)' : 'var(--safe)',
            }}>
              {driftStatus.drift_detected ? 'Data Drift Detected' : 'Data Stable'}
            </span>
            {driftStatus.last_check && (
              <span style={{ fontSize: 12, color: 'var(--text-3)', marginLeft: 12 }}>
                Last check: {new Date(driftStatus.last_check).toLocaleString()}
              </span>
            )}
          </div>
          <span className={`badge ${driftStatus.drift_detected ? 'badge-fraud' : 'badge-safe'}`} style={{ marginLeft: 'auto' }}>
            {driftStatus.status}
          </span>
        </div>
      )}

      {/* Tabs */}
      <div style={{
        display: 'flex', gap: 4, marginBottom: 24,
        background: 'var(--surface)', border: '1px solid var(--border)',
        borderRadius: 'var(--radius)', padding: 4,
      }}>
        {tabs.map(tab => (
          <button
            key={tab.id}
            onClick={() => setActiveTab(tab.id)}
            style={{
              flex: 1, display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 8,
              padding: '9px 16px', borderRadius: 9, border: 'none', cursor: 'pointer',
              fontSize: 13, fontWeight: 600, fontFamily: 'var(--font-sans)',
              transition: 'all 0.15s ease',
              background: activeTab === tab.id ? 'var(--bg)' : 'transparent',
              color: activeTab === tab.id ? 'var(--text-1)' : 'var(--text-3)',
              boxShadow: activeTab === tab.id ? 'var(--shadow-sm)' : 'none',
              borderColor: activeTab === tab.id ? 'var(--border)' : 'transparent',
            }}
          >
            <span>{tab.icon}</span>
            {tab.label}
          </button>
        ))}
      </div>

      {/* Tab Content */}
      {activeTab === 'grafana' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
          {/* Info banner */}
          <div className="alert alert-info" style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <span>ℹ️</span>
            <span>
              Grafana is accessible at{' '}
              <a href="http://localhost:3001" target="_blank" rel="noreferrer"
                style={{ color: 'var(--accent)', fontWeight: 600 }}>
                localhost:3001
              </a>
              {' '}— make sure port-forward is running:
              <code style={{ marginLeft: 8, fontFamily: 'var(--font-mono)', fontSize: 12,
                background: 'var(--accent-bg)', padding: '2px 8px', borderRadius: 4 }}>
                kubectl port-forward svc/monitoring-grafana 3001:80 -n monitoring
              </code>
            </span>
          </div>

          {/* Grafana iframe */}
          <div className="card" style={{ overflow: 'hidden', borderRadius: 'var(--radius-lg)' }}>
            <div style={{
              padding: '16px 20px', borderBottom: '1px solid var(--border)',
              display: 'flex', alignItems: 'center', gap: 10,
              background: 'var(--surface-2)',
            }}>
              <span style={{ fontSize: 16 }}>◈</span>
              <span style={{ fontWeight: 600, fontSize: 14, color: 'var(--text-1)' }}>
                Model Performance Dashboard
              </span>
              <a href="http://localhost:3001" target="_blank" rel="noreferrer"
                style={{ marginLeft: 'auto', fontSize: 12, color: 'var(--accent)', fontWeight: 600, textDecoration: 'none' }}>
                Open in Grafana →
              </a>
            </div>
            <iframe
              src="http://localhost:3001/d/fraud-detection/fraud-detection-dashboard?orgId=1&refresh=30s&kiosk=tv"
              width="100%"
              height="600"
              frameBorder="0"
              style={{ display: 'block' }}
              title="Grafana Dashboard"
            />
          </div>
        </div>
      )}

      {activeTab === 'drift' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
          {loading ? (
            <div style={{ textAlign: 'center', padding: 60, color: 'var(--text-3)' }}>
              <div className="spinner" style={{ margin: '0 auto 16px', borderTopColor: 'var(--accent)', borderColor: 'var(--border)' }} />
              Loading drift status...
            </div>
          ) : driftStatus ? (
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: 16 }}>
              {/* Status Card */}
              <div className="card" style={{ padding: 24 }}>
                <div style={{ fontSize: 11, fontWeight: 600, letterSpacing: '0.05em', textTransform: 'uppercase', color: 'var(--text-3)', marginBottom: 12 }}>
                  Drift Status
                </div>
                <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
                  <span style={{ fontSize: 32 }}>{driftStatus.drift_detected ? '🚨' : '✅'}</span>
                  <div>
                    <div style={{ fontSize: 22, fontWeight: 800, color: driftStatus.drift_detected ? 'var(--fraud)' : 'var(--safe)' }}>
                      {driftStatus.drift_detected ? 'DRIFT' : 'STABLE'}
                    </div>
                    <div style={{ fontSize: 12, color: 'var(--text-3)' }}>{driftStatus.status}</div>
                  </div>
                </div>
              </div>

              {/* Last Check Card */}
              <div className="card" style={{ padding: 24 }}>
                <div style={{ fontSize: 11, fontWeight: 600, letterSpacing: '0.05em', textTransform: 'uppercase', color: 'var(--text-3)', marginBottom: 12 }}>
                  Last Check
                </div>
                <div style={{ fontSize: 18, fontWeight: 700, color: 'var(--text-1)', fontFamily: 'var(--font-mono)' }}>
                  {driftStatus.last_check ? new Date(driftStatus.last_check).toLocaleDateString() : 'No data'}
                </div>
                <div style={{ fontSize: 12, color: 'var(--text-3)', marginTop: 4 }}>
                  {driftStatus.last_check ? new Date(driftStatus.last_check).toLocaleTimeString() : 'Run Jenkins pipeline'}
                </div>
              </div>

              {/* Report Card */}
              <div className="card" style={{ padding: 24 }}>
                <div style={{ fontSize: 11, fontWeight: 600, letterSpacing: '0.05em', textTransform: 'uppercase', color: 'var(--text-3)', marginBottom: 12 }}>
                  Evidently Report
                </div>
                <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                  <span style={{ fontSize: 24 }}>{driftStatus.report_available ? '📄' : '❌'}</span>
                  <div>
                    <div style={{ fontSize: 14, fontWeight: 700, color: 'var(--text-1)' }}>
                      {driftStatus.report_available ? 'Available' : 'Not available'}
                    </div>
                    {driftStatus.report_available && (
                      <button
                        onClick={() => setActiveTab('report')}
                        style={{ fontSize: 12, color: 'var(--accent)', fontWeight: 600, background: 'none', border: 'none', cursor: 'pointer', padding: 0, marginTop: 4 }}
                      >
                        View Report →
                      </button>
                    )}
                  </div>
                </div>
              </div>
            </div>
          ) : (
            <div className="alert alert-error">
              ⚠️ Could not fetch drift status. Make sure the backend is running.
            </div>
          )}
        </div>
      )}

      {activeTab === 'report' && (
        <div className="card" style={{ overflow: 'hidden', borderRadius: 'var(--radius-lg)' }}>
          <div style={{
            padding: '16px 20px', borderBottom: '1px solid var(--border)',
            display: 'flex', alignItems: 'center', gap: 10,
            background: 'var(--surface-2)',
          }}>
            <span style={{ fontSize: 16 }}>⊞</span>
            <span style={{ fontWeight: 600, fontSize: 14, color: 'var(--text-1)' }}>
              Evidently Drift Report
            </span>
          </div>
          <iframe
            src={`${API_URL}/drift-report`}
            width="100%"
            height="700"
            frameBorder="0"
            style={{ display: 'block' }}
            title="Evidently Drift Report"
          />
        </div>
      )}
    </div>
  );
}