import React, { useEffect, useState } from 'react';
import { Brain, AlertTriangle, Info } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { GlassPanel, LoadingSkeleton, MetricCard, StatusBadge } from '../components';
import { api } from '../services/api';
import { useAppStore } from '../store/useAppStore';
import type { ConjunctionEvent, PredictResponse } from '../types/orbitguard';

export const CollisionRiskIntelligence: React.FC = () => {
  const { selectedEventId, setSelectedEventId } = useAppStore();
  const [events, setEvents] = useState<ConjunctionEvent[]>([]);
  const [prediction, setPrediction] = useState<PredictResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .events({ page: 1, page_size: 25 })
      .then((res) => {
        setEvents(res.events ?? []);
        if (!selectedEventId && res.events?.length > 0) {
          setSelectedEventId(res.events[0].event_id);
        }
      })
      .catch(() => {});
  }, [selectedEventId, setSelectedEventId]);

  useEffect(() => {
    if (!selectedEventId) {
      setLoading(false);
      return;
    }
    let active = true;
    setLoading(true);
    setError(null);
    api
      .predict({ event_id: selectedEventId })
      .then((res) => {
        if (!active) return;
        setPrediction(res);
      })
      .catch((err) => {
        if (!active) return;
        setError(err instanceof Error ? err.message : 'Prediction request failed');
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [selectedEventId]);

  const riskVariant =
    prediction?.risk_category === 'CRITICAL' || prediction?.risk_category === 'HIGH'
      ? 'danger'
      : prediction?.risk_category === 'MODERATE'
      ? 'warning'
      : prediction?.risk_category === 'LOW'
      ? 'success'
      : 'neutral';

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="flex items-center gap-2 text-2xl font-bold tracking-tight text-slate-100">
            <Brain className="h-6 w-6 text-cyan-400" />
            Collision Risk Intelligence
          </h1>
          <p className="text-sm text-slate-400">
            ML-predicted log10-risk score, feature importance attribution, and residual diagnostics.
          </p>
        </div>

        <select
          value={selectedEventId ? String(selectedEventId) : ''}
          onChange={(e) => setSelectedEventId(e.target.value)}
          className="rounded-lg border border-slate-700 bg-slate-900/90 px-3 py-2 text-sm text-slate-100 focus:border-cyan-400 focus:outline-none"
        >
          {events.length === 0 && <option value="">No events available</option>}
          {events.map((ev) => (
            <option key={String(ev.event_id)} value={String(ev.event_id)}>
              Event #{String(ev.event_id)}
            </option>
          ))}
        </select>
      </div>

      <GlassPanel className="border-cyan-500/30 bg-cyan-950/10 p-3 text-xs text-cyan-200">
        <div className="flex items-center gap-2">
          <Info className="h-4 w-4 shrink-0 text-cyan-400" />
          <span>
            Predicted log-risk is a regression estimate of log10(risk) from CDM features and is
            distinct from physical collision probability (Pc) computed via orbital covariance integration.
          </span>
        </div>
      </GlassPanel>

      {error && (
        <GlassPanel className="border-rose-500/40 bg-rose-950/20 p-4 text-sm text-rose-300">
          <div className="flex items-center gap-2">
            <AlertTriangle className="h-4 w-4" />
            <span>{error}</span>
          </div>
        </GlassPanel>
      )}

      {loading ? (
        <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
          <LoadingSkeleton className="h-28" />
          <LoadingSkeleton className="h-28" />
          <LoadingSkeleton className="h-28" />
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
          <MetricCard
            label="Predicted Log-Risk"
            value={
              prediction?.available && prediction.predicted_log_risk !== undefined
                ? prediction.predicted_log_risk.toFixed(4)
                : 'Unavailable'
            }
            sublabel={prediction?.note ?? prediction?.message ?? 'Model artifact required'}
            accent="cyan"
          />
          <MetricCard
            label="Risk Category"
            value={prediction?.risk_category ?? 'UNKNOWN'}
            sublabel="Operational triage tier"
            accent={riskVariant === 'danger' ? 'red' : riskVariant === 'warning' ? 'amber' : riskVariant === 'success' ? 'success' : 'blue'}
          />
          <MetricCard
            label="Active Model"
            value={prediction?.model_name ?? 'Unavailable'}
            sublabel={prediction?.available ? 'Inference ready' : 'No model loaded'}
            accent="purple"
          />
        </div>
      )}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <GlassPanel className="p-5">
          <h2 className="mb-4 text-base font-semibold text-slate-100">
            Feature Importance
          </h2>
          {prediction?.available &&
          prediction.feature_importance &&
          prediction.feature_importance.length > 0 ? (
            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={prediction.feature_importance.slice(0, 10)}
                  layout="vertical"
                  margin={{ left: 30 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                  <XAxis type="number" stroke="#94A3B8" fontSize={12} />
                  <YAxis dataKey="feature" type="category" stroke="#94A3B8" fontSize={11} width={110} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#0B1424',
                      borderColor: '#1E293B',
                      color: '#F1F5F9',
                    }}
                  />
                  <Bar dataKey="importance" fill="#00D9FF" radius={[0, 4, 4, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="flex h-64 items-center justify-center rounded-lg border border-dashed border-slate-700/70 text-sm text-slate-400">
              {prediction?.message ?? 'Feature importance unavailable.'}
            </div>
          )}
        </GlassPanel>

        <GlassPanel className="p-5">
          <h2 className="mb-4 text-base font-semibold text-slate-100">
            Residual Diagnostics (Actual vs Residual)
          </h2>
          {prediction?.available && prediction.residuals && prediction.residuals.length > 0 ? (
            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <ScatterChart>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                  <XAxis dataKey="actual" name="Actual" stroke="#94A3B8" fontSize={12} />
                  <YAxis dataKey="residual" name="Residual" stroke="#94A3B8" fontSize={12} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#0B1424',
                      borderColor: '#1E293B',
                      color: '#F1F5F9',
                    }}
                  />
                  <Scatter data={prediction.residuals} fill="#9865FF" />
                </ScatterChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="flex h-64 items-center justify-center rounded-lg border border-dashed border-slate-700/70 text-sm text-slate-400">
              {prediction?.message ?? 'Residual diagnostics unavailable.'}
            </div>
          )}
        </GlassPanel>
      </div>
    </div>
  );
};
