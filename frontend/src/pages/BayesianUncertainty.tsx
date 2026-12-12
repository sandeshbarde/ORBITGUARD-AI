import React, { useEffect, useMemo, useState } from 'react';
import { Sigma, AlertTriangle } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { GlassPanel, LoadingSkeleton, MetricCard } from '../components';
import { api } from '../services/api';
import { useAppStore } from '../store/useAppStore';
import type { ConjunctionEvent, UncertaintyResponse } from '../types/orbitguard';

export const BayesianUncertainty: React.FC = () => {
  const { selectedEventId, setSelectedEventId } = useAppStore();
  const [events, setEvents] = useState<ConjunctionEvent[]>([]);
  const [data, setData] = useState<UncertaintyResponse | null>(null);
  const [confidence, setConfidence] = useState(0.9);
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
      .uncertainty({ event_id: selectedEventId, confidence_level: confidence })
      .then((res) => {
        if (!active) return;
        setData(res);
      })
      .catch((err) => {
        if (!active) return;
        setError(err instanceof Error ? err.message : 'Uncertainty estimation failed');
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [selectedEventId, confidence]);

  const histogramData = useMemo(() => {
    if (!data?.samples || data.samples.length === 0) return [];
    const min = Math.min(...data.samples);
    const max = Math.max(...data.samples);
    const bins = 12;
    const step = (max - min) / bins || 0.1;
    const counts = Array.from({ length: bins }, (_, i) => ({
      bin: (min + i * step).toFixed(2),
      count: 0,
    }));
    for (const s of data.samples) {
      const idx = Math.min(bins - 1, Math.max(0, Math.floor((s - min) / step)));
      counts[idx].count += 1;
    }
    return counts;
  }, [data?.samples]);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="flex items-center gap-2 text-2xl font-bold tracking-tight text-slate-100">
            <Sigma className="h-6 w-6 text-purple-400" />
            Bayesian Uncertainty
          </h1>
          <p className="text-sm text-slate-400">
            Epistemic (model) vs aleatoric (data) uncertainty decomposition and prediction intervals.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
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

          <select
            value={String(confidence)}
            onChange={(e) => setConfidence(Number(e.target.value))}
            className="rounded-lg border border-slate-700 bg-slate-900/90 px-3 py-2 text-sm text-slate-100 focus:border-cyan-400 focus:outline-none"
          >
            <option value="0.8">80% Interval</option>
            <option value="0.9">90% Interval</option>
            <option value="0.95">95% Interval</option>
          </select>
        </div>
      </div>

      {error && (
        <GlassPanel className="border-rose-500/40 bg-rose-950/20 p-4 text-sm text-rose-300">
          <div className="flex items-center gap-2">
            <AlertTriangle className="h-4 w-4" />
            <span>{error}</span>
          </div>
        </GlassPanel>
      )}

      {loading ? (
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <LoadingSkeleton className="h-28" />
          <LoadingSkeleton className="h-28" />
          <LoadingSkeleton className="h-28" />
          <LoadingSkeleton className="h-28" />
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <MetricCard
            label="Epistemic Std"
            value={
              data?.available && data.epistemic_std !== undefined
                ? data.epistemic_std.toFixed(4)
                : 'Unavailable'
            }
            sublabel="Model parameter uncertainty"
            accent="purple"
          />
          <MetricCard
            label="Aleatoric Std"
            value={
              data?.available && data.aleatoric_std !== undefined
                ? data.aleatoric_std.toFixed(4)
                : 'Unavailable'
            }
            sublabel="Irreducible observation noise"
            accent="cyan"
          />
          <MetricCard
            label="Total Std"
            value={
              data?.available && data.total_std !== undefined
                ? data.total_std.toFixed(4)
                : 'Unavailable'
            }
            sublabel="Combined predictive spread"
            accent="amber"
          />
          <MetricCard
            label={`${Math.round(confidence * 100)}% Prediction Interval`}
            value={
              data?.available &&
              data.interval_lower !== undefined &&
              data.interval_upper !== undefined
                ? `[${data.interval_lower.toFixed(2)}, ${data.interval_upper.toFixed(2)}]`
                : 'Unavailable'
            }
            sublabel={
              data?.predicted_log_risk !== undefined
                ? `Mean: ${data.predicted_log_risk.toFixed(3)}`
                : data?.message
            }
            accent="success"
          />
        </div>
      )}

      <GlassPanel className="p-5">
        <h2 className="mb-4 text-base font-semibold text-slate-100">
          Posterior Predictive Distribution
        </h2>
        {data?.available && histogramData.length > 0 ? (
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={histogramData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                <XAxis dataKey="bin" stroke="#94A3B8" fontSize={12} />
                <YAxis stroke="#94A3B8" fontSize={12} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0B1424',
                    borderColor: '#1E293B',
                    color: '#F1F5F9',
                  }}
                />
                <Bar dataKey="count" fill="#9865FF" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        ) : (
          <div className="flex h-72 items-center justify-center rounded-lg border border-dashed border-slate-700/70 text-sm text-slate-400">
            {data?.message ?? 'Posterior samples unavailable.'}
          </div>
        )}
      </GlassPanel>
    </div>
  );
};
