import React, { useCallback, useEffect, useState } from 'react';
import { Activity, AlertTriangle, RefreshCw, ShieldAlert } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { GlassPanel, LoadingSkeleton, MetricCard, StatusBadge } from '../components';
import { api } from '../services/api';
import { useAppStore } from '../store/useAppStore';
import type { OodDetectResponse, OodStatus } from '../types/orbitguard';

const OOD_STATUS_STYLE: Record<
  OodStatus,
  { variant: 'success' | 'warning' | 'danger' | 'neutral'; label: string }
> = {
  'In-distribution': { variant: 'success', label: 'In-distribution' },
  'Possible OOD': { variant: 'warning', label: 'Possible OOD' },
  'High OOD': { variant: 'danger', label: 'High OOD' },
  'Not evaluated': { variant: 'neutral', label: 'Not evaluated' },
};

export const OodDetection: React.FC = () => {
  const { selectedEventId, setSelectedEventId } = useAppStore();
  const [eventIdInput, setEventIdInput] = useState<string>(
    selectedEventId !== null ? String(selectedEventId) : '1'
  );
  const [data, setData] = useState<OodDetectResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const runDetection = useCallback(async (idValue: string) => {
    setLoading(true);
    setError(null);
    try {
      const parsedId = idValue.trim();
      const res = await api.oodDetect({
        event_id: parsedId !== '' ? parsedId : undefined,
      });
      setData(res);
      if (parsedId !== '') {
        setSelectedEventId(parsedId);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to evaluate OOD detection');
    } finally {
      setLoading(false);
    }
  }, [setSelectedEventId]);

  useEffect(() => {
    void runDetection(eventIdInput);
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  const oodStatus: OodStatus = data?.ood_status ?? 'Not evaluated';
  const statusStyle = OOD_STATUS_STYLE[oodStatus] ?? OOD_STATUS_STYLE['Not evaluated'];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold text-white">Out-of-Distribution Detection</h1>
          <p className="text-sm text-slate-400">
            Mahalanobis distance, Isolation Forest anomaly score, and feature drift diagnostics
          </p>
        </div>
        <div className="flex items-center gap-2">
          <input
            type="text"
            value={eventIdInput}
            onChange={(e) => setEventIdInput(e.target.value)}
            placeholder="Event ID"
            className="w-36 rounded-lg border border-slate-700/70 bg-slate-900/80 px-3 py-1.5 text-sm text-slate-100 placeholder-slate-500 focus:border-cyan-400 focus:outline-none"
          />
          <button
            type="button"
            onClick={() => void runDetection(eventIdInput)}
            disabled={loading}
            className="inline-flex items-center gap-2 rounded-lg border border-cyan-500/40 bg-cyan-500/10 px-3 py-1.5 text-sm font-medium text-cyan-300 transition hover:bg-cyan-500/20 disabled:opacity-50"
          >
            <RefreshCw className={`h-4 w-4 ${loading ? 'animate-spin' : ''}`} />
            Evaluate OOD
          </button>
        </div>
      </div>

      <GlassPanel className="border-amber-500/30 bg-amber-500/5">
        <div className="flex items-start gap-3">
          <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-amber-400" />
          <div className="text-sm text-amber-100/90">
            <span className="font-semibold text-amber-300">Interpretation Guardrail:</span> OOD
            scores measure feature-space novelty relative to the training distribution.{' '}
            <span className="font-semibold">
              Never interpret an OOD score as collision probability.
            </span>{' '}
            High OOD indicates reduced model extrapolation reliability.
          </div>
        </div>
      </GlassPanel>

      {error && (
        <GlassPanel className="border-rose-500/40 bg-rose-500/10">
          <p className="text-sm text-rose-300">{error}</p>
        </GlassPanel>
      )}

      {loading && !data ? (
        <LoadingSkeleton rows={4} />
      ) : data && !data.available ? (
        <GlassPanel>
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-3">
              <ShieldAlert className="h-5 w-5 text-slate-400" />
              <div>
                <h2 className="text-sm font-semibold text-white">OOD Detector Unavailable</h2>
                <p className="text-xs text-slate-400">
                  {data.message || 'OOD detector artifact or dataset is not currently loaded.'}
                </p>
              </div>
            </div>
            <StatusBadge variant="neutral" label="Not evaluated" />
          </div>
        </GlassPanel>
      ) : (
        <>
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <GlassPanel className="flex flex-col justify-between">
              <span className="text-xs uppercase tracking-wider text-slate-400">OOD State</span>
              <div className="mt-2">
                <StatusBadge variant={statusStyle.variant} label={statusStyle.label} />
              </div>
              <p className="mt-2 text-xs text-slate-400">
                {data?.note || 'Evaluated against training feature manifold'}
              </p>
            </GlassPanel>

            <MetricCard
              label="Mahalanobis Distance"
              value={
                data?.mahalanobis_distance !== undefined
                  ? data.mahalanobis_distance.toFixed(3)
                  : 'N/A'
              }
              sublabel={
                data?.threshold !== undefined ? `Threshold: ${data.threshold.toFixed(2)}` : undefined
              }
              icon={Activity}
            />

            <MetricCard
              label="Isolation Forest Score"
              value={
                data?.isolation_forest_score !== undefined
                  ? data.isolation_forest_score.toFixed(4)
                  : 'N/A'
              }
              sublabel="Anomaly decision function"
              icon={ShieldAlert}
            />

            <MetricCard
              label="Drifted Features"
              value={data?.top_drifted_features ? data.top_drifted_features.length : 0}
              sublabel="Top z-score contributors"
            />
          </div>

          <GlassPanel>
            <h2 className="mb-4 text-sm font-semibold text-white">
              Top Feature Drift (Absolute Z-Score)
            </h2>
            {data?.top_drifted_features && data.top_drifted_features.length > 0 ? (
              <div className="h-72 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={data.top_drifted_features.map((f) => ({
                      feature: f.feature,
                      abs_z: Math.abs(f.z_score),
                      z_score: f.z_score,
                    }))}
                    layout="vertical"
                    margin={{ top: 5, right: 24, left: 40, bottom: 5 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis type="number" stroke="#94a3b8" fontSize={12} />
                    <YAxis
                      type="category"
                      dataKey="feature"
                      stroke="#94a3b8"
                      fontSize={12}
                      width={130}
                    />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: '#0B1424',
                        borderColor: '#1e293b',
                        color: '#f8fafc',
                      }}
                    />
                    <Bar dataKey="abs_z" name="|Z-Score|" fill="#00D9FF" radius={[0, 4, 4, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <p className="text-sm text-slate-400">
                No feature drift breakdown available for this evaluation.
              </p>
            )}
          </GlassPanel>
        </>
      )}
    </div>
  );
};

export default OodDetection;
