import React, { useCallback, useEffect, useState } from 'react';
import { BookOpen, RefreshCw } from 'lucide-react';
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { GlassPanel, LoadingSkeleton, MetricCard } from '../components';
import { api } from '../services/api';
import type { ResearchMetricsResponse } from '../types/orbitguard';

export const ResearchAnalytics: React.FC = () => {
  const [data, setData] = useState<ResearchMetricsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadData = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.researchMetrics();
      setData(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load research metrics');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadData();
  }, [loadData]);

  const m = data?.metrics;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold text-white">Research Analytics</h1>
          <p className="text-sm text-slate-400">
            Scientific evaluation metrics, calibration diagnostics, and summary findings
          </p>
        </div>
        <button
          type="button"
          onClick={() => void loadData()}
          disabled={loading}
          className="inline-flex items-center gap-2 rounded-lg border border-cyan-500/40 bg-cyan-500/10 px-3 py-1.5 text-sm font-medium text-cyan-300 transition hover:bg-cyan-500/20 disabled:opacity-50"
        >
          <RefreshCw className={`h-4 w-4 ${loading ? 'animate-spin' : ''}`} />
          Refresh
        </button>
      </div>

      {error && (
        <GlassPanel className="border-rose-500/40 bg-rose-500/10">
          <p className="text-sm text-rose-300">{error}</p>
        </GlassPanel>
      )}

      {loading && !data ? (
        <LoadingSkeleton rows={4} />
      ) : data && !data.available ? (
        <GlassPanel>
          <p className="text-sm text-slate-400">
            {data.message || 'Research metrics are currently unavailable.'}
          </p>
        </GlassPanel>
      ) : (
        <>
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <MetricCard
              label="RMSE"
              value={m?.rmse !== undefined ? m.rmse.toFixed(4) : 'N/A'}
            />
            <MetricCard
              label="R² Score"
              value={m?.r2 !== undefined ? m.r2.toFixed(4) : 'N/A'}
            />
            <MetricCard
              label="90% Interval Coverage"
              value={
                m?.interval_coverage_90 !== undefined
                  ? `${(m.interval_coverage_90 * 100).toFixed(1)}%`
                  : 'N/A'
              }
            />
            <MetricCard
              label="OOD AUROC"
              value={m?.ood_auroc !== undefined ? m.ood_auroc.toFixed(4) : 'N/A'}
            />
          </div>

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <GlassPanel>
              <h2 className="mb-4 text-sm font-semibold text-white">Calibration Curve</h2>
              {data?.calibration_curve && data.calibration_curve.length > 0 ? (
                <div className="h-72 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={data.calibration_curve}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                      <XAxis dataKey="predicted_bin" stroke="#94a3b8" fontSize={12} />
                      <YAxis stroke="#94a3b8" fontSize={12} />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: '#0B1424',
                          borderColor: '#1e293b',
                          color: '#f8fafc',
                        }}
                      />
                      <Legend />
                      <Line
                        type="monotone"
                        dataKey="observed_mean"
                        name="Observed"
                        stroke="#00D9FF"
                        strokeWidth={2}
                      />
                      <Line
                        type="monotone"
                        dataKey="ideal"
                        name="Ideal"
                        stroke="#64748b"
                        strokeDasharray="4 4"
                      />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <p className="text-sm text-slate-400">No calibration curve data available.</p>
              )}
            </GlassPanel>

            <GlassPanel>
              <div className="mb-4 flex items-center gap-2">
                <BookOpen className="h-4 w-4 text-cyan-400" />
                <h2 className="text-sm font-semibold text-white">Scientific Summary</h2>
              </div>
              {data?.summary_notes && data.summary_notes.length > 0 ? (
                <ul className="space-y-2.5 text-sm text-slate-300">
                  {data.summary_notes.map((note, idx) => (
                    <li key={idx} className="flex items-start gap-2">
                      <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-cyan-400" />
                      <span>{note}</span>
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="text-sm text-slate-400">No summary notes available.</p>
              )}
            </GlassPanel>
          </div>
        </>
      )}
    </div>
  );
};

export default ResearchAnalytics;
