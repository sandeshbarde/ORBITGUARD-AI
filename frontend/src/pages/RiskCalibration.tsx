import React, { useEffect, useState } from 'react';
import { Sliders, AlertTriangle, Info } from 'lucide-react';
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

export const RiskCalibration: React.FC = () => {
  const [research, setResearch] = useState<ResearchMetricsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    setLoading(true);
    api
      .researchMetrics()
      .then((res) => {
        if (!active) return;
        setResearch(res);
      })
      .catch((err) => {
        if (!active) return;
        setError(err instanceof Error ? err.message : 'Failed to load calibration metrics');
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const metrics = research?.metrics;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="flex items-center gap-2 text-2xl font-bold tracking-tight text-slate-100">
          <Sliders className="h-6 w-6 text-emerald-400" />
          Risk Calibration
        </h1>
        <p className="text-sm text-slate-400">
          Regression calibration curves, slope/intercept diagnostics, and prediction interval coverage.
        </p>
      </div>

      <GlassPanel className="border-emerald-500/30 bg-emerald-950/10 p-3 text-xs text-emerald-200">
        <div className="flex items-center gap-2">
          <Info className="h-4 w-4 shrink-0 text-emerald-400" />
          <span>
            Regression calibration evaluates whether predicted log10(risk) and its 90% intervals
            match empirical outcomes, distinct from binary probability calibration.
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
            label="Calibration Slope"
            value={
              research?.available && metrics?.calibration_slope !== undefined
                ? metrics.calibration_slope.toFixed(4)
                : 'Unavailable'
            }
            sublabel="Ideal = 1.0000"
            accent="success"
          />
          <MetricCard
            label="Calibration Intercept"
            value={
              research?.available && metrics?.calibration_intercept !== undefined
                ? metrics.calibration_intercept.toFixed(4)
                : 'Unavailable'
            }
            sublabel="Ideal = 0.0000"
            accent="cyan"
          />
          <MetricCard
            label="90% Interval Coverage"
            value={
              research?.available && metrics?.interval_coverage_90 !== undefined
                ? `${(metrics.interval_coverage_90 * 100).toFixed(1)}%`
                : 'Unavailable'
            }
            sublabel="Target = 90.0%"
            accent="purple"
          />
        </div>
      )}

      <GlassPanel className="p-5">
        <h2 className="mb-4 text-base font-semibold text-slate-100">
          Calibration Curve (Predicted vs Observed Mean)
        </h2>
        {research?.available &&
        research.calibration_curve &&
        research.calibration_curve.length > 0 ? (
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={research.calibration_curve}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                <XAxis dataKey="predicted_bin" stroke="#94A3B8" fontSize={12} />
                <YAxis stroke="#94A3B8" fontSize={12} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0B1424',
                    borderColor: '#1E293B',
                    color: '#F1F5F9',
                  }}
                />
                <Legend />
                <Line
                  type="monotone"
                  dataKey="observed_mean"
                  name="Observed Mean"
                  stroke="#2CE6A6"
                  strokeWidth={2}
                  dot={{ r: 4 }}
                />
                <Line
                  type="monotone"
                  dataKey="ideal"
                  name="Ideal (y = x)"
                  stroke="#64748B"
                  strokeDasharray="5 5"
                  dot={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        ) : (
          <div className="flex h-72 items-center justify-center rounded-lg border border-dashed border-slate-700/70 text-sm text-slate-400">
            {research?.message ?? 'Calibration curve data unavailable.'}
          </div>
        )}
      </GlassPanel>
    </div>
  );
};
