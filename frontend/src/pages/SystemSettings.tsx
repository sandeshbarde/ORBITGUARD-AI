import React, { useCallback, useEffect, useState } from 'react';
import { Activity, Cpu, Database, Gauge, RefreshCw, Server, Sliders } from 'lucide-react';
import { GlassPanel, StatusBadge } from '../components';
import { api } from '../services/api';
import { getClientPerformanceSnapshot } from '../services/clientMetrics';
import { getRenderMetric, type RenderMetric } from '../services/renderMetrics';
import { useAppStore } from '../store/useAppStore';
import type { PerformanceResponse } from '../types/orbitguard';

const STATUS_VARIANT: Record<string, 'success' | 'warning' | 'danger' | 'neutral'> = {
  available: 'success',
  degraded: 'warning',
  unavailable: 'danger',
  unknown: 'neutral',
};

export const SystemSettings: React.FC = () => {
  const { lowPerfMode, toggleLowPerfMode, systemStatus, refreshSystemStatus } = useAppStore();
  const [refreshIntervalSec, setRefreshIntervalSec] = useState<number>(30);
  const [refreshing, setRefreshing] = useState(false);
  const [performance, setPerformance] = useState<PerformanceResponse | null>(null);
  const [performanceError, setPerformanceError] = useState<string | null>(null);
  const [performanceLoading, setPerformanceLoading] = useState(false);
  const [renderMetric, setRenderMetric] = useState<RenderMetric | null>(getRenderMetric());
  const [clientPerformance, setClientPerformance] = useState(getClientPerformanceSnapshot);

  const refreshPerformance = useCallback(async () => {
    setPerformanceLoading(true);
    try {
      const response = await api.performance();
      setPerformance(response);
      setPerformanceError(null);
    } catch (error) {
      setPerformanceError(error instanceof Error ? error.message : 'Performance metrics unavailable.');
    } finally {
      setPerformanceLoading(false);
    }
  }, []);

  useEffect(() => {
    void refreshPerformance();
    const timer = window.setInterval(() => void refreshPerformance(), refreshIntervalSec * 1000);
    return () => window.clearInterval(timer);
  }, [refreshPerformance, refreshIntervalSec]);

  useEffect(() => {
    const timer = window.setInterval(() => {
      setRenderMetric(getRenderMetric());
      setClientPerformance(getClientPerformanceSnapshot());
    }, 1000);
    return () => window.clearInterval(timer);
  }, []);

  const handleRefresh = async () => {
    setRefreshing(true);
    try {
      await Promise.all([refreshSystemStatus(), refreshPerformance()]);
    } finally {
      setRefreshing(false);
    }
  };

  const metricValue = (value: number | null | undefined, unit = '') =>
    value === null || value === undefined ? 'Unavailable' : `${value.toLocaleString()}${unit}`;

  const renderFps = renderMetric?.framesPerSecond === null || !renderMetric
    ? renderMetric?.state === 'idle'
      ? 'Idle'
      : renderMetric?.state === 'inactive'
        ? 'Inactive'
        : 'Not measured'
    : `${renderMetric.framesPerSecond} FPS`;
  const requestMetrics = clientPerformance.sample_count > 0 ? clientPerformance : performance;
  const slowestEndpoints = requestMetrics?.slowest_endpoints ?? [];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold text-white">System Settings</h1>
          <p className="text-sm text-slate-400">
            API health diagnostics, 3D rendering performance, and polling preferences
          </p>
        </div>
        <button
          type="button"
          onClick={() => void handleRefresh()}
          disabled={refreshing}
          className="inline-flex items-center gap-2 rounded-lg border border-cyan-500/40 bg-cyan-500/10 px-3 py-1.5 text-sm font-medium text-cyan-300 transition hover:bg-cyan-500/20 disabled:opacity-50"
        >
          <RefreshCw className={`h-4 w-4 ${refreshing ? 'animate-spin' : ''}`} />
          Check Health
        </button>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <GlassPanel>
          <div className="mb-4 flex items-center gap-2">
            <Server className="h-4 w-4 text-cyan-400" />
            <h2 className="text-sm font-semibold text-white">Backend &amp; Artifact Health</h2>
          </div>
          <div className="space-y-3 text-sm">
            <div className="flex items-center justify-between rounded-lg border border-slate-800 bg-slate-900/50 px-3 py-2.5">
              <span className="text-slate-300">FastAPI Service</span>
              <StatusBadge
                variant={STATUS_VARIANT[systemStatus.apiStatus] ?? 'neutral'}
                label={systemStatus.apiStatus}
              />
            </div>
            <div className="flex items-center justify-between rounded-lg border border-slate-800 bg-slate-900/50 px-3 py-2.5">
              <span className="text-slate-300">ESA Dataset</span>
              <StatusBadge
                variant={STATUS_VARIANT[systemStatus.datasetStatus] ?? 'neutral'}
                label={systemStatus.datasetStatus}
              />
            </div>
            <div className="flex items-center justify-between rounded-lg border border-slate-800 bg-slate-900/50 px-3 py-2.5">
              <span className="text-slate-300">ML Model Artifacts</span>
              <StatusBadge
                variant={STATUS_VARIANT[systemStatus.modelsStatus] ?? 'neutral'}
                label={systemStatus.modelsStatus}
              />
            </div>
            <div className="pt-1 text-xs text-slate-500">
              Last checked (UTC): {systemStatus.lastCheckedUtc ?? 'Never'}
            </div>
          </div>
        </GlassPanel>

        <GlassPanel>
          <div className="mb-4 flex items-center gap-2">
            <Sliders className="h-4 w-4 text-purple-400" />
            <h2 className="text-sm font-semibold text-white">Graphics &amp; Telemetry</h2>
          </div>
          <div className="space-y-4">
            <div className="flex items-center justify-between rounded-lg border border-slate-800 bg-slate-900/50 p-3">
              <div className="flex items-start gap-3">
                <Cpu className="mt-0.5 h-4 w-4 text-cyan-400" />
                <div>
                  <p className="text-sm font-medium text-white">Low-Performance 3D Mode</p>
                  <p className="text-xs text-slate-400">
                    Reduces Three.js geometry segments and cloud layers for 8 GB RAM / CPU systems
                  </p>
                </div>
              </div>
              <button
                type="button"
                onClick={toggleLowPerfMode}
                className={`rounded-full px-3 py-1 text-xs font-semibold transition ${
                  lowPerfMode
                    ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/40'
                    : 'bg-slate-800 text-slate-300 border border-slate-700'
                }`}
              >
                {lowPerfMode ? 'Enabled' : 'Disabled'}
              </button>
            </div>

            <div className="rounded-lg border border-slate-800 bg-slate-900/50 p-3">
              <label className="mb-1 block text-sm font-medium text-white">
                Health Poll Interval (seconds)
              </label>
              <select
                value={refreshIntervalSec}
                onChange={(e) => setRefreshIntervalSec(Number(e.target.value))}
                className="w-full rounded-lg border border-slate-700/70 bg-slate-900/80 px-3 py-1.5 text-sm text-slate-100 focus:border-cyan-400 focus:outline-none"
              >
                <option value={15}>15 seconds</option>
                <option value={30}>30 seconds (Default)</option>
                <option value={60}>60 seconds</option>
              </select>
            </div>
          </div>
        </GlassPanel>
      </div>

      <GlassPanel>
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <Activity className="h-4 w-4 text-cyan-400" />
            <div>
              <h2 className="text-sm font-semibold text-white">Runtime Performance</h2>
              <p className="text-xs text-slate-500">
                Bounded browser-observed API samples; server process, database, and model metrics come from the backend.
              </p>
            </div>
          </div>
          <span className="text-xs text-slate-500">
            {performanceLoading ? 'Refreshing…' : performance
              ? `Updated ${new Date(performance.generated_at_utc).toLocaleTimeString()}`
              : 'No sample'}
          </span>
        </div>

        {performanceError && (
          <div role="alert" className="mb-4 rounded-lg border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-sm text-rose-200">
            Performance data unavailable: {performanceError}
          </div>
        )}

        <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
          {[
            { label: 'API average', value: metricValue(requestMetrics?.average_response_ms, ' ms'), icon: Gauge },
            { label: 'Failure rate', value: metricValue(requestMetrics?.failure_rate_percent, '%'), icon: Activity },
            { label: 'Process memory', value: metricValue(performance?.process_memory_mb, ' MB'), icon: Cpu },
            { label: '3D render FPS', value: renderFps, icon: Gauge },
            { label: 'Active requests', value: metricValue(clientPerformance.active_requests), icon: Activity },
            { label: 'Database', value: performance?.database_status ?? 'Unavailable', icon: Database },
            { label: 'Model records', value: metricValue(performance?.models.length), icon: Cpu },
            { label: 'Sampled requests', value: metricValue(requestMetrics?.sample_count), icon: Server },
          ].map(({ label, value, icon: Icon }) => (
            <div key={label} className="rounded-lg border border-slate-800 bg-slate-900/50 p-3">
              <div className="mb-2 flex items-center gap-2 text-xs text-slate-400">
                <Icon className="h-3.5 w-3.5 text-cyan-400" />
                {label}
              </div>
              <p className="text-sm font-semibold text-white">{value}</p>
            </div>
          ))}
        </div>

        {performance?.models.length ? (
          <div className="mt-4 overflow-x-auto">
            <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-400">
              Model timings
            </h3>
            <table className="w-full min-w-[560px] text-left text-xs">
              <thead className="text-slate-500">
                <tr>
                  <th className="px-3 py-2 font-medium">Model</th>
                  <th className="px-3 py-2 font-medium">Status</th>
                  <th className="px-3 py-2 font-medium">Load</th>
                  <th className="px-3 py-2 font-medium">Inference</th>
                  <th className="px-3 py-2 font-medium">Runs</th>
                </tr>
              </thead>
              <tbody>
                {performance.models.map((model) => (
                  <tr key={model.id} className="border-t border-slate-800/80 text-slate-300">
                    <td className="px-3 py-2">{model.name}</td>
                    <td className="px-3 py-2">{model.status}</td>
                    <td className="px-3 py-2">{metricValue(model.last_load_duration_ms, ' ms')}</td>
                    <td className="px-3 py-2">{metricValue(model.last_inference_duration_ms, ' ms')}</td>
                    <td className="px-3 py-2">{model.inference_count}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <p className="mt-4 text-xs text-slate-500">
            Model timings are unavailable until a registered model has been loaded or used.
          </p>
        )}

        {!!slowestEndpoints.length && (
          <div className="mt-4 overflow-x-auto">
            <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-400">
              Slowest recent endpoints
            </h3>
            <table className="w-full min-w-[560px] text-left text-xs">
              <thead className="text-slate-500">
                <tr>
                  <th className="px-3 py-2 font-medium">Endpoint</th>
                  <th className="px-3 py-2 font-medium">Requests</th>
                  <th className="px-3 py-2 font-medium">Average</th>
                  <th className="px-3 py-2 font-medium">Peak</th>
                  <th className="px-3 py-2 font-medium">Failures</th>
                </tr>
              </thead>
              <tbody>
                {slowestEndpoints.map((endpoint) => (
                  <tr key={endpoint.route} className="border-t border-slate-800/80 text-slate-300">
                    <td className="px-3 py-2 font-mono">{endpoint.route}</td>
                    <td className="px-3 py-2">{endpoint.request_count}</td>
                    <td className="px-3 py-2">{endpoint.average_duration_ms} ms</td>
                    <td className="px-3 py-2">{endpoint.max_duration_ms} ms</td>
                    <td className="px-3 py-2">{endpoint.failure_rate_percent}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </GlassPanel>
    </div>
  );
};

export default SystemSettings;
