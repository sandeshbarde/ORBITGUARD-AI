import React, { useEffect, useState, useCallback } from 'react';
import {
  Activity,
  AlertTriangle,
  ArrowUpRight,
  BrainCircuit,
  Database,
  Gauge,
  Globe,
  RefreshCw,
  Satellite,
  ShieldCheck,
  TrendingUp,
} from 'lucide-react';
import {
  Area,
  AreaChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { GlassPanel, LoadingSkeleton, MetricCard, StatusBadge } from '../components';
import { api } from '../services/api';
import { useAppStore } from '../store/useAppStore';
import type {
  AvailabilityStatus,
  ConjunctionEvent,
  DatasetSummaryResponse,
  ModelsResponse,
  ResearchMetricsResponse,
} from '../types/orbitguard';

function formatNumber(value: number | undefined, digits = 0): string {
  if (value === undefined || !Number.isFinite(value)) return '—';
  return value.toLocaleString(undefined, {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

function statusVariant(status: AvailabilityStatus): 'success' | 'warning' | 'danger' | 'neutral' {
  if (status === 'available') return 'success';
  if (status === 'degraded') return 'warning';
  if (status === 'unavailable') return 'danger';
  return 'neutral';
}

function riskVariant(risk?: number): 'success' | 'warning' | 'danger' {
  if (risk === undefined) return 'success';
  if (risk > -4) return 'danger';
  if (risk > -6) return 'warning';
  return 'success';
}

export const MissionOverview: React.FC = () => {
  const { setActivePage, setSelectedEventId, systemStatus } = useAppStore();
  const [summary, setSummary] = useState<DatasetSummaryResponse | null>(null);
  const [models, setModels] = useState<ModelsResponse | null>(null);
  const [research, setResearch] = useState<ResearchMetricsResponse | null>(null);
  const [events, setEvents] = useState<ConjunctionEvent[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const fetchAll = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [dataset, modelInfo, researchInfo, eventList] = await Promise.all([
        api.datasetSummary(),
        api.models(),
        api.researchMetrics(),
        api.events({ page: 1, page_size: 5, sort_by: 'risk', sort_dir: 'desc' }),
      ]);
      setSummary(dataset);
      setModels(modelInfo);
      setResearch(researchInfo);
      setEvents(eventList.events);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load mission overview');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void fetchAll();
  }, [fetchAll]);

  const availableModelsCount = models?.models?.filter((model) => model.available).length ?? 0;
  const totalRows = summary?.total_rows ?? 0;
  const highRiskRows = summary?.high_risk_count ?? 0;
  const otherRiskRows = Math.max(0, totalRows - highRiskRows);
  const highRiskPercent = totalRows > 0 ? Math.min(100, (highRiskRows / totalRows) * 100) : 0;
  const selectedEvent = events[0];
  const maxRiskBinCount = Math.max(1, ...(summary?.risk_distribution ?? []).map((bin) => bin.count));

  const openEvent = (event: ConjunctionEvent) => {
    setSelectedEventId(event.event_id);
    setActivePage('conjunction-analysis');
  };

  return (
    <div className="space-y-4 pb-2">
      <header className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold tracking-tight text-slate-100 sm:text-2xl">
            Mission Overview
          </h1>
          <p className="text-xs text-slate-400 sm:text-sm">
            CDM conjunction monitoring, risk distribution, and model readiness.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <StatusBadge
            variant={statusVariant(systemStatus.datasetStatus)}
            label={`ESA Data: ${systemStatus.datasetStatus}`}
          />
          <StatusBadge
            variant={statusVariant(systemStatus.apiStatus)}
            label={`API: ${systemStatus.apiStatus}`}
          />
          <button
            type="button"
            onClick={() => void fetchAll()}
            disabled={loading}
            className="inline-flex items-center gap-2 rounded-lg border border-cyan-500/30 bg-cyan-500/10 px-3 py-2 text-xs font-medium text-cyan-200 transition hover:bg-cyan-500/20 disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
            Refresh
          </button>
        </div>
      </header>

      {error && (
        <GlassPanel className="border-rose-500/40 bg-rose-950/20 p-3">
          <div className="flex items-center gap-2 text-sm text-rose-300">
            <AlertTriangle className="h-4 w-4 shrink-0" />
            <span>{error}</span>
          </div>
        </GlassPanel>
      )}

      {loading ? (
        <div className="mission-overview-kpis grid grid-cols-2 gap-3">
          {Array.from({ length: 6 }, (_, index) => (
            <LoadingSkeleton key={index} className="h-24" />
          ))}
        </div>
      ) : (
        <div className="mission-overview-kpis grid grid-cols-2 gap-3">
          <MetricCard
            label="CDM Records"
            value={summary?.available ? formatNumber(summary.total_rows) : 'Unavailable'}
            sublabel="Dataset rows"
            icon={Database}
            accent="cyan"
            className="p-3"
          />
          <MetricCard
            label="Conjunctions"
            value={summary?.available ? formatNumber(summary.total_events) : 'Unavailable'}
            sublabel="Unique event IDs"
            icon={Satellite}
            accent="blue"
            className="p-3"
          />
          <MetricCard
            label="High-Risk Records"
            value={summary?.available ? formatNumber(highRiskRows) : 'Unavailable'}
            sublabel="Reported log-risk > -6"
            icon={AlertTriangle}
            accent="red"
            className="p-3"
          />
          <MetricCard
            label="Mean Log-Risk"
            value={
              summary?.available && summary.mean_log_risk !== undefined
                ? formatNumber(summary.mean_log_risk, 2)
                : 'Unavailable'
            }
            sublabel="Across available records"
            icon={TrendingUp}
            accent="purple"
            className="p-3"
          />
          <MetricCard
            label="Model Artifacts"
            value={models?.available ? formatNumber(availableModelsCount) : '0'}
            sublabel={models?.available ? 'Loaded models' : 'No trained models loaded'}
            icon={BrainCircuit}
            accent="success"
            className="p-3"
          />
          <MetricCard
            label="Dataset Status"
            value={summary?.available ? 'Valid' : 'Unavailable'}
            sublabel={
              summary?.available
                ? `${formatNumber(summary.feature_count)} columns`
                : 'Dataset unavailable'
            }
            icon={ShieldCheck}
            accent={summary?.available ? 'success' : 'amber'}
            className="p-3"
          />
        </div>
      )}

      <div className="mission-overview-main-grid grid grid-cols-1 gap-4">
        <section
          className="relative min-h-[320px] overflow-hidden rounded-xl border border-cyan-400/25 bg-[#050914] shadow-[0_12px_42px_rgba(0,0,0,0.5)]"
          style={{
            backgroundImage:
              "linear-gradient(90deg, rgba(3, 8, 18, 0.88) 0%, rgba(3, 8, 18, 0.52) 54%, rgba(3, 8, 18, 0.15) 100%), url('/earthrise-india-night-lights.jpg')",
            backgroundPosition: 'center',
            backgroundSize: 'cover',
          }}
        >
          <div className="pointer-events-none absolute inset-0 bg-gradient-to-t from-[#030812]/80 via-transparent to-[#030812]/15" />
          <div className="pointer-events-none absolute -right-10 top-12 h-44 w-[70%] rotate-[-12deg] rounded-[50%] border border-cyan-300/50 shadow-[0_0_16px_rgba(0,217,255,0.2)]" />
          <div className="pointer-events-none absolute right-[17%] top-[43%] h-3 w-3 rounded-full bg-rose-400 shadow-[0_0_0_8px_rgba(255,77,100,0.14),0_0_24px_rgba(255,77,100,0.9)]" />

          <div className="relative z-10 flex min-h-[320px] flex-col justify-between p-4 sm:p-5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="inline-flex items-center gap-2 rounded-full border border-cyan-300/30 bg-slate-950/55 px-3 py-1.5 text-xs text-cyan-100 backdrop-blur">
                <Globe className="h-4 w-4 text-cyan-300" />
                Earth observation · CDM event feed
              </div>
              <button
                type="button"
                onClick={() => {
                  if (selectedEvent) setSelectedEventId(selectedEvent.event_id);
                  setActivePage('earth-explorer');
                }}
                className="inline-flex items-center gap-1.5 rounded-lg border border-cyan-300/35 bg-slate-950/55 px-3 py-2 text-xs font-semibold text-cyan-100 backdrop-blur transition hover:bg-cyan-400/15"
              >
                Open 4D Explorer
                <ArrowUpRight className="h-3.5 w-3.5" />
              </button>
            </div>

            <div className="max-w-[390px] rounded-xl border border-slate-300/15 bg-slate-950/65 p-4 shadow-xl backdrop-blur-md">
              <div className="mb-3 flex items-center justify-between gap-2">
                <div>
                  <p className="text-[10px] font-semibold uppercase tracking-[0.18em] text-cyan-200/80">
                    Top-ranked conjunction
                  </p>
                  <h2 className="mt-1 text-lg font-bold text-white">
                    {selectedEvent ? `Event #${selectedEvent.event_id}` : 'Event data unavailable'}
                  </h2>
                </div>
                {selectedEvent && (
                  <StatusBadge
                    variant={riskVariant(selectedEvent.risk)}
                    label={
                      selectedEvent.risk !== undefined
                        ? `Log-risk ${formatNumber(selectedEvent.risk, 2)}`
                        : 'Risk not reported'
                    }
                  />
                )}
              </div>
              <div className="grid grid-cols-3 gap-3 border-t border-slate-700/70 pt-3">
                <div>
                  <p className="text-[10px] uppercase tracking-wide text-slate-400">Miss distance</p>
                  <p className="mt-1 text-sm font-semibold text-white">
                    {selectedEvent ? `${formatNumber(selectedEvent.miss_distance, 1)} m` : '—'}
                  </p>
                </div>
                <div>
                  <p className="text-[10px] uppercase tracking-wide text-slate-400">Rel. speed</p>
                  <p className="mt-1 text-sm font-semibold text-white">
                    {selectedEvent ? `${formatNumber(selectedEvent.relative_speed, 1)} m/s` : '—'}
                  </p>
                </div>
                <div>
                  <p className="text-[10px] uppercase tracking-wide text-slate-400">TCA</p>
                  <p className="mt-1 text-sm font-semibold text-white">
                    {selectedEvent?.time_to_tca !== undefined
                      ? `${formatNumber(selectedEvent.time_to_tca, 2)} h`
                      : '—'}
                  </p>
                </div>
              </div>
              <p className="mt-3 text-[10px] text-slate-400">
                CDM-reported values. Earth image and orbit overlay are illustrative, not event geometry.
              </p>
            </div>
          </div>
        </section>

        <div className="grid min-w-0 gap-4">
          <GlassPanel className="p-4">
            <div className="mb-3 flex items-center justify-between gap-3">
              <div>
                <h2 className="text-sm font-semibold text-slate-100">Collision Risk Summary</h2>
                <p className="text-[11px] text-slate-400">Record counts from the current dataset</p>
              </div>
              <StatusBadge
                variant={summary?.available ? 'info' : 'warning'}
                label={summary?.available ? 'ESA CDM' : 'Unavailable'}
              />
            </div>
            <div className="flex items-center gap-4">
              <div
                className="relative grid h-28 w-28 shrink-0 place-items-center rounded-full"
                style={{
                  background: `conic-gradient(#FF4D64 0 ${highRiskPercent}%, #3478F6 ${highRiskPercent}% 100%)`,
                }}
                aria-label={`${formatNumber(highRiskRows)} high-risk records out of ${formatNumber(totalRows)} records`}
              >
                <div className="grid h-[76px] w-[76px] place-content-center rounded-full bg-[#091321] text-center">
                  <span className="text-lg font-bold text-white">{formatNumber(highRiskRows)}</span>
                  <span className="text-[10px] text-slate-400">High-risk rows</span>
                </div>
              </div>
              <div className="min-w-0 flex-1 space-y-3 text-xs">
                <div className="flex items-center justify-between gap-2">
                  <span className="flex items-center gap-2 text-slate-300">
                    <span className="h-2 w-2 rounded-full bg-rose-400" />
                    Log-risk &gt; -6
                  </span>
                  <span className="font-semibold tabular-nums text-slate-100">
                    {formatNumber(highRiskRows)}
                  </span>
                </div>
                <div className="flex items-center justify-between gap-2">
                  <span className="flex items-center gap-2 text-slate-300">
                    <span className="h-2 w-2 rounded-full bg-blue-500" />
                    Other records
                  </span>
                  <span className="font-semibold tabular-nums text-slate-100">
                    {formatNumber(otherRiskRows)}
                  </span>
                </div>
                <div className="border-t border-slate-700/70 pt-2 text-slate-400">
                  Total CDM records <span className="float-right text-slate-200">{formatNumber(totalRows)}</span>
                </div>
              </div>
            </div>
          </GlassPanel>

          <GlassPanel className="min-w-0 p-4">
            <div className="mb-2 flex items-center justify-between">
              <h2 className="text-sm font-semibold text-slate-100">Recent Conjunction Events</h2>
              <button
                type="button"
                onClick={() => setActivePage('conjunction-analysis')}
                className="inline-flex items-center gap-1 text-xs font-medium text-cyan-300 hover:text-cyan-100"
              >
                View all <ArrowUpRight className="h-3 w-3" />
              </button>
            </div>
            {events.length > 0 ? (
              <div className="overflow-x-auto">
                <table className="w-full min-w-[380px] text-left text-[11px]">
                  <thead className="text-[10px] uppercase tracking-wide text-slate-400">
                    <tr className="border-b border-slate-700/70">
                      <th className="py-2 pr-2 font-medium">Event ID</th>
                      <th className="px-2 py-2 font-medium">TCA (h)</th>
                      <th className="px-2 py-2 font-medium">Miss (m)</th>
                      <th className="py-2 pl-2 text-right font-medium">Log-risk</th>
                    </tr>
                  </thead>
                  <tbody>
                    {events.slice(0, 4).map((event) => (
                      <tr key={String(event.event_id)} className="border-b border-slate-800/80 last:border-0">
                        <td className="py-2 pr-2">
                          <button
                            type="button"
                            onClick={() => openEvent(event)}
                            className="font-mono text-cyan-200 hover:text-white"
                          >
                            #{String(event.event_id)}
                          </button>
                        </td>
                        <td className="px-2 py-2 tabular-nums text-slate-300">
                          {formatNumber(event.time_to_tca, 2)}
                        </td>
                        <td className="px-2 py-2 tabular-nums text-slate-300">
                          {formatNumber(event.miss_distance, 1)}
                        </td>
                        <td className="py-2 pl-2 text-right">
                          {event.risk !== undefined ? (
                            <StatusBadge
                              variant={riskVariant(event.risk)}
                              label={formatNumber(event.risk, 2)}
                              className="px-1.5"
                            />
                          ) : (
                            <span className="text-slate-500">—</span>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <div className="flex h-24 items-center justify-center text-xs text-slate-400">
                {loading ? 'Loading events…' : 'No event records available.'}
              </div>
            )}
          </GlassPanel>

          <GlassPanel className="p-4">
            <div className="mb-3 flex items-center justify-between">
              <h2 className="text-sm font-semibold text-slate-100">System Health</h2>
              <span className="inline-flex items-center gap-1.5 text-[11px] text-slate-300">
                <span
                  className={`h-2 w-2 rounded-full ${
                    systemStatus.apiStatus === 'available' &&
                    systemStatus.datasetStatus === 'available'
                      ? 'bg-emerald-400'
                      : 'bg-amber-400'
                  }`}
                />
                {systemStatus.apiStatus === 'available' &&
                systemStatus.datasetStatus === 'available'
                  ? 'Services operational'
                  : 'Check service status'}
              </span>
            </div>
            <div className="grid grid-cols-3 gap-2">
              {[
                { label: 'API Services', status: systemStatus.apiStatus, icon: Activity },
                { label: 'Data Pipeline', status: systemStatus.datasetStatus, icon: Database },
                { label: 'ML Models', status: systemStatus.modelsStatus, icon: BrainCircuit },
              ].map(({ label, status, icon: Icon }) => (
                <div
                  key={label}
                  className="rounded-lg border border-slate-700/70 bg-slate-950/35 px-2 py-2 text-center"
                >
                  <Icon className="mx-auto mb-1 h-4 w-4 text-cyan-300" />
                  <p className="truncate text-[10px] text-slate-300">{label}</p>
                  <p className={`mt-0.5 text-[10px] capitalize ${
                    status === 'available' ? 'text-emerald-300' : 'text-amber-300'
                  }`}>
                    {status}
                  </p>
                </div>
              ))}
            </div>
          </GlassPanel>
        </div>
      </div>

      <div className="mission-overview-bottom-grid grid grid-cols-1 gap-4">
        <GlassPanel className="p-4">
          <div className="mb-3 flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Activity className="h-4 w-4 text-cyan-300" />
              <h2 className="text-sm font-semibold text-slate-100">Risk Distribution</h2>
            </div>
            <span className="text-[10px] text-slate-400">Log-risk bins · CDM records</span>
          </div>
          <div className="space-y-2">
            {(summary?.risk_distribution ?? []).map((bin) => (
              <div key={bin.bin} className="grid grid-cols-[96px_1fr_42px] items-center gap-2 text-[10px]">
                <span className="truncate text-slate-400" title={bin.bin}>{bin.bin}</span>
                <div className="h-1.5 overflow-hidden rounded-full bg-slate-800">
                  <div
                    className="h-full rounded-full bg-gradient-to-r from-blue-500 to-cyan-300"
                    style={{ width: `${(bin.count / maxRiskBinCount) * 100}%` }}
                  />
                </div>
                <span className="text-right tabular-nums text-slate-300">{formatNumber(bin.count)}</span>
              </div>
            ))}
            {!summary?.risk_distribution?.length && (
              <p className="py-8 text-center text-xs text-slate-400">Risk distribution unavailable.</p>
            )}
          </div>
        </GlassPanel>

        <GlassPanel className="p-4">
          <div className="mb-3 flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <TrendingUp className="h-4 w-4 text-cyan-300" />
              <h2 className="text-sm font-semibold text-slate-100">Mean Log-Risk by Mission</h2>
            </div>
            <StatusBadge
              variant={summary?.available ? 'success' : 'warning'}
              label={summary?.available ? 'Live Dataset' : 'Unavailable'}
              className="px-2"
            />
          </div>
          {summary?.trend_series?.length ? (
            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={summary.trend_series}>
                  <defs>
                    <linearGradient id="missionRiskGradient" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%" stopColor="#00D9FF" stopOpacity={0.35} />
                      <stop offset="95%" stopColor="#00D9FF" stopOpacity={0} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                  <XAxis dataKey="label" stroke="#94A3B8" fontSize={10} />
                  <YAxis stroke="#94A3B8" fontSize={10} width={32} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#0B1424',
                      borderColor: '#1E293B',
                      color: '#F1F5F9',
                      fontSize: 11,
                    }}
                  />
                  <Area
                    type="monotone"
                    dataKey="mean_risk"
                    name="Mean log-risk"
                    stroke="#00D9FF"
                    fill="url(#missionRiskGradient)"
                  />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="flex h-56 items-center justify-center text-xs text-slate-400">
              Mission trend data unavailable.
            </div>
          )}
        </GlassPanel>

        <GlassPanel className="p-4">
          <div className="mb-3 flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Gauge className="h-4 w-4 text-violet-300" />
              <h2 className="text-sm font-semibold text-slate-100">Recorded Model Performance</h2>
            </div>
            <span className="text-[10px] text-slate-400">Experiment results</span>
          </div>
          <div className="grid grid-cols-2 gap-2">
            {[
              { label: 'RMSE', value: research?.metrics?.rmse },
              { label: 'MAE', value: research?.metrics?.mae },
              { label: 'R²', value: research?.metrics?.r2 },
              { label: '90% Coverage', value: research?.metrics?.interval_coverage_90 },
            ].map(({ label, value }) => (
              <div
                key={label}
                className="rounded-lg border border-slate-700/70 bg-slate-950/35 px-3 py-3"
              >
                <p className="text-[10px] text-slate-400">{label}</p>
                <p className="mt-1 text-lg font-semibold tabular-nums text-slate-100">
                  {value === undefined ? '—' : formatNumber(value, 3)}
                </p>
              </div>
            ))}
          </div>
          <p className="mt-3 text-[10px] leading-relaxed text-slate-500">
            These are recorded experiment metrics; no trained model artifacts are currently loaded.
          </p>
        </GlassPanel>
      </div>
    </div>
  );
};
