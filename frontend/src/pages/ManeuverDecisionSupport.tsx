import React, { useCallback, useEffect, useState } from 'react';
import { Compass, Info, Play, ShieldCheck } from 'lucide-react';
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
import type { ScenarioCompareRequest, ScenarioCompareResponse } from '../types/orbitguard';

export const ManeuverDecisionSupport: React.FC = () => {
  const { selectedEventId } = useAppStore();
  const [eventId, setEventId] = useState<string>(
    selectedEventId !== null ? String(selectedEventId) : '1'
  );
  const [deltaV, setDeltaV] = useState<number>(0.5);
  const [leadTimeHours, setLeadTimeHours] = useState<number>(24);
  const [direction, setDirection] =
    useState<NonNullable<ScenarioCompareRequest['direction']>>('prograde');

  const [data, setData] = useState<ScenarioCompareResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const runComparison = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.scenariosCompare({
        event_id: eventId.trim() || undefined,
        delta_v_mps: deltaV,
        lead_time_hours: leadTimeHours,
        direction,
      });
      setData(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to compare maneuver scenarios');
    } finally {
      setLoading(false);
    }
  }, [deltaV, direction, eventId, leadTimeHours]);

  useEffect(() => {
    void runComparison();
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  const chartData =
    data?.available &&
    data.baseline_miss_distance_m !== undefined &&
    data.scenario_miss_distance_m !== undefined
      ? [
          {
            name: 'Baseline',
            miss_distance_m: data.baseline_miss_distance_m,
          },
          {
            name: 'Hypothetical Delta-V',
            miss_distance_m: data.scenario_miss_distance_m,
          },
        ]
      : [];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold text-white">Maneuver Decision Support</h1>
          <p className="text-sm text-slate-400">
            Hypothetical conjunction-avoidance scenario comparison (human-in-the-loop analysis)
          </p>
        </div>
      </div>

      <GlassPanel className="border-cyan-500/30 bg-cyan-500/5">
        <div className="flex items-start gap-3">
          <Info className="mt-0.5 h-5 w-5 shrink-0 text-cyan-400" />
          <p className="text-sm text-slate-200">
            {data?.disclaimer ||
              'Decision-support simulation only. OrbitGuard AI does not issue autonomous spacecraft maneuver commands; all operational burn decisions require flight dynamics verification.'}
          </p>
        </div>
      </GlassPanel>

      <GlassPanel>
        <h2 className="mb-4 text-sm font-semibold text-white">Hypothetical Burn Parameters</h2>
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-5">
          <div>
            <label className="mb-1 block text-xs text-slate-400">Event ID</label>
            <input
              type="text"
              value={eventId}
              onChange={(e) => setEventId(e.target.value)}
              className="w-full rounded-lg border border-slate-700/70 bg-slate-900/80 px-3 py-1.5 text-sm text-slate-100 focus:border-cyan-400 focus:outline-none"
            />
          </div>
          <div>
            <label className="mb-1 block text-xs text-slate-400">Delta-V (m/s)</label>
            <input
              type="number"
              step="0.1"
              min="0"
              max="50"
              value={deltaV}
              onChange={(e) => setDeltaV(Number(e.target.value))}
              className="w-full rounded-lg border border-slate-700/70 bg-slate-900/80 px-3 py-1.5 text-sm text-slate-100 focus:border-cyan-400 focus:outline-none"
            />
          </div>
          <div>
            <label className="mb-1 block text-xs text-slate-400">Lead Time (hours)</label>
            <input
              type="number"
              step="1"
              min="1"
              max="168"
              value={leadTimeHours}
              onChange={(e) => setLeadTimeHours(Number(e.target.value))}
              className="w-full rounded-lg border border-slate-700/70 bg-slate-900/80 px-3 py-1.5 text-sm text-slate-100 focus:border-cyan-400 focus:outline-none"
            />
          </div>
          <div>
            <label className="mb-1 block text-xs text-slate-400">Burn Direction</label>
            <select
              value={direction}
              onChange={(e) =>
                setDirection(e.target.value as NonNullable<ScenarioCompareRequest['direction']>)
              }
              className="w-full rounded-lg border border-slate-700/70 bg-slate-900/80 px-3 py-1.5 text-sm text-slate-100 focus:border-cyan-400 focus:outline-none"
            >
              <option value="prograde">Prograde</option>
              <option value="retrograde">Retrograde</option>
              <option value="normal">Normal</option>
              <option value="radial">Radial</option>
            </select>
          </div>
          <div className="flex items-end">
            <button
              type="button"
              onClick={() => void runComparison()}
              disabled={loading}
              className="inline-flex w-full items-center justify-center gap-2 rounded-lg border border-cyan-500/40 bg-cyan-500/15 px-3 py-1.5 text-sm font-medium text-cyan-300 transition hover:bg-cyan-500/25 disabled:opacity-50"
            >
              <Play className="h-4 w-4" />
              {loading ? 'Comparing...' : 'Compare Scenario'}
            </button>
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
          <p className="text-sm text-slate-400">
            {data.message || 'Scenario comparison is unavailable for this event.'}
          </p>
        </GlassPanel>
      ) : (
        <>
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <MetricCard
              label="Baseline Miss Distance"
              value={
                data?.baseline_miss_distance_m !== undefined
                  ? `${data.baseline_miss_distance_m.toFixed(1)} m`
                  : 'N/A'
              }
              icon={Compass}
            />
            <MetricCard
              label="Scenario Miss Distance"
              value={
                data?.scenario_miss_distance_m !== undefined
                  ? `${data.scenario_miss_distance_m.toFixed(1)} m`
                  : 'N/A'
              }
              icon={ShieldCheck}
            />
            <MetricCard
              label="Baseline Log-Risk"
              value={
                data?.baseline_log_risk !== undefined
                  ? data.baseline_log_risk.toFixed(3)
                  : 'N/A'
              }
            />
            <MetricCard
              label="Scenario Log-Risk"
              value={
                data?.scenario_log_risk !== undefined
                  ? data.scenario_log_risk.toFixed(3)
                  : 'N/A'
              }
            />
          </div>

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <GlassPanel>
              <h2 className="mb-4 text-sm font-semibold text-white">Miss Distance Comparison</h2>
              {chartData.length > 0 ? (
                <div className="h-64 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={chartData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                      <XAxis dataKey="name" stroke="#94a3b8" fontSize={12} />
                      <YAxis stroke="#94a3b8" fontSize={12} />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: '#0B1424',
                          borderColor: '#1e293b',
                          color: '#f8fafc',
                        }}
                      />
                      <Bar
                        dataKey="miss_distance_m"
                        name="Miss Distance (m)"
                        fill="#3478F6"
                        radius={[4, 4, 0, 0]}
                      />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <p className="text-sm text-slate-400">No comparison data available.</p>
              )}
            </GlassPanel>

            <GlassPanel>
              <h2 className="mb-4 text-sm font-semibold text-white">Modeling Assumptions</h2>
              {data?.assumptions && data.assumptions.length > 0 ? (
                <ul className="space-y-2 text-sm text-slate-300">
                  {data.assumptions.map((item, idx) => (
                    <li key={idx} className="flex items-start gap-2">
                      <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-cyan-400" />
                      <span>{item}</span>
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="text-sm text-slate-400">No explicit assumptions returned.</p>
              )}
            </GlassPanel>
          </div>
        </>
      )}
    </div>
  );
};

export default ManeuverDecisionSupport;
