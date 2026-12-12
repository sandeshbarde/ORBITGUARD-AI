import React, { useEffect, useState } from 'react';
import { Radio, Satellite as SatelliteIcon, AlertTriangle } from 'lucide-react';
import { GlassPanel, LoadingSkeleton, MetricCard, StatusBadge } from '../components';
import { api } from '../services/api';
import { useAppStore } from '../store/useAppStore';
import type { ConjunctionEvent, OrbitDataResponse } from '../types/orbitguard';

export const SatelliteTracking: React.FC = () => {
  const { selectedEventId, setSelectedEventId } = useAppStore();
  const [events, setEvents] = useState<ConjunctionEvent[]>([]);
  const [eventDetail, setEventDetail] = useState<ConjunctionEvent | null>(null);
  const [orbitData, setOrbitData] = useState<OrbitDataResponse | null>(null);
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
    Promise.all([api.eventDetail(selectedEventId), api.orbit(selectedEventId)])
      .then(([detailRes, orbitRes]) => {
        if (!active) return;
        setEventDetail(detailRes.event ?? null);
        setOrbitData(orbitRes);
      })
      .catch((err) => {
        if (!active) return;
        setError(err instanceof Error ? err.message : 'Failed to load tracking telemetry');
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [selectedEventId]);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="flex items-center gap-2 text-2xl font-bold tracking-tight text-slate-100">
            <Radio className="h-6 w-6 text-cyan-400" />
            Satellite Tracking
          </h1>
          <p className="text-sm text-slate-400">
            Object A (Target) &amp; Object B (Chaser) orbital parameters, covariance sigmas, and relative kinematics.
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
        <>
          <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
            <MetricCard
              label="Time to TCA"
              value={
                eventDetail?.time_to_tca !== undefined
                  ? `${Number(eventDetail.time_to_tca).toFixed(2)} h`
                  : orbitData?.time_to_tca_hours !== undefined
                  ? `${orbitData.time_to_tca_hours.toFixed(2)} h`
                  : 'Unavailable'
              }
              sublabel="Time of Closest Approach"
              accent="cyan"
            />
            <MetricCard
              label="Miss Distance"
              value={
                eventDetail?.miss_distance !== undefined
                  ? `${Number(eventDetail.miss_distance).toFixed(1)} m`
                  : orbitData?.miss_distance_m !== undefined
                  ? `${orbitData.miss_distance_m.toFixed(1)} m`
                  : 'Unavailable'
              }
              sublabel="Predicted separation at TCA"
              accent="amber"
            />
            <MetricCard
              label="Relative Speed"
              value={
                eventDetail?.relative_speed !== undefined
                  ? `${Number(eventDetail.relative_speed).toFixed(1)} m/s`
                  : orbitData?.relative_speed_mps !== undefined
                  ? `${orbitData.relative_speed_mps.toFixed(1)} m/s`
                  : 'Unavailable'
              }
              sublabel="Encounter closing velocity"
              accent="purple"
            />
          </div>

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <GlassPanel className="p-5">
              <div className="mb-4 flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <SatelliteIcon className="h-5 w-5 text-cyan-400" />
                  <h2 className="text-base font-semibold text-slate-100">
                    Object A — Target Spacecraft
                  </h2>
                </div>
                <StatusBadge variant="info" label="Primary" />
              </div>
              {eventDetail ? (
                <dl className="grid grid-cols-2 gap-3 text-sm">
                  <div className="rounded-lg bg-slate-900/60 p-3">
                    <dt className="text-xs text-slate-400">RCS Estimate (t_rcs)</dt>
                    <dd className="mt-1 font-mono text-slate-100">
                      {eventDetail.t_rcs_estimate !== undefined
                        ? Number(eventDetail.t_rcs_estimate).toFixed(4)
                        : '—'}
                    </dd>
                  </div>
                  <div className="rounded-lg bg-slate-900/60 p-3">
                    <dt className="text-xs text-slate-400">Radial Sigma (t_sigma_r)</dt>
                    <dd className="mt-1 font-mono text-slate-100">
                      {eventDetail.t_sigma_r !== undefined
                        ? `${Number(eventDetail.t_sigma_r).toFixed(2)} m`
                        : '—'}
                    </dd>
                  </div>
                  <div className="rounded-lg bg-slate-900/60 p-3">
                    <dt className="text-xs text-slate-400">Along-Track (t_sigma_t)</dt>
                    <dd className="mt-1 font-mono text-slate-100">
                      {eventDetail.t_sigma_t !== undefined
                        ? `${Number(eventDetail.t_sigma_t).toFixed(2)} m`
                        : '—'}
                    </dd>
                  </div>
                  <div className="rounded-lg bg-slate-900/60 p-3">
                    <dt className="text-xs text-slate-400">Cross-Track (t_sigma_n)</dt>
                    <dd className="mt-1 font-mono text-slate-100">
                      {eventDetail.t_sigma_n !== undefined
                        ? `${Number(eventDetail.t_sigma_n).toFixed(2)} m`
                        : '—'}
                    </dd>
                  </div>
                </dl>
              ) : (
                <p className="text-sm text-slate-400">No Object A telemetry available.</p>
              )}
            </GlassPanel>

            <GlassPanel className="p-5">
              <div className="mb-4 flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <SatelliteIcon className="h-5 w-5 text-amber-400" />
                  <h2 className="text-base font-semibold text-slate-100">
                    Object B — Chaser / Debris
                  </h2>
                </div>
                <StatusBadge variant="warning" label="Secondary" />
              </div>
              {eventDetail ? (
                <dl className="grid grid-cols-2 gap-3 text-sm">
                  <div className="rounded-lg bg-slate-900/60 p-3">
                    <dt className="text-xs text-slate-400">RCS Estimate (c_rcs)</dt>
                    <dd className="mt-1 font-mono text-slate-100">
                      {eventDetail.c_rcs_estimate !== undefined
                        ? Number(eventDetail.c_rcs_estimate).toFixed(4)
                        : '—'}
                    </dd>
                  </div>
                  <div className="rounded-lg bg-slate-900/60 p-3">
                    <dt className="text-xs text-slate-400">Radial Sigma (c_sigma_r)</dt>
                    <dd className="mt-1 font-mono text-slate-100">
                      {eventDetail.c_sigma_r !== undefined
                        ? `${Number(eventDetail.c_sigma_r).toFixed(2)} m`
                        : '—'}
                    </dd>
                  </div>
                  <div className="rounded-lg bg-slate-900/60 p-3">
                    <dt className="text-xs text-slate-400">Along-Track (c_sigma_t)</dt>
                    <dd className="mt-1 font-mono text-slate-100">
                      {eventDetail.c_sigma_t !== undefined
                        ? `${Number(eventDetail.c_sigma_t).toFixed(2)} m`
                        : '—'}
                    </dd>
                  </div>
                  <div className="rounded-lg bg-slate-900/60 p-3">
                    <dt className="text-xs text-slate-400">Cross-Track (c_sigma_n)</dt>
                    <dd className="mt-1 font-mono text-slate-100">
                      {eventDetail.c_sigma_n !== undefined
                        ? `${Number(eventDetail.c_sigma_n).toFixed(2)} m`
                        : '—'}
                    </dd>
                  </div>
                </dl>
              ) : (
                <p className="text-sm text-slate-400">No Object B telemetry available.</p>
              )}
            </GlassPanel>
          </div>
        </>
      )}
    </div>
  );
};
