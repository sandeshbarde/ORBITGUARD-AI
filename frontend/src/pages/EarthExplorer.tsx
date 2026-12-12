import React, { lazy, Suspense, useEffect, useMemo, useState } from 'react';
import { AlertTriangle, Globe } from 'lucide-react';
import { GlassPanel, StatusBadge } from '../components';
import { api } from '../services/api';
import { useAppStore } from '../store/useAppStore';
import type { ConjunctionEvent } from '../types/orbitguard';
import type { CdmFrameInput } from '../viewer4d/types';

const MissionControl = lazy(() =>
  import('./mission/MissionControl').then(({ MissionControl }) => ({ default: MissionControl }))
);
const Viewer4D = lazy(() =>
  import('../viewer4d/components/Viewer4D').then(({ Viewer4D }) => ({ default: Viewer4D }))
);

const REQUIRED_CDM_FIELDS = [
  'miss_distance',
  'relative_position_r',
  'relative_position_t',
  'relative_position_n',
  'relative_velocity_r',
  'relative_velocity_t',
  'relative_velocity_n',
  'time_to_tca',
] as const;

function finiteField(event: ConjunctionEvent, name: string): number | undefined {
  const value = event[name];
  return typeof value === 'number' && Number.isFinite(value) ? value : undefined;
}

function optionalSigma(event: ConjunctionEvent, name: string): number | null {
  return finiteField(event, name) ?? null;
}

export const EarthExplorer: React.FC = () => {
  const { selectedEventId, setSelectedEventId, lowPerfMode } = useAppStore();
  const [events, setEvents] = useState<ConjunctionEvent[]>([]);
  const [eventError, setEventError] = useState<string | null>(null);
  const [viewMode, setViewMode] = useState<'earth3d' | 'rtn4d'>('earth3d');

  useEffect(() => {
    let active = true;
    api
      .events({ page: 1, page_size: 25 })
      .then((response) => {
        if (!active) return;
        setEvents(response.events);
        setEventError(response.available ? null : response.message ?? 'Historical event data unavailable.');
        if (!selectedEventId && response.events.length > 0) {
          setSelectedEventId(response.events[0].event_id);
        }
      })
      .catch((error: unknown) => {
        if (active) {
          setEventError(error instanceof Error ? error.message : 'Failed to load conjunction records.');
        }
      });
    return () => {
      active = false;
    };
  }, [selectedEventId, setSelectedEventId]);

  const selectedEvent = useMemo(
    () => events.find((event) => String(event.event_id) === String(selectedEventId)) ?? null,
    [events, selectedEventId]
  );

  const cdmData = useMemo<CdmFrameInput | null>(() => {
    if (!selectedEvent) return null;
    const requiredValues = REQUIRED_CDM_FIELDS.map((name) => finiteField(selectedEvent, name));
    if (requiredValues.some((value) => value === undefined)) return null;

    return {
      miss_distance: requiredValues[0]!,
      relative_position_r: requiredValues[1]!,
      relative_position_t: requiredValues[2]!,
      relative_position_n: requiredValues[3]!,
      relative_velocity_r: requiredValues[4]!,
      relative_velocity_t: requiredValues[5]!,
      relative_velocity_n: requiredValues[6]!,
      time_to_tca: requiredValues[7]!,
      t_sigma_r: optionalSigma(selectedEvent, 't_sigma_r'),
      t_sigma_t: optionalSigma(selectedEvent, 't_sigma_t'),
      t_sigma_n: optionalSigma(selectedEvent, 't_sigma_n'),
      c_sigma_r: optionalSigma(selectedEvent, 'c_sigma_r'),
      c_sigma_t: optionalSigma(selectedEvent, 'c_sigma_t'),
      c_sigma_n: optionalSigma(selectedEvent, 'c_sigma_n'),
    };
  }, [selectedEvent]);

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="flex items-center gap-2 text-2xl font-bold tracking-tight text-slate-100">
            <Globe className="h-6 w-6 text-cyan-400" />
            3D / 4D Earth Mission Control
          </h1>
          <p className="text-sm text-slate-400">
            Real geographic Earth, source-labelled satellite propagation, and historical RTN analysis.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <div className="inline-flex rounded-lg border border-slate-700 bg-slate-900/90 p-0.5 text-xs">
            <button
              type="button"
              onClick={() => setViewMode('earth3d')}
              className={`rounded-md px-2.5 py-1.5 font-medium transition ${
                viewMode === 'earth3d'
                  ? 'bg-cyan-500/20 text-cyan-200'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              3D Earth Explorer
            </button>
            <button
              type="button"
              onClick={() => setViewMode('rtn4d')}
              className={`rounded-md px-2.5 py-1.5 font-medium transition ${
                viewMode === 'rtn4d'
                  ? 'bg-sky-500/20 text-sky-200'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              4D RTN Conjunction Viewer
            </button>
          </div>

          {viewMode === 'rtn4d' && (
            <select
              value={selectedEventId ? String(selectedEventId) : ''}
              onChange={(event) => setSelectedEventId(event.target.value)}
              className="rounded-lg border border-slate-700 bg-slate-900/90 px-3 py-2 text-sm text-slate-100 focus:border-cyan-400 focus:outline-none"
            >
              {events.length === 0 && <option value="">No events available</option>}
              {events.map((event) => (
                <option key={String(event.event_id)} value={String(event.event_id)}>
                  Event #{String(event.event_id)}
                </option>
              ))}
            </select>
          )}
        </div>
      </div>

      {eventError && viewMode === 'rtn4d' && (
        <GlassPanel className="border-rose-500/40 bg-rose-950/20 p-3 text-sm text-rose-300">
          <div className="flex items-center gap-2">
            <AlertTriangle className="h-4 w-4" />
            <span>{eventError}</span>
          </div>
        </GlassPanel>
      )}

      <Suspense
        fallback={
          <GlassPanel className="flex min-h-[420px] items-center justify-center p-8 text-sm text-slate-400">
            Loading 3D mission module…
          </GlassPanel>
        }
      >
        {viewMode === 'earth3d' ? (
          <MissionControl lowPerformance={lowPerfMode} />
        ) : cdmData ? (
          <Viewer4D
            data={cdmData}
            eventId={selectedEvent ? String(selectedEvent.event_id) : undefined}
          />
        ) : (
          <GlassPanel className="flex min-h-[420px] flex-col items-center justify-center gap-3 p-8 text-center">
            <StatusBadge variant="warning" label="Historical RTN data unavailable" />
            <p className="max-w-xl text-sm text-slate-400">
              This view requires measured relative position, relative velocity, miss distance, and time-to-TCA
              fields. Missing values are not replaced with sample geometry.
            </p>
            {!selectedEvent && events.length === 0 && (
              <p className="text-xs text-slate-500">No conjunction event is available from the dataset.</p>
            )}
          </GlassPanel>
        )}
      </Suspense>
    </div>
  );
};
