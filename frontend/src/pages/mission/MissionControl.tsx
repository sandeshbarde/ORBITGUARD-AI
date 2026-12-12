import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  Clock3,
  Crosshair,
  Database,
  Maximize2,
  Pause,
  Play,
  Radio,
  RefreshCw,
  RotateCcw,
  Search,
  Satellite as SatelliteIcon,
} from 'lucide-react';
import type {
  MissionConjunction,
  MissionDataSource,
  MissionLiveUpdate,
  MissionSatelliteState,
  OrbitCategory,
} from '../../types/mission';
import { api, missionLiveSocketUrl } from '../../services/api';
import { GlassPanel } from '../../components';
import CesiumGlobe, { type GlobeSatellite } from './CesiumGlobe';
import { SatellitePreview } from './SatellitePreview';
import { propagateTleToGeodetic } from './propagation';

type PlaybackSpeed = 1 | 10 | 60 | 100;
type MissionSatellitePosition = MissionSatelliteState &
  GlobeSatellite & {
    velocity_km_s: [number, number, number];
  };
interface PropagationResult {
  position: MissionSatellitePosition | null;
  error?: string;
}

const RANGE_MS = 6 * 60 * 60 * 1000;
const CATALOGUE_RETRY_INTERVAL_MS = 5 * 60 * 1000;
const SPEEDS: PlaybackSpeed[] = [1, 10, 60, 100];
const CATEGORIES: Array<'ALL' | OrbitCategory> = ['ALL', 'LEO', 'MEO', 'GEO', 'OTHER'];

function isMissionLiveUpdate(value: unknown): value is MissionLiveUpdate {
  if (!value || typeof value !== 'object') return false;
  const record = value as Record<string, unknown>;
  return (
    typeof record.timestamp_utc === 'string' &&
    (record.satellite_source_status === 'CACHED' ||
      record.satellite_source_status === 'UNAVAILABLE') &&
    typeof record.dataset_available === 'boolean'
  );
}

function propagateForGlobe(
  satellite: MissionSatelliteState,
  atUtc: Date
): PropagationResult {
  try {
    return {
      position: {
        ...satellite,
        ...propagateTleToGeodetic(satellite.line1, satellite.line2, atUtc),
      },
    };
  } catch (error) {
    return {
      position: null,
      error: error instanceof Error ? error.message : 'Satellite propagation failed.',
    };
  }
}

function localDateTimeValue(value: Date): string {
  const local = new Date(value.getTime() - value.getTimezoneOffset() * 60_000);
  return local.toISOString().slice(0, 16);
}

function formatUtc(value: Date): string {
  return `${value.toISOString().replace('T', ' ').slice(0, 19)} UTC`;
}

function formatEpoch(value: string): string {
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? 'Unknown epoch' : formatUtc(date);
}

function statusClass(status: string): string {
  if (status === 'LIVE' || status === 'PROPAGATED') return 'text-emerald-300';
  if (status === 'HISTORICAL' || status === 'CACHED') return 'text-amber-200';
  return 'text-slate-400';
}

function StatusPill({ status }: { status: string }) {
  return (
    <span
      className={`rounded-full border border-current/20 bg-current/5 px-2 py-0.5 text-[10px] font-semibold tracking-wider ${statusClass(status)}`}
    >
      {status}
    </span>
  );
}

export const MissionControl: React.FC<{ lowPerformance: boolean }> = ({ lowPerformance }) => {
  const [earth, setEarth] = useState<Awaited<ReturnType<typeof api.missionEarth>> | null>(null);
  const [satellites, setSatellites] = useState<MissionSatelliteState[]>([]);
  const [conjunctions, setConjunctions] = useState<MissionConjunction[]>([]);
  const [dataSources, setDataSources] = useState<MissionDataSource[]>([]);
  const [selectedNoradId, setSelectedNoradId] = useState<number | null>(null);
  const [focusNoradId, setFocusNoradId] = useState<number | null>(null);
  const [selectedEventId, setSelectedEventId] = useState<string | null>(null);
  const [category, setCategory] = useState<'ALL' | OrbitCategory>('ALL');
  const [search, setSearch] = useState('');
  const [debouncedSearch, setDebouncedSearch] = useState('');
  const [satelliteError, setSatelliteError] = useState<string | null>(null);
  const [catalogueMessage, setCatalogueMessage] = useState<string | null>(null);
  const [catalogueSource, setCatalogueSource] = useState('CelesTrak GP / active TLE');
  const [eventError, setEventError] = useState<string | null>(null);
  const [earthError, setEarthError] = useState<string | null>(null);
  const [orbitError, setOrbitError] = useState<string | null>(null);
  const [sourceError, setSourceError] = useState<string | null>(null);
  const [sourceStatus, setSourceStatus] = useState<'LIVE' | 'CACHED' | 'UNAVAILABLE'>(
    'UNAVAILABLE'
  );
  const [orbit, setOrbit] = useState<Awaited<ReturnType<typeof api.missionOrbit>> | null>(null);
  const [satelliteCount, setSatelliteCount] = useState(0);
  const [invalidTleCount, setInvalidTleCount] = useState(0);
  const [catalogueRetryToken, setCatalogueRetryToken] = useState(0);
  const [liveConnected, setLiveConnected] = useState(false);
  const [liveReconnectKey, setLiveReconnectKey] = useState(0);
  const [liveReconnectAttempts, setLiveReconnectAttempts] = useState(0);
  const [simulationTime, setSimulationTime] = useState(() => new Date());
  const simulationTimeRef = useRef(simulationTime);
  const [timelineCenter, setTimelineCenter] = useState(() => new Date());
  const [isPlaying, setIsPlaying] = useState(false);
  const [speed, setSpeed] = useState<PlaybackSpeed>(1);

  const setTime = useCallback((value: Date) => {
    simulationTimeRef.current = value;
    setSimulationTime(value);
  }, []);

  useEffect(() => {
    const timer = window.setTimeout(() => setDebouncedSearch(search.trim()), 250);
    return () => window.clearTimeout(timer);
  }, [search]);

  useEffect(() => {
    let active = true;
    const controller = new AbortController();
    api.missionEarth(controller.signal).then((response) => {
      if (active) setEarth(response);
    }).catch((error: unknown) => {
      if (active) setEarthError(error instanceof Error ? error.message : 'Failed to load Earth imagery metadata.');
    });
    api.missionConjunctions({ page: 1, pageSize: 20 }, controller.signal).then((response) => {
      if (!active) return;
      setConjunctions(response.events);
      setEventError(response.message ?? null);
    }).catch((error: unknown) => {
      if (active) setEventError(error instanceof Error ? error.message : 'Failed to load historical conjunction records.');
    });
    api.missionDataSources(controller.signal).then((response) => {
      if (active) setDataSources(response.sources);
    }).catch((error: unknown) => {
      if (active) setSourceError(error instanceof Error ? error.message : 'Failed to load data-source status.');
    });
    api.missionTimeline(controller.signal).then((response) => {
      if (!active) return;
      const current = new Date(response.current_time_utc);
      if (!Number.isNaN(current.getTime())) {
        setTimelineCenter(current);
        setTime(current);
      }
      setSourceStatus(response.source_status);
    }).catch((error: unknown) => {
      if (active) setSatelliteError(error instanceof Error ? error.message : 'Failed to load mission timeline.');
    });
    return () => {
      active = false;
      controller.abort();
    };
  }, [setTime]);

  useEffect(() => {
    let active = true;
    const controller = new AbortController();
    const timer = window.setTimeout(() => {
      api
        .missionSatellites({
          category: category === 'ALL' ? undefined : category,
          search: debouncedSearch || undefined,
          limit: lowPerformance ? 80 : 160,
        }, controller.signal)
        .then((response) => {
          if (!active) return;
          setSatellites(response.satellites);
          setSatelliteCount(response.total_available);
          setInvalidTleCount(response.invalid_tle_count);
          setCatalogueMessage(response.message ?? null);
          setCatalogueSource(response.source);
          setSourceStatus(response.source_status);
          setSatelliteError(null);
          setSelectedNoradId((current) =>
            response.satellites.some((item) => item.norad_id === current)
              ? current
              : response.satellites[0]?.norad_id ?? null
          );
        })
        .catch((error: unknown) => {
          if (!active) return;
          setSatellites([]);
          setCatalogueMessage(null);
          setCatalogueSource('CelesTrak GP unavailable');
          setSourceStatus('UNAVAILABLE');
          setSatelliteError(
            error instanceof Error ? error.message : 'CelesTrak satellite feed unavailable.'
          );
        });
    }, 0);
    return () => {
      active = false;
      controller.abort();
      window.clearTimeout(timer);
    };
  }, [category, debouncedSearch, lowPerformance, catalogueRetryToken]);

  useEffect(() => {
    if (!catalogueMessage && !satelliteError) return;
    const timer = window.setInterval(
      () => setCatalogueRetryToken((current) => current + 1),
      CATALOGUE_RETRY_INTERVAL_MS
    );
    return () => window.clearInterval(timer);
  }, [catalogueMessage, satelliteError]);

  useEffect(() => {
    if (selectedNoradId === null) {
      setOrbit(null);
      return;
    }
    let active = true;
    const controller = new AbortController();
    setOrbitError(null);
    api
      .missionOrbit({
        noradId: selectedNoradId,
        startUtc: timelineCenter,
        durationMinutes: 96,
        sampleCount: 48,
      }, controller.signal)
      .then((response) => {
        if (active) setOrbit(response);
      })
      .catch((error: unknown) => {
        if (!active) return;
        setOrbit(null);
        setOrbitError(error instanceof Error ? error.message : 'Orbit propagation unavailable.');
      });
    return () => {
      active = false;
      controller.abort();
    };
  }, [selectedNoradId, timelineCenter]);

  useEffect(() => {
    let disposed = false;
    let socket: WebSocket | null = null;
    let retryTimer: number | undefined;
    let heartbeatTimer: number | undefined;
    let retryDelayMs = 1000;
    let attempts = 0;

    const clearHeartbeat = () => {
      if (heartbeatTimer !== undefined) window.clearInterval(heartbeatTimer);
      heartbeatTimer = undefined;
    };

    const scheduleReconnect = () => {
      if (disposed || retryTimer !== undefined || attempts >= 8) return;
      const delay = retryDelayMs;
      attempts += 1;
      retryDelayMs = Math.min(retryDelayMs * 2, 30_000);
      setLiveReconnectAttempts(attempts);
      retryTimer = window.setTimeout(() => {
        retryTimer = undefined;
        connect();
      }, delay);
    };

    const connect = () => {
      if (disposed) return;
      try {
        socket = new WebSocket(missionLiveSocketUrl());
      } catch {
        setLiveConnected(false);
        scheduleReconnect();
        return;
      }

      const currentSocket = socket;
      let lastMessageAt = Date.now();
      let lastPongAt = 0;
      let pingSentAt = 0;
      let pingSupported = true;
      currentSocket.onopen = () => {
        attempts = 0;
        retryDelayMs = 1000;
        setLiveReconnectAttempts(0);
        setLiveConnected(true);
        clearHeartbeat();
        lastMessageAt = Date.now();
        heartbeatTimer = window.setInterval(() => {
          if (currentSocket.readyState !== WebSocket.OPEN) return;
          const now = Date.now();
          if (now - lastMessageAt > 45_000) {
            currentSocket.close();
            return;
          }
          if (pingSentAt && now - pingSentAt > 10_000 && lastPongAt < pingSentAt) {
            pingSupported = false;
          }
          if (pingSupported) {
            currentSocket.send(JSON.stringify({ type: 'ping' }));
            pingSentAt = now;
          }
        }, 20_000);
      };
      currentSocket.onclose = () => {
        clearHeartbeat();
        setLiveConnected(false);
        scheduleReconnect();
      };
      currentSocket.onerror = () => currentSocket.close();
      currentSocket.onmessage = (event) => {
        try {
          const value: unknown = JSON.parse(String(event.data));
          if (
            value &&
            typeof value === 'object' &&
            (value as Record<string, unknown>).type === 'pong'
          ) {
            lastPongAt = Date.now();
            lastMessageAt = lastPongAt;
            return;
          }
          if (isMissionLiveUpdate(value)) {
            lastMessageAt = Date.now();
            setSourceStatus(value.satellite_source_status);
          }
        } catch {
          return;
        }
      };
    };

    connect();
    return () => {
      disposed = true;
      if (retryTimer !== undefined) window.clearTimeout(retryTimer);
      clearHeartbeat();
      socket?.close();
    };
  }, [liveReconnectKey]);

  useEffect(() => {
    if (!isPlaying) return;
    const endTime = timelineCenter.getTime() + RANGE_MS / 2;
    const timer = window.setInterval(() => {
      if (document.visibilityState !== 'visible') return;
      const next = new Date(simulationTimeRef.current.getTime() + speed * 500);
      if (next.getTime() >= endTime) {
        const end = new Date(endTime);
        setTime(end);
        setIsPlaying(false);
      } else {
        setTime(next);
      }
    }, 500);
    return () => window.clearInterval(timer);
  }, [isPlaying, speed, timelineCenter, setTime]);

  const propagation = useMemo(
    () => {
      const positions: MissionSatellitePosition[] = [];
      let failures = 0;
      let firstFailure: string | undefined;
      for (const satellite of satellites) {
        const result = propagateForGlobe(satellite, simulationTime);
        if (result.position) positions.push(result.position);
        else {
          failures += 1;
          firstFailure ??= result.error;
        }
      }
      return { positions, failures, firstFailure };
    },
    [satellites, simulationTime]
  );
  const positionedSatellites = propagation.positions;

  const selectedSatellite =
    positionedSatellites.find((item) => item.norad_id === selectedNoradId) ?? null;
  const selectedEvent =
    conjunctions.find((item) => item.event_id === selectedEventId) ?? conjunctions[0] ?? null;
  const sliderValue = Math.max(
    0,
    Math.min(
      1000,
      Math.round(
        ((simulationTime.getTime() - (timelineCenter.getTime() - RANGE_MS / 2)) / RANGE_MS) * 1000
      )
    )
  );
  const totalObjectsInView = positionedSatellites.length;

  const handleDateChange = (value: string) => {
    const date = new Date(value);
    if (Number.isNaN(date.getTime())) return;
    setIsPlaying(false);
    setTimelineCenter(date);
    setTime(date);
  };

  const handleResetToNow = () => {
    const now = new Date();
    setIsPlaying(false);
    setTimelineCenter(now);
    setTime(now);
  };

  const handleFullscreen = () => {
    const viewport = document.getElementById('mission-globe-viewport');
    if (!viewport) return;
    if (document.fullscreenElement) {
      void document.exitFullscreen().catch(() => setEarthError('Could not exit fullscreen mode.'));
      return;
    }
    void viewport.requestFullscreen().catch(() => setEarthError('Fullscreen mode is unavailable.'));
  };

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <div className="flex items-center gap-2 text-xs uppercase tracking-[0.2em] text-cyan-300">
            <Radio className="h-3.5 w-3.5" />
            Orbital operations
          </div>
          <h2 className="mt-1 text-xl font-semibold text-slate-100">Earth Mission Control</h2>
          <p className="mt-1 text-sm text-slate-400">
            WGS84 globe · SGP4-propagated satellite states · UTC simulation
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <span className="inline-flex items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-950/70 px-3 py-2 text-xs text-slate-300">
            <span className={`h-1.5 w-1.5 rounded-full ${liveConnected ? 'bg-emerald-400' : 'bg-amber-400'}`} />
            {liveConnected
              ? 'Live channel connected'
              : liveReconnectAttempts >= 8
                ? 'Live channel offline · retry limit reached'
                : 'Live channel offline'}
          </span>
          {!liveConnected && liveReconnectAttempts >= 8 && (
            <button
              type="button"
              onClick={() => {
                setLiveReconnectAttempts(0);
                setLiveReconnectKey((current) => current + 1);
              }}
              aria-label="Retry live channel connection"
              className="rounded-lg border border-slate-800 bg-slate-950/70 p-2 text-slate-300 transition hover:border-cyan-500/40 hover:text-cyan-200"
            >
              <RefreshCw className="h-4 w-4" />
            </button>
          )}
          <span className="inline-flex items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-950/70 px-3 py-2 font-mono text-xs text-slate-200">
            <Clock3 className="h-3.5 w-3.5 text-cyan-300" />
            {formatUtc(simulationTime)}
          </span>
        </div>
      </div>

      {(earthError || satelliteError) && (
        <div className="flex items-start gap-2 rounded-lg border border-rose-500/30 bg-rose-950/20 px-3 py-2 text-sm text-rose-200">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
          <span>{earthError ?? satelliteError}</span>
        </div>
      )}

      <div className="grid grid-cols-1 gap-3 xl:grid-cols-[260px_minmax(0,1fr)_286px]">
        <GlassPanel className="flex min-h-[420px] flex-col overflow-hidden">
          <div className="border-b border-slate-800/80 p-3">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2 text-sm font-semibold text-slate-100">
                <SatelliteIcon className="h-4 w-4 text-cyan-300" />
                Catalogue
              </div>
              <StatusPill status={sourceStatus} />
            </div>
            <div className="mt-3 flex items-center gap-2 rounded-md border border-slate-700/80 bg-slate-950/70 px-2.5">
              <Search className="h-3.5 w-3.5 text-slate-500" />
              <input
                value={search}
                onChange={(event) => setSearch(event.target.value)}
                placeholder="Name or NORAD ID"
                aria-label="Search satellites"
                className="w-full bg-transparent py-2 text-xs text-slate-200 outline-none placeholder:text-slate-600"
              />
            </div>
            <div className="mt-2 flex flex-wrap gap-1">
              {CATEGORIES.map((item) => (
                <button
                  type="button"
                  key={item}
                  onClick={() => setCategory(item)}
                  className={`rounded-md px-2 py-1 text-[10px] font-semibold transition ${
                    category === item
                      ? 'bg-cyan-400/15 text-cyan-200'
                      : 'bg-slate-900 text-slate-500 hover:text-slate-300'
                  }`}
                >
                  {item}
                </button>
              ))}
            </div>
            <div className="mt-3 flex justify-between text-[10px] uppercase tracking-wider text-slate-500">
              <span>{satelliteCount.toLocaleString()} matching objects</span>
              <span>{totalObjectsInView} rendered</span>
            </div>
            {catalogueMessage && (
              <p className="mt-2 text-[10px] leading-relaxed text-amber-300">{catalogueMessage}</p>
            )}
          </div>
          <div className="min-h-0 flex-1 overflow-y-auto p-2">
            {satellites.length === 0 && !satelliteError && (
              <p className="px-2 py-4 text-xs text-slate-500">Loading CelesTrak GP catalogue…</p>
            )}
            {satellites.map((satellite) => {
              const isSelected = selectedNoradId === satellite.norad_id;
              return (
                <button
                  type="button"
                  key={satellite.norad_id}
                  onClick={() => {
                    setSelectedNoradId(satellite.norad_id);
                    setFocusNoradId(satellite.norad_id);
                  }}
                  className={`mb-1 flex w-full items-center justify-between rounded-md px-2.5 py-2 text-left transition ${
                    isSelected
                      ? 'border border-cyan-400/25 bg-cyan-400/10'
                      : 'border border-transparent hover:bg-slate-800/60'
                  }`}
                >
                  <span className="min-w-0">
                    <span className="block truncate text-xs font-medium text-slate-200">
                      {satellite.name}
                    </span>
                    <span className="mt-0.5 block font-mono text-[10px] text-slate-500">
                      NORAD {satellite.norad_id} · {satellite.category}
                    </span>
                  </span>
                  <span className="ml-2 h-1.5 w-1.5 shrink-0 rounded-full bg-cyan-300" />
                </button>
              );
            })}
            {satelliteError && (
              <p className="px-2 py-3 text-xs text-rose-300">{satelliteError}</p>
            )}
            {invalidTleCount > 0 && (
              <p className="px-2 py-2 text-[10px] text-amber-300">
                {invalidTleCount} malformed feed line(s) excluded.
              </p>
            )}
          </div>
          <div className="border-t border-slate-800/80 px-3 py-2 text-[10px] text-slate-500">
            Source: {catalogueSource}
          </div>
        </GlassPanel>

        <GlassPanel className="min-w-0 p-2">
          <div className="mb-2 flex flex-wrap items-center justify-between gap-2 px-1">
            <div className="flex items-center gap-2 text-xs text-slate-300">
              <span className="h-2 w-2 rounded-full bg-cyan-300" />
              Satellite position · <span className="text-emerald-300">PROPAGATED</span>
              {orbit && <span className="ml-1 text-slate-500">· 96 min orbit</span>}
            </div>
            <button
              type="button"
              onClick={handleFullscreen}
              className="inline-flex items-center gap-1.5 rounded-md border border-slate-700 px-2 py-1 text-[10px] text-slate-400 hover:text-slate-100"
            >
              <Maximize2 className="h-3 w-3" />
              Fullscreen
            </button>
          </div>
          <div id="mission-globe-viewport" className="h-[460px] overflow-hidden rounded-xl xl:h-[570px]">
            <CesiumGlobe
              layers={earth?.layers ?? []}
              satellites={positionedSatellites}
              selectedNoradId={selectedNoradId}
              focusNoradId={focusNoradId}
              orbit={orbit}
              simulationTime={simulationTime}
              lowPerformance={lowPerformance}
              onSelectSatellite={setSelectedNoradId}
            />
          </div>
          {earthError && (
            <p className="mt-2 px-1 text-[10px] text-amber-300">
              NASA imagery metadata unavailable; globe will not claim imagery is loaded.
            </p>
          )}
          {orbitError && <p className="mt-2 px-1 text-[10px] text-amber-300">{orbitError}</p>}
          {propagation.failures > 0 && (
            <p className="mt-2 px-1 text-[10px] text-amber-300">
              {propagation.failures} satellite state(s) hidden; first error:{' '}
              {propagation.firstFailure ?? 'no valid state returned'}.
            </p>
          )}
        </GlassPanel>

        <GlassPanel className="flex flex-col gap-3 p-3">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2 text-sm font-semibold text-slate-100">
              <Crosshair className="h-4 w-4 text-cyan-300" />
              Object details
            </div>
            {selectedSatellite && <StatusPill status="PROPAGATED" />}
          </div>
          {selectedSatellite ? (
            <>
              <SatellitePreview label={selectedSatellite.name} />
              <div>
                <h3 className="truncate text-sm font-semibold text-slate-100">
                  {selectedSatellite.name}
                </h3>
                <p className="mt-1 font-mono text-[10px] text-slate-500">
                  NORAD {selectedSatellite.norad_id} · {selectedSatellite.category}
                </p>
              </div>
              <div className="grid grid-cols-2 gap-2 text-[11px]">
                <div className="rounded-md bg-slate-950/70 p-2">
                  <span className="text-slate-500">Latitude</span>
                  <div className="mt-1 font-mono text-slate-200">
                    {selectedSatellite.latitude_deg.toFixed(3)}°
                  </div>
                </div>
                <div className="rounded-md bg-slate-950/70 p-2">
                  <span className="text-slate-500">Longitude</span>
                  <div className="mt-1 font-mono text-slate-200">
                    {selectedSatellite.longitude_deg.toFixed(3)}°
                  </div>
                </div>
                <div className="rounded-md bg-slate-950/70 p-2">
                  <span className="text-slate-500">Altitude</span>
                  <div className="mt-1 font-mono text-slate-200">
                    {selectedSatellite.altitude_km.toFixed(1)} km
                  </div>
                </div>
                <div className="rounded-md bg-slate-950/70 p-2">
                  <span className="text-slate-500">Period</span>
                  <div className="mt-1 font-mono text-slate-200">
                    {selectedSatellite.period_minutes.toFixed(1)} min
                  </div>
                </div>
              </div>
              <div className="border-t border-slate-800 pt-2 text-[10px] text-slate-400">
                <div className="flex justify-between gap-2">
                  <span>Element epoch</span>
                  <span className="text-right">{formatEpoch(selectedSatellite.epoch_utc)}</span>
                </div>
                <div className="mt-1 flex justify-between gap-2">
                  <span>Velocity (TEME)</span>
                  <span className="text-right font-mono text-slate-200">
                    {Math.hypot(...selectedSatellite.velocity_km_s).toFixed(3)} km/s
                  </span>
                </div>
                <div className="mt-1 flex justify-between gap-2">
                  <span>Position frame</span>
                  <span className="font-mono text-slate-200">TEME → WGS84 view</span>
                </div>
                <div className="mt-1 flex justify-between gap-2">
                  <span>Feed status</span>
                  <span className={statusClass(sourceStatus)}>{sourceStatus}</span>
                </div>
                {selectedSatellite.state && (
                  <div className="mt-1 flex justify-between gap-2">
                    <span>Element age at API fetch</span>
                    <span className="font-mono text-slate-200">
                      {selectedSatellite.state.tle_age_hours.toFixed(1)} h
                    </span>
                  </div>
                )}
              </div>
            </>
          ) : (
            <p className="text-xs text-slate-500">Select a valid satellite record to inspect its propagated state.</p>
          )}
          <div className="mt-auto rounded-md border border-cyan-900/50 bg-cyan-950/20 p-2 text-[10px] leading-relaxed text-slate-400">
            <span className="font-semibold text-cyan-200">SGP4 / TLE</span> positions are propagated
            estimates, not live measurements. TLE age and TEME frame are shown for provenance.
          </div>
        </GlassPanel>
      </div>

      <GlassPanel className="space-y-3 p-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <Clock3 className="h-4 w-4 text-cyan-300" />
            <span className="text-sm font-semibold text-slate-100">4D simulation timeline</span>
            <StatusPill status="PROPAGATED" />
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <label htmlFor="mission-time" className="sr-only">Select simulation date and time</label>
            <input
              id="mission-time"
              type="datetime-local"
              value={localDateTimeValue(simulationTime)}
              onChange={(event) => handleDateChange(event.target.value)}
              className="rounded-md border border-slate-700 bg-slate-950 px-2 py-1.5 font-mono text-[11px] text-slate-300"
            />
            <button
              type="button"
              onClick={handleResetToNow}
              className="inline-flex items-center gap-1 rounded-md border border-slate-700 px-2 py-1.5 text-xs text-slate-300 hover:bg-slate-800"
            >
              <RotateCcw className="h-3 w-3" />
              Now
            </button>
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-3">
          <button
            type="button"
            onClick={() => setIsPlaying((playing) => !playing)}
            className="inline-flex h-8 w-8 items-center justify-center rounded-full bg-cyan-400/15 text-cyan-200 hover:bg-cyan-400/25"
            aria-label={isPlaying ? 'Pause simulation' : 'Play simulation'}
          >
            {isPlaying ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4" />}
          </button>
          <label htmlFor="mission-speed" className="text-[11px] text-slate-500">Speed</label>
          <select
            id="mission-speed"
            value={speed}
            onChange={(event) => setSpeed(Number(event.target.value) as PlaybackSpeed)}
            className="rounded-md border border-slate-700 bg-slate-950 px-2 py-1.5 text-xs text-slate-200"
          >
            {SPEEDS.map((item) => (
              <option key={item} value={item}>{item}x</option>
            ))}
          </select>
          <div className="min-w-[220px] flex-1">
            <input
              type="range"
              min={0}
              max={1000}
              value={sliderValue}
              onChange={(event) => {
                setIsPlaying(false);
                const start = timelineCenter.getTime() - RANGE_MS / 2;
                setTime(new Date(start + (RANGE_MS * Number(event.target.value)) / 1000));
              }}
              aria-label="Scrub simulation timeline"
              className="w-full accent-cyan-400"
            />
            <div className="flex justify-between font-mono text-[9px] text-slate-600">
              <span>{new Date(timelineCenter.getTime() - RANGE_MS / 2).toISOString().slice(0, 16)}Z</span>
              <span>{new Date(timelineCenter.getTime() + RANGE_MS / 2).toISOString().slice(0, 16)}Z</span>
            </div>
          </div>
          <span className="inline-flex items-center gap-1 rounded-md border border-slate-800 px-2 py-1.5 text-[10px] text-slate-400">
            <Database className="h-3 w-3" />
            TLE epoch → propagated
          </span>
        </div>
      </GlassPanel>

      <div className="grid grid-cols-1 gap-3 lg:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
        <GlassPanel className="p-3">
          <div className="flex items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold text-slate-100">Conjunction research records</h3>
              <p className="mt-1 text-[10px] text-slate-500">
                HISTORICAL · not plotted on Earth (no absolute TCA or NORAD IDs in this dataset)
              </p>
            </div>
            <StatusPill status={eventError ? 'UNAVAILABLE' : conjunctions.length ? 'HISTORICAL' : 'UNAVAILABLE'} />
          </div>
          {eventError ? (
            <p className="mt-3 text-xs text-rose-300">{eventError}</p>
          ) : (
            <div className="mt-3 flex gap-2 overflow-x-auto pb-1">
              {conjunctions.map((event) => (
                <button
                  type="button"
                  key={event.event_id}
                  onClick={() => setSelectedEventId(event.event_id)}
                  className={`min-w-[170px] rounded-md border p-2 text-left ${
                    selectedEvent?.event_id === event.event_id
                      ? 'border-amber-400/40 bg-amber-400/10'
                      : 'border-slate-800 bg-slate-950/60 hover:border-slate-700'
                  }`}
                >
                  <span className="block text-xs font-medium text-slate-200">Event #{event.event_id}</span>
                  <span className="mt-1 block text-[10px] text-slate-500">
                    {event.time_to_tca_days === null || event.time_to_tca_days === undefined
                      ? 'TCA offset unavailable'
                      : `${event.time_to_tca_days.toFixed(3)} d to TCA (relative)`}
                  </span>
                  <span className="mt-1 block text-[10px] text-amber-200">
                    Dataset risk score: {event.dataset_risk_score ?? '—'}
                  </span>
                </button>
              ))}
              {conjunctions.length === 0 && (
                <p className="text-xs text-slate-500">No historical event records are available.</p>
              )}
            </div>
          )}
          {selectedEvent && (
            <p className="mt-2 text-[10px] leading-relaxed text-slate-500">
              Selected event #{selectedEvent.event_id}: {selectedEvent.miss_distance_m ?? '—'} m
              {' · '}dataset score only; no collision probability or absolute event time is inferred.
            </p>
          )}
        </GlassPanel>

        <GlassPanel className="p-3">
          <div className="flex items-center gap-2 text-sm font-semibold text-slate-100">
            <Database className="h-4 w-4 text-cyan-300" />
            Data provenance
          </div>
          <div className="mt-3 grid gap-2 sm:grid-cols-2">
            {dataSources.map((source) => (
              <div key={source.name} className="rounded-md border border-slate-800 bg-slate-950/50 p-2">
                <div className="flex items-center justify-between gap-2">
                  <span className="truncate text-[11px] font-medium text-slate-200">{source.name}</span>
                  <StatusPill status={source.status} />
                </div>
                <p className="mt-1 text-[10px] leading-relaxed text-slate-500">{source.description}</p>
              </div>
            ))}
            {dataSources.length === 0 && (
              <p className="text-xs text-slate-500">
                {sourceError ?? 'Data-source metadata has not loaded.'}
              </p>
            )}
          </div>
          <p className="mt-2 text-[10px] text-slate-600">
            NASA GIBS imagery: {earth?.attribution ?? 'attribution not loaded'}.
          </p>
        </GlassPanel>
      </div>
    </div>
  );
};

export default MissionControl;
