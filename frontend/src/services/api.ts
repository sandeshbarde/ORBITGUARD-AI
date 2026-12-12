import type {
  DatasetSummaryResponse,
  DatasetValidationResponse,
  ConjunctionEvent,
  ExperimentRun,
  EventDetailResponse,
  EventsListResponse,
  ExperimentsResponse,
  HealthResponse,
  ModelInfo,
  ModelHealthResponse,
  ModelManagementStatusResponse,
  PerformanceResponse,
  ModelsResponse,
  OodDetectRequest,
  OodDetectResponse,
  OodStatus,
  OrbitDataResponse,
  PredictRequest,
  PredictResponse,
  ResearchMetricsResponse,
  ScenarioCompareRequest,
  ScenarioCompareResponse,
  UncertaintyRequest,
  UncertaintyResponse,
} from '../types/orbitguard';
import type {
  ConjunctionListResponse,
  EarthResponse,
  MissionDataSourcesResponse,
  MissionOrbitResponse,
  MissionSatelliteState,
  MissionTimelineResponse,
  OrbitCategory,
  SatelliteListResponse,
} from '../types/mission';
import { beginClientRequest, finishClientRequest } from './clientMetrics';

const configuredApiBase = (import.meta.env.VITE_API_BASE_URL ?? '').trim();
const productionApiBase = 'https://orbitguard-backend-kci8.onrender.com';
const API_BASE = (configuredApiBase || (import.meta.env.PROD ? productionApiBase : '')).replace(/\/+$/, '');
const API_TIMEOUT_MS = 30_000;
const MAX_CACHE_ENTRIES = 128;
const responseCache = new Map<string, { expiresAt: number; value: unknown }>();
const inFlightGets = new Map<string, Promise<unknown>>();

function cacheTtlMs(path: string): number {
  const route = path.split('?', 1)[0];
  if (route === '/api/health') return 5_000;
  if (route.startsWith('/api/dataset/')) return 30_000;
  if (route.startsWith('/api/events')) return 5_000;
  if (route === '/api/models') return 5_000;
  if (route === '/api/experiments') return 30_000;
  if (route.startsWith('/api/v1/models/')) return 2_000;
  if (route === '/api/v1/mission/earth') return 300_000;
  if (route.startsWith('/api/v1/mission/satellites')) return 15_000;
  if (route.startsWith('/api/v1/mission/orbits')) return 2_000;
  if (route === '/api/v1/mission/conjunctions') return 10_000;
  if (route === '/api/v1/mission/timeline') return 1_000;
  if (route === '/api/v1/mission/data-sources') return 10_000;
  if (route === '/api/v1/performance') return 2_000;
  return 0;
}

export function clearApiCache(): void {
  responseCache.clear();
  inFlightGets.clear();
}

function createRequestId(): string {
  return (
    globalThis.crypto?.randomUUID?.() ??
    `${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}`
  );
}

interface BackendStatusResponse {
  status?: string;
  message?: string | null;
  available?: boolean;
}

interface BackendEventsResponse extends BackendStatusResponse {
  page?: number;
  page_size?: number;
  total?: number;
  items?: ConjunctionEvent[];
  events?: ConjunctionEvent[];
}

interface BackendEventDetailResponse extends BackendStatusResponse {
  event?: ConjunctionEvent;
  records?: ConjunctionEvent[];
  history?: Array<Record<string, unknown>>;
}

interface BackendPredictionResponse extends BackendStatusResponse {
  model_name?: string | null;
  predicted_log_risk?: number | null;
  predicted_risk?: number | null;
  risk_category?: string | null;
  note?: string | null;
}

interface BackendUncertaintyResponse extends BackendStatusResponse {
  predicted_log_risk?: number | null;
  mean_prediction?: number | null;
  interval_lower?: number | null;
  lower_bound?: number | null;
  interval_upper?: number | null;
  upper_bound?: number | null;
  epistemic_std?: number | null;
  aleatoric_std?: number | null;
  total_std?: number | null;
  confidence_level?: number;
  samples?: number[];
}

interface BackendOodResponse extends BackendStatusResponse {
  ood_status?: OodStatus;
  is_ood?: boolean | null;
  mahalanobis_distance?: number | null;
  ood_score?: number | null;
  isolation_forest_score?: number | null;
  threshold?: number | null;
  note?: string | null;
}

interface BackendModelInfo extends Partial<ModelInfo> {
  format?: string;
}

interface BackendExperiment {
  name?: string;
  summary?: {
    experiment_id?: string;
    experiment_name?: string;
    model_config?: { model_name?: string };
    metrics?: Record<string, unknown>;
    training_date?: string;
  } | null;
}

interface BackendExperimentsResponse extends BackendStatusResponse {
  experiments?: BackendExperiment[];
  runs?: ExperimentRun[];
}

interface BackendOrbitResponse extends BackendStatusResponse {
  event_id?: string | number;
  synthetic_demo?: boolean;
  time_to_tca_hours?: number;
  miss_distance_m?: number;
  relative_speed_mps?: number;
  object_a_orbit?: OrbitDataResponse['object_a_orbit'];
  object_b_orbit?: OrbitDataResponse['object_b_orbit'];
  object_a_pos?: OrbitDataResponse['object_a_pos'];
  object_b_pos?: OrbitDataResponse['object_b_pos'];
  closest_approach_a?: OrbitDataResponse['closest_approach_a'];
  closest_approach_b?: OrbitDataResponse['closest_approach_b'];
  covariance_radii_a?: OrbitDataResponse['covariance_radii_a'];
  covariance_radii_b?: OrbitDataResponse['covariance_radii_b'];
  geometry?: Record<string, unknown>;
}

function isAvailable(response: BackendStatusResponse): boolean {
  return response.available ?? response.status === 'ok';
}

function finiteNumber(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isFinite(value) ? value : undefined;
}

function serializeEventRequest(body: { event_id?: string | number }): string {
  const { event_id, ...fields } = body;
  return JSON.stringify({
    ...fields,
    ...(event_id === undefined ? {} : { event_id: String(event_id) }),
  });
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  if (init?.signal?.aborted) throw new DOMException('The request was aborted.', 'AbortError');
  const url = `${API_BASE}${path}`;
  const method = (init?.method ?? 'GET').toUpperCase();
  const cacheKey = `${method}:${url}`;
  const shareableGet = method === 'GET' && !init?.signal;
  if (method === 'GET') {
    const cached = responseCache.get(cacheKey);
    if (cached && cached.expiresAt > Date.now()) return cached.value as T;
    if (cached) responseCache.delete(cacheKey);
    const inFlight = shareableGet ? inFlightGets.get(cacheKey) : undefined;
    if (inFlight) return inFlight as Promise<T>;
  }

  const request = (async () => {
    const controller = new AbortController();
    const callerSignal = init?.signal;
    const abortFromCaller = () => controller.abort(callerSignal?.reason);
    if (callerSignal?.aborted) abortFromCaller();
    else callerSignal?.addEventListener('abort', abortFromCaller, { once: true });

    const timeout = globalThis.setTimeout(() => controller.abort(), API_TIMEOUT_MS);
    const headers = new Headers(init?.headers);
    headers.set('Accept', 'application/json');
    headers.set('X-Request-ID', createRequestId());
    if (init?.body && !headers.has('Content-Type')) {
      headers.set('Content-Type', 'application/json');
    }

    const startedAt = performance.now();
    const trackedRequest = beginClientRequest(path);
    let responseStatus = 0;
    let responseBytes: number | null = null;
    try {
      const { signal: _signal, ...requestOptions } = init ?? {};
      const response = await fetch(url, {
        ...requestOptions,
        headers,
        signal: controller.signal,
      });
      responseStatus = response.status;
      const contentLength = Number(response.headers.get('Content-Length'));
      responseBytes = Number.isFinite(contentLength) && contentLength >= 0 ? contentLength : null;

      if (!response.ok) {
        const text = await response.text();
        throw new Error(`API ${response.status}: ${text || response.statusText}`);
      }
      const result = (await response.json()) as T;
      finishClientRequest(path, responseStatus, performance.now() - startedAt, responseBytes, trackedRequest);
      return result;
    } catch (error) {
      finishClientRequest(
        path,
        responseStatus,
        performance.now() - startedAt,
        responseBytes,
        trackedRequest,
        Boolean(callerSignal?.aborted)
      );
      if (controller.signal.aborted && !callerSignal?.aborted) {
        throw new Error(`API request timed out after ${API_TIMEOUT_MS} ms: ${path.split('?', 1)[0]}`);
      }
      throw error;
    } finally {
      globalThis.clearTimeout(timeout);
      callerSignal?.removeEventListener('abort', abortFromCaller);
    }
  })();

  if (shareableGet) inFlightGets.set(cacheKey, request);
  try {
    const result = await request;
    if (method === 'GET') {
      const ttl = cacheTtlMs(path);
      if (ttl > 0 && (!shareableGet || inFlightGets.get(cacheKey) === request)) {
        if (responseCache.size >= MAX_CACHE_ENTRIES) {
          const oldestKey = responseCache.keys().next().value;
          if (oldestKey !== undefined) responseCache.delete(oldestKey);
        }
        responseCache.set(cacheKey, { expiresAt: Date.now() + ttl, value: result });
      }
    } else if (path.startsWith('/api/v1/models/')) {
      for (const key of responseCache.keys()) {
        if (key.includes('/api/v1/models/')) responseCache.delete(key);
      }
      for (const key of inFlightGets.keys()) {
        if (key.includes('/api/v1/models/')) inFlightGets.delete(key);
      }
    }
    return result;
  } finally {
    if (shareableGet && inFlightGets.get(cacheKey) === request) {
      inFlightGets.delete(cacheKey);
    }
  }
}

export function missionLiveSocketUrl(): string {
  const base = API_BASE || window.location.origin;
  const websocketBase = base.replace(/^http/, 'ws');
  return `${websocketBase}/api/v1/mission/live`;
}

export const api = {
  health: () => requestJson<HealthResponse>('/api/health'),

  datasetSummary: () => requestJson<DatasetSummaryResponse>('/api/dataset/summary'),

  datasetValidation: () => requestJson<DatasetValidationResponse>('/api/dataset/validation'),

  events: async (params?: {
    page?: number;
    page_size?: number;
    search?: string;
    sort_by?: string;
    sort_dir?: 'asc' | 'desc';
    min_risk?: number;
  }, signal?: AbortSignal) => {
    const qs = new URLSearchParams();
    if (params?.page !== undefined) qs.set('page', String(params.page));
    if (params?.page_size !== undefined) qs.set('page_size', String(params.page_size));
    if (params?.search) qs.set('search', params.search);
    if (params?.sort_by) qs.set('sort_by', params.sort_by);
    if (params?.sort_dir) qs.set('sort_order', params.sort_dir);
    if (params?.min_risk !== undefined) qs.set('min_risk', String(params.min_risk));
    const query = qs.toString();
    const response = await requestJson<BackendEventsResponse>(
      `/api/events${query ? `?${query}` : ''}`,
      { signal }
    );
    return {
      available: isAvailable(response),
      message: response.message ?? undefined,
      events: response.events ?? response.items ?? [],
      total: response.total ?? 0,
      page: response.page ?? params?.page ?? 1,
      page_size: response.page_size ?? params?.page_size ?? 20,
    } satisfies EventsListResponse;
  },

  eventDetail: async (eventId: string | number, signal?: AbortSignal) => {
    const response = await requestJson<BackendEventDetailResponse>(
      `/api/events/${encodeURIComponent(String(eventId))}`,
      { signal }
    );
    const records = response.records ?? [];
    return {
      available: isAvailable(response),
      message: response.message ?? undefined,
      event: response.event ?? records[0],
      history: response.history ?? records.slice(1),
    } satisfies EventDetailResponse;
  },

  predict: async (body: PredictRequest) => {
    const response = await requestJson<BackendPredictionResponse>('/api/predict', {
      method: 'POST',
      body: serializeEventRequest(body),
    });
    const category = response.risk_category?.toLowerCase();
    const riskCategory =
      category === 'critical'
        ? 'CRITICAL'
        : category === 'high'
        ? 'HIGH'
        : category === 'medium' || category === 'moderate'
        ? 'MODERATE'
        : category === 'low'
        ? 'LOW'
        : 'UNKNOWN';
    return {
      available: isAvailable(response),
      message: response.message ?? undefined,
      note: response.note ?? undefined,
      model_name: response.model_name ?? undefined,
      predicted_log_risk:
        finiteNumber(response.predicted_log_risk) ?? finiteNumber(response.predicted_risk),
      risk_category: riskCategory,
    } satisfies PredictResponse;
  },

  uncertainty: async (body: UncertaintyRequest, signal?: AbortSignal) => {
    const response = await requestJson<BackendUncertaintyResponse>('/api/uncertainty', {
      method: 'POST',
      body: serializeEventRequest(body),
      signal,
    });
    const epistemic = finiteNumber(response.epistemic_std);
    const aleatoric = finiteNumber(response.aleatoric_std);
    return {
      available: isAvailable(response),
      message: response.message ?? undefined,
      predicted_log_risk:
        finiteNumber(response.predicted_log_risk) ?? finiteNumber(response.mean_prediction),
      interval_lower: finiteNumber(response.interval_lower) ?? finiteNumber(response.lower_bound),
      interval_upper: finiteNumber(response.interval_upper) ?? finiteNumber(response.upper_bound),
      epistemic_std: epistemic,
      aleatoric_std: aleatoric,
      total_std:
        finiteNumber(response.total_std) ??
        (epistemic !== undefined && aleatoric !== undefined
          ? Math.hypot(epistemic, aleatoric)
          : undefined),
      confidence_level: response.confidence_level,
      samples: response.samples,
    } satisfies UncertaintyResponse;
  },

  oodDetect: async (body: OodDetectRequest) => {
    const response = await requestJson<BackendOodResponse>('/api/ood/detect', {
      method: 'POST',
      body: serializeEventRequest(body),
    });
    const oodStatus =
      response.ood_status ??
      (response.is_ood === true
        ? 'Possible OOD'
        : response.is_ood === false
        ? 'In-distribution'
        : 'Not evaluated');
    return {
      available: isAvailable(response),
      message: response.message ?? undefined,
      note: response.note ?? undefined,
      ood_status: oodStatus,
      mahalanobis_distance: finiteNumber(response.mahalanobis_distance),
      isolation_forest_score: finiteNumber(response.isolation_forest_score),
      threshold: finiteNumber(response.threshold),
      top_drifted_features: [],
    } satisfies OodDetectResponse;
  },

  models: async () => {
    const response = await requestJson<
      BackendStatusResponse & { models?: BackendModelInfo[] }
    >('/api/models');
    const models: ModelInfo[] = (response.models ?? []).map((model) => ({
      ...model,
      name: model.name ?? 'Unnamed model',
      type: model.type ?? model.format,
      available: model.available ?? isAvailable(response),
    }));
    return {
      available: isAvailable(response),
      message: response.message ?? undefined,
      models,
    } satisfies ModelsResponse;
  },

  modelManagementStatus: () =>
    requestJson<ModelManagementStatusResponse>('/api/v1/models/status'),

  modelManagementHealth: () =>
    requestJson<ModelHealthResponse>('/api/v1/models/health'),

  loadModels: (modelId?: string) =>
    requestJson<ModelManagementStatusResponse>('/api/v1/models/load', {
      method: 'POST',
      body: JSON.stringify(modelId ? { model_id: modelId } : {}),
    }),

  reloadModels: (modelId?: string) =>
    requestJson<ModelManagementStatusResponse>('/api/v1/models/reload', {
      method: 'POST',
      body: JSON.stringify(modelId ? { model_id: modelId } : {}),
    }),

  experiments: async () => {
    const response = await requestJson<BackendExperimentsResponse>('/api/experiments');
    const runs: ExperimentRun[] =
      response.runs ??
      (response.experiments ?? []).flatMap((experiment, index) => {
        const summary = experiment.summary;
        if (!summary) return [];
        const metrics = summary.metrics ?? {};
        const metric = (key: string) => finiteNumber(metrics[key]);
        const modelName =
          summary.model_config?.model_name ?? summary.experiment_name ?? experiment.name;
        return [
          {
            run_id: summary.experiment_id ?? experiment.name ?? String(index + 1),
            model_name: modelName ?? 'Unknown experiment',
            experiment_type: summary.experiment_name,
            rmse: metric('rmse'),
            mae: metric('mae'),
            r2: metric('r2'),
            ece: metric('ece'),
            coverage: metric('conformal_coverage') ?? metric('interval_coverage'),
            timestamp: summary.training_date,
            status: 'completed',
          },
        ];
      });
    return {
      available: isAvailable(response),
      message: response.message ?? undefined,
      runs,
    } satisfies ExperimentsResponse;
  },

  orbit: async (eventId: string | number, signal?: AbortSignal) => {
    const response = await requestJson<BackendOrbitResponse>(
      `/api/orbit/${encodeURIComponent(String(eventId))}`,
      { signal }
    );
    const geometry = response.geometry ?? {};
    const hasOrbitVectors = Boolean(response.object_a_orbit || response.object_b_orbit);
    return {
      available: response.available ?? (response.status === 'ok' && hasOrbitVectors),
      synthetic_demo: response.synthetic_demo ?? false,
      message:
        response.message ??
        (!hasOrbitVectors
          ? 'Absolute orbit vectors are not available. Use the 4D RTN viewer for CDM-relative geometry.'
          : undefined),
      event_id: response.event_id ?? eventId,
      time_to_tca_hours: finiteNumber(response.time_to_tca_hours),
      miss_distance_m:
        finiteNumber(response.miss_distance_m) ?? finiteNumber(geometry.miss_distance),
      relative_speed_mps:
        finiteNumber(response.relative_speed_mps) ?? finiteNumber(geometry.relative_speed),
      object_a_orbit: response.object_a_orbit,
      object_b_orbit: response.object_b_orbit,
      object_a_pos: response.object_a_pos,
      object_b_pos: response.object_b_pos,
      closest_approach_a: response.closest_approach_a,
      closest_approach_b: response.closest_approach_b,
      covariance_radii_a: response.covariance_radii_a,
      covariance_radii_b: response.covariance_radii_b,
    } satisfies OrbitDataResponse;
  },

  missionEarth: (signal?: AbortSignal) =>
    requestJson<EarthResponse>('/api/v1/mission/earth', { signal }),

  missionSatellites: (params?: {
    category?: OrbitCategory;
    search?: string;
    limit?: number;
    atUtc?: Date;
  }, signal?: AbortSignal) => {
    const query = new URLSearchParams();
    if (params?.category) query.set('category', params.category);
    if (params?.search) query.set('search', params.search);
    if (params?.limit !== undefined) query.set('limit', String(params.limit));
    if (params?.atUtc) query.set('at_utc', params.atUtc.toISOString());
    const suffix = query.toString();
    return requestJson<SatelliteListResponse>(
      `/api/v1/mission/satellites${suffix ? `?${suffix}` : ''}`,
      { signal }
    );
  },

  missionSatellite: (noradId: number, atUtc?: Date, signal?: AbortSignal) => {
    const query = new URLSearchParams();
    if (atUtc) query.set('at_utc', atUtc.toISOString());
    const suffix = query.toString();
    return requestJson<MissionSatelliteState>(
      `/api/v1/mission/satellites/${noradId}${suffix ? `?${suffix}` : ''}`,
      { signal }
    );
  },

  missionOrbit: (params: {
    noradId: number;
    startUtc?: Date;
    durationMinutes?: number;
    sampleCount?: number;
  }, signal?: AbortSignal) => {
    const query = new URLSearchParams({ norad_id: String(params.noradId) });
    if (params.startUtc) query.set('start_utc', params.startUtc.toISOString());
    if (params.durationMinutes !== undefined) {
      query.set('duration_minutes', String(params.durationMinutes));
    }
    if (params.sampleCount !== undefined) query.set('sample_count', String(params.sampleCount));
    return requestJson<MissionOrbitResponse>(`/api/v1/mission/orbits?${query.toString()}`, { signal });
  },

  missionConjunctions: (params?: { page?: number; pageSize?: number }, signal?: AbortSignal) => {
    const query = new URLSearchParams();
    if (params?.page !== undefined) query.set('page', String(params.page));
    if (params?.pageSize !== undefined) query.set('page_size', String(params.pageSize));
    const suffix = query.toString();
    return requestJson<ConjunctionListResponse>(
      `/api/v1/mission/conjunctions${suffix ? `?${suffix}` : ''}`,
      { signal }
    );
  },

  missionTimeline: (signal?: AbortSignal) =>
    requestJson<MissionTimelineResponse>('/api/v1/mission/timeline', { signal }),

  missionDataSources: (signal?: AbortSignal) =>
    requestJson<MissionDataSourcesResponse>('/api/v1/mission/data-sources', { signal }),

  performance: (signal?: AbortSignal) =>
    requestJson<PerformanceResponse>('/api/v1/performance', { signal }),

  scenariosCompare: (body: ScenarioCompareRequest) =>
    requestJson<ScenarioCompareResponse>('/api/scenarios/compare', {
      method: 'POST',
      body: serializeEventRequest(body),
    }),

  researchMetrics: async () => {
    const experiments = await api.experiments();
    const evaluatedRuns = experiments.runs.filter(
      (run) => run.rmse !== undefined || run.mae !== undefined || run.r2 !== undefined
    );
    const bestRun = evaluatedRuns
      .filter((run) => run.rmse !== undefined)
      .sort((left, right) => (left.rmse ?? Infinity) - (right.rmse ?? Infinity))[0];
    const calibrationRun = experiments.runs.find(
      (run) => run.experiment_type === 'calibration_suite'
    );
    const metrics = {
      rmse: bestRun?.rmse,
      mae: bestRun?.mae,
      r2: bestRun?.r2,
      interval_coverage_90: calibrationRun?.coverage,
    };
    const hasMetrics = Object.values(metrics).some((value) => value !== undefined);
    return {
      available: hasMetrics,
      message: hasMetrics
        ? undefined
        : experiments.message ?? 'No model evaluation results are available.',
      metrics,
      summary_notes: bestRun
        ? [
            `Best recorded baseline: ${bestRun.model_name} (RMSE ${bestRun.rmse?.toFixed(4)}).`,
          ]
        : [],
    } satisfies ResearchMetricsResponse;
  },
};
