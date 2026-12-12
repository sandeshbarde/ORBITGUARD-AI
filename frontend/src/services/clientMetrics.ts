import type { EndpointPerformance } from '../types/orbitguard';

interface ClientRequestSample {
  route: string;
  statusCode: number;
  durationMs: number;
  responseBytes: number | null;
}

export interface ClientPerformanceSnapshot {
  sample_count: number;
  failed_request_count: number;
  failure_rate_percent: number | null;
  average_response_ms: number | null;
  average_response_bytes: number | null;
  active_requests: number;
  slowest_endpoints: EndpointPerformance[];
}

const SAMPLE_LIMIT = 256;
const samples: ClientRequestSample[] = [];
let activeRequests = 0;

export function beginClientRequest(path: string): boolean {
  if (path.split('?', 1)[0] === '/api/v1/performance') return false;
  activeRequests += 1;
  return true;
}

export function finishClientRequest(
  path: string,
  statusCode: number,
  durationMs: number,
  responseBytes: number | null,
  tracked: boolean,
  cancelled = false
): void {
  if (!tracked) return;
  activeRequests = Math.max(0, activeRequests - 1);
  if (cancelled) return;
  samples.push({
    route: path.split('?', 1)[0],
    statusCode,
    durationMs,
    responseBytes,
  });
  if (samples.length > SAMPLE_LIMIT) samples.shift();
}

export function getClientPerformanceSnapshot(): ClientPerformanceSnapshot {
  const grouped = new Map<string, ClientRequestSample[]>();
  for (const sample of samples) {
    const routeSamples = grouped.get(sample.route) ?? [];
    routeSamples.push(sample);
    grouped.set(sample.route, routeSamples);
  }

  const slowestEndpoints = Array.from(grouped, ([route, routeSamples]) => {
    const knownSizes = routeSamples
      .map((sample) => sample.responseBytes)
      .filter((size): size is number => size !== null);
    const failures = routeSamples.filter(
      (sample) => sample.statusCode === 0 || sample.statusCode >= 400
    ).length;
    return {
      route,
      request_count: routeSamples.length,
      average_duration_ms: Number(
        (routeSamples.reduce((sum, sample) => sum + sample.durationMs, 0) / routeSamples.length).toFixed(2)
      ),
      max_duration_ms: Number(
        Math.max(...routeSamples.map((sample) => sample.durationMs)).toFixed(2)
      ),
      failure_rate_percent: Number((100 * failures / routeSamples.length).toFixed(2)),
      average_response_bytes: knownSizes.length
        ? Number((knownSizes.reduce((sum, size) => sum + size, 0) / knownSizes.length).toFixed(1))
        : null,
    };
  }).sort((left, right) => right.average_duration_ms - left.average_duration_ms).slice(0, 5);

  const failedRequestCount = samples.filter(
    (sample) => sample.statusCode === 0 || sample.statusCode >= 400
  ).length;
  const knownSizes = samples
    .map((sample) => sample.responseBytes)
    .filter((size): size is number => size !== null);

  return {
    sample_count: samples.length,
    failed_request_count: failedRequestCount,
    failure_rate_percent: samples.length
      ? Number((100 * failedRequestCount / samples.length).toFixed(2))
      : null,
    average_response_ms: samples.length
      ? Number((samples.reduce((sum, sample) => sum + sample.durationMs, 0) / samples.length).toFixed(2))
      : null,
    average_response_bytes: knownSizes.length
      ? Number((knownSizes.reduce((sum, size) => sum + size, 0) / knownSizes.length).toFixed(1))
      : null,
    active_requests: activeRequests,
    slowest_endpoints: slowestEndpoints,
  };
}
