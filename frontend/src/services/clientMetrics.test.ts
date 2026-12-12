import { describe, expect, it } from 'vitest';
import {
  beginClientRequest,
  finishClientRequest,
  getClientPerformanceSnapshot,
} from './clientMetrics';

describe('browser API metrics', () => {
  it('tracks bounded request status and excludes the monitoring request itself', () => {
    const before = getClientPerformanceSnapshot();
    const tracked = beginClientRequest('/api/events?page=1');
    finishClientRequest('/api/events?page=1', 503, 1_000_000, 128, tracked);

    const afterRequest = getClientPerformanceSnapshot();
    expect(afterRequest.sample_count).toBe(before.sample_count + 1);
    expect(afterRequest.failed_request_count).toBe(before.failed_request_count + 1);
    expect(afterRequest.slowest_endpoints[0].route).toBe('/api/events');

    const beforeMonitoringCall = getClientPerformanceSnapshot();
    const monitoringTracked = beginClientRequest('/api/v1/performance');
    finishClientRequest('/api/v1/performance', 200, 1, 100, monitoringTracked);
    expect(getClientPerformanceSnapshot().sample_count).toBe(beforeMonitoringCall.sample_count);
  });
});
