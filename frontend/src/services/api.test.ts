import { afterEach, describe, expect, it, vi } from 'vitest';
import { api, clearApiCache } from './api';

afterEach(() => {
  vi.unstubAllGlobals();
  clearApiCache();
});

describe('event request serialization', () => {
  it('sends numeric event IDs as strings to the backend', async () => {
    const fetchMock = vi.fn<typeof fetch>().mockResolvedValue(
      new Response(JSON.stringify({ status: 'ok' }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      })
    );
    vi.stubGlobal('fetch', fetchMock);

    await api.predict({ event_id: 1071 });

    const requestBody = fetchMock.mock.calls[0][1]?.body;
    expect(JSON.parse(String(requestBody))).toEqual({ event_id: '1071' });
  });
});

describe('model management requests', () => {
  it('uses the versioned status and health endpoints', async () => {
    const fetchMock = vi.fn<typeof fetch>().mockImplementation(async () =>
      new Response(JSON.stringify({ status: 'ok', models: [] }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      })
    );
    vi.stubGlobal('fetch', fetchMock);

    await api.modelManagementStatus();
    await api.modelManagementHealth();

    expect(fetchMock.mock.calls.map(([url]) => url)).toEqual([
      '/api/v1/models/status',
      '/api/v1/models/health',
    ]);
  });

  it('sends a selected model ID for load and reload actions', async () => {
    const fetchMock = vi.fn<typeof fetch>().mockImplementation(async () =>
      new Response(JSON.stringify({ status: 'degraded', models: [] }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      })
    );
    vi.stubGlobal('fetch', fetchMock);

    await api.loadModels('collision-risk');
    await api.reloadModels('collision-risk');

    expect(fetchMock.mock.calls.map(([, request]) => [request?.method, request?.body])).toEqual([
      ['POST', JSON.stringify({ model_id: 'collision-risk' })],
      ['POST', JSON.stringify({ model_id: 'collision-risk' })],
    ]);
    expect(fetchMock.mock.calls.map(([url]) => url)).toEqual([
      '/api/v1/models/load',
      '/api/v1/models/reload',
    ]);
  });
});

describe('GET request cache', () => {
  it('deduplicates concurrent requests and reuses a short-lived response', async () => {
    const fetchMock = vi.fn<typeof fetch>().mockResolvedValue(
      new Response(JSON.stringify({ status: 'ok', total_rows: 12 }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      })
    );
    vi.stubGlobal('fetch', fetchMock);

    await Promise.all([api.datasetSummary(), api.datasetSummary()]);
    await api.datasetSummary();

    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(new Headers(fetchMock.mock.calls[0][1]?.headers).get('X-Request-ID')).toBeTruthy();
  });

  it('does not share cancellable requests between callers', async () => {
    const fetchMock = vi.fn<typeof fetch>().mockImplementation(async () =>
      new Response(JSON.stringify({ status: 'ok' }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      })
    );
    vi.stubGlobal('fetch', fetchMock);

    await Promise.all([
      api.missionEarth(new AbortController().signal),
      api.missionEarth(new AbortController().signal),
    ]);

    expect(fetchMock).toHaveBeenCalledTimes(2);
  });
});
