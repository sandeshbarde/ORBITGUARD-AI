import { afterEach, describe, expect, it, vi } from 'vitest';
import { getRenderMetric, recordRenderFrame } from './renderMetrics';

afterEach(() => {
  vi.restoreAllMocks();
});

describe('render performance metrics', () => {
  it('reports measured active FPS and distinguishes idle from inactive rendering', () => {
    const performanceNow = vi.spyOn(performance, 'now');
    const dateNow = vi.spyOn(Date, 'now');

    performanceNow.mockReturnValue(0);
    dateNow.mockReturnValue(1000);
    recordRenderFrame('Cesium');

    for (let frame = 1; frame <= 8; frame += 1) {
      performanceNow.mockReturnValue(frame * 125);
      recordRenderFrame('Cesium');
    }

    expect(getRenderMetric()).toMatchObject({
      renderer: 'Cesium',
      framesPerSecond: 9,
      state: 'active',
    });

    performanceNow.mockReturnValue(2501);
    dateNow.mockReturnValue(2501);
    expect(getRenderMetric()).toMatchObject({ framesPerSecond: null, state: 'idle' });

    dateNow.mockReturnValue(12_000);
    expect(getRenderMetric()).toMatchObject({ framesPerSecond: null, state: 'inactive' });
  });
});
