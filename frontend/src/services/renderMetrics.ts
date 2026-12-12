export interface RenderMetric {
  renderer: string;
  framesPerSecond: number | null;
  state: 'active' | 'idle' | 'inactive';
  sampledAt: number;
}

interface RenderWindow {
  startedAt: number;
  frameCount: number;
}

const windows = new Map<string, RenderWindow>();
let latestMetric: RenderMetric | null = null;
let lastRenderer: string | null = null;
let lastFrameAt = 0;

export function recordRenderFrame(renderer: string): void {
  const now = performance.now();
  if (lastRenderer !== renderer) {
    latestMetric = null;
    windows.set(renderer, { startedAt: now, frameCount: 0 });
  }
  lastRenderer = renderer;
  lastFrameAt = now;
  let current = windows.get(renderer) ?? { startedAt: now, frameCount: 0 };
  if (now - current.startedAt > 5000) current = { startedAt: now, frameCount: 0 };
  current.frameCount += 1;

  if (now - current.startedAt >= 1000) {
    const elapsed = now - current.startedAt;
    const active = current.frameCount >= 8;
    latestMetric = {
      renderer,
      framesPerSecond: active ? Math.round((current.frameCount * 1000) / elapsed) : null,
      state: active ? 'active' : 'idle',
      sampledAt: Date.now(),
    };
    current.startedAt = now;
    current.frameCount = 0;
  }

  windows.set(renderer, current);
}

export function getRenderMetric(): RenderMetric | null {
  if (!latestMetric) {
    if (!lastRenderer || performance.now() - lastFrameAt <= 1000) return null;
    return {
      renderer: lastRenderer,
      framesPerSecond: null,
      state: 'idle',
      sampledAt: Date.now(),
    };
  }
  if (lastRenderer === latestMetric.renderer && performance.now() - lastFrameAt > 1000) {
    if (Date.now() - latestMetric.sampledAt > 10_000) {
      return { ...latestMetric, framesPerSecond: null, state: 'inactive' };
    }
    return { ...latestMetric, framesPerSecond: null, state: 'idle' };
  }
  if (Date.now() - latestMetric.sampledAt > 10_000) {
    return { ...latestMetric, framesPerSecond: null, state: 'inactive' };
  }
  return latestMetric;
}
