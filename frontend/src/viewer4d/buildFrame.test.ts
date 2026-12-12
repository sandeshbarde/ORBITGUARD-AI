import { describe, expect, it } from 'vitest';
import { buildFrame, sanitizeSigma, SECONDS_PER_DAY } from './buildFrame';
import type { CdmFrameInput } from './types';

const sampleCdm: CdmFrameInput = {
  miss_distance: 500,
  relative_position_r: 300,
  relative_position_t: 400,
  relative_position_n: 0,
  relative_velocity_r: 10,
  relative_velocity_t: -20,
  relative_velocity_n: 5,
  t_sigma_r: 12,
  t_sigma_t: 45,
  t_sigma_n: 8,
  c_sigma_r: 25,
  c_sigma_t: 1e6,
  c_sigma_n: 9999999,
  time_to_tca: 2, // 2 days = 172800 s
  risk: -4.2,
};

describe('buildFrame', () => {
  it('places target at origin and chaser at r0 at TCA with distance === |r0|', () => {
    const tTca = sampleCdm.time_to_tca * SECONDS_PER_DAY;
    const frame = buildFrame(sampleCdm, tTca);

    expect(frame.targetPos).toEqual([0, 0, 0]);
    expect(frame.chaserPos).toEqual([300, 400, 0]);
    expect(frame.distance).toBeCloseTo(sampleCdm.miss_distance, 9);
    expect(frame.isAtTca).toBe(true);
    expect(frame.timeToTcaSec).toBe(0);
  });

  it('propagates chaser linearly in RTN using m and m/s units', () => {
    const tTca = sampleCdm.time_to_tca * SECONDS_PER_DAY;
    const dt = 10; // 10 seconds after TCA
    const frame = buildFrame(sampleCdm, tTca + dt);

    expect(frame.chaserPos).toEqual([300 + 10 * 10, 400 - 20 * 10, 0 + 5 * 10]);
    expect(frame.relativeSpeed).toBeCloseTo(Math.hypot(10, -20, 5), 9);
    expect(frame.isAtTca).toBe(false);
    expect(frame.timeToTcaSec).toBe(-10);
  });

  it('masks sentinel sigma values >= 1e6 to null', () => {
    expect(sanitizeSigma(1e6)).toBeNull();
    expect(sanitizeSigma(9999999)).toBeNull();
    expect(sanitizeSigma(999999.9)).toBe(999999.9);
    expect(sanitizeSigma(null)).toBeNull();
    expect(sanitizeSigma(undefined)).toBeNull();

    const tTca = sampleCdm.time_to_tca * SECONDS_PER_DAY;
    const frame = buildFrame(sampleCdm, tTca);
    expect(frame.targetSigma).toEqual([12, 45, 8]);
    expect(frame.chaserSigma).toEqual([25, null, null]);
  });

  it('scales sigmas linearly with |t - t_tca|', () => {
    const tTca = sampleCdm.time_to_tca * SECONDS_PER_DAY;
    // At t = 0, |t - t_tca| == maxHorizonSec == tTca, so factor is (1 + 0.5 * 1) = 1.5
    const frameAtEpoch = buildFrame(sampleCdm, 0, { horizonFactor: 0.5 });

    expect(frameAtEpoch.targetSigma[0]).toBeCloseTo(12 * 1.5, 9);
    expect(frameAtEpoch.targetSigma[1]).toBeCloseTo(45 * 1.5, 9);
    expect(frameAtEpoch.chaserSigma[0]).toBeCloseTo(25 * 1.5, 9);
    expect(frameAtEpoch.chaserSigma[1]).toBeNull();
  });
});
