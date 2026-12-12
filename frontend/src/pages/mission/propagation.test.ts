import { describe, expect, it } from 'vitest';
import { propagateTleToGeodetic } from './propagation';

const line1 = '1 00900U 64063C   26345.21283161  .00000554  00000+0  55211-3 0  9992';
const line2 = '2 00900  90.2246  75.8937 0028118 117.5375 275.4996 13.76793592 95785';

describe('propagateTleToGeodetic', () => {
  it('propagates a TEME TLE state into bounded WGS84 geodetic coordinates', () => {
    const state = propagateTleToGeodetic(
      line1,
      line2,
      new Date('2026-12-11T05:16:28.651Z')
    );

    expect(state.latitude_deg).toBeGreaterThanOrEqual(-90);
    expect(state.latitude_deg).toBeLessThanOrEqual(90);
    expect(state.longitude_deg).toBeGreaterThanOrEqual(-180);
    expect(state.longitude_deg).toBeLessThanOrEqual(180);
    expect(state.altitude_km).toBeGreaterThan(100);
    expect(state.altitude_km).toBeLessThan(2_000);
    expect(Math.hypot(...state.velocity_km_s)).toBeGreaterThan(7);
    expect(Math.hypot(...state.velocity_km_s)).toBeLessThan(9);
  });

  it('rejects invalid simulation times rather than substituting a default epoch', () => {
    expect(() => propagateTleToGeodetic(line1, line2, new Date(Number.NaN))).toThrow(
      'Propagation time must be a valid UTC date.'
    );
  });
});
