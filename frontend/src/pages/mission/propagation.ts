import {
  degreesLat,
  degreesLong,
  eciToGeodetic,
  gstime,
  propagate,
  twoline2satrec,
} from 'satellite.js';

export interface GeodeticSatelliteState {
  longitude_deg: number;
  latitude_deg: number;
  altitude_km: number;
  velocity_km_s: [number, number, number];
}

export function propagateTleToGeodetic(
  line1: string,
  line2: string,
  atUtc: Date
): GeodeticSatelliteState {
  if (!Number.isFinite(atUtc.getTime())) {
    throw new Error('Propagation time must be a valid UTC date.');
  }
  const propagated = propagate(twoline2satrec(line1, line2), atUtc);
  if (!propagated) {
    throw new Error('SGP4 could not propagate this TLE at the requested UTC time.');
  }
  const geodetic = eciToGeodetic(propagated.position, gstime(atUtc));
  const state = {
    longitude_deg: degreesLong(geodetic.longitude),
    latitude_deg: degreesLat(geodetic.latitude),
    altitude_km: geodetic.height,
    velocity_km_s: [
      propagated.velocity.x,
      propagated.velocity.y,
      propagated.velocity.z,
    ] as [number, number, number],
  };
  if (
    ![
      state.longitude_deg,
      state.latitude_deg,
      state.altitude_km,
      ...state.velocity_km_s,
    ].every(Number.isFinite) ||
    state.altitude_km < 0
  ) {
    throw new Error('SGP4 returned an invalid or below-surface state.');
  }
  return state;
}
