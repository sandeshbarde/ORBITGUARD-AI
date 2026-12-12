export type Vec3 = [number, number, number];

export type Sigma3 = [number | null, number | null, number | null];

/**
 * Conjunction Data Message (CDM) contract for 4D RTN relative geometry.
 * All positions and 1-sigma uncertainties are in meters (m).
 * All velocities are in meters per second (m/s).
 * `time_to_tca` is in days.
 * `risk` is reported log10(Pc) from the CDM (not a model prediction).
 */
export interface CdmFrameInput {
  miss_distance: number;
  relative_position_r: number;
  relative_position_t: number;
  relative_position_n: number;
  relative_velocity_r: number;
  relative_velocity_t: number;
  relative_velocity_n: number;
  t_sigma_r?: number | null;
  t_sigma_t?: number | null;
  t_sigma_n?: number | null;
  c_sigma_r?: number | null;
  c_sigma_t?: number | null;
  c_sigma_n?: number | null;
  time_to_tca: number;
  risk?: number | null;
}

export interface BuildFrameOptions {
  /** Linear uncertainty growth factor over maxHorizon (default: 0.5). */
  horizonFactor?: number;
  /** Reference horizon in seconds for sigma scaling (default: max(|t_tca|, 86400)). */
  maxHorizonSec?: number;
  /** Tolerance in seconds for `isAtTca` (default: 1e-6). */
  tcaEpsilonSec?: number;
}

export interface FrameState {
  targetPos: Vec3;
  chaserPos: Vec3;
  distance: number;
  relativeSpeed: number;
  targetSigma: Sigma3;
  chaserSigma: Sigma3;
  isAtTca: boolean;
  timeToTcaSec: number;
}
