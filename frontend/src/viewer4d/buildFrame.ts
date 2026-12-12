import type { BuildFrameOptions, CdmFrameInput, FrameState, Sigma3, Vec3 } from './types';

export const SECONDS_PER_DAY = 86400;
export const SENTINEL_SIGMA_THRESHOLD = 1e6;

/**
 * Masks sentinel placeholder values (>= 1e6 m), non-finite values, or negatives to null.
 */
export function sanitizeSigma(value: number | null | undefined): number | null {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return null;
  }
  if (value >= SENTINEL_SIGMA_THRESHOLD || value < 0) {
    return null;
  }
  return value;
}

function scaleSigma(
  sigma0: number | null,
  absDtSec: number,
  horizonFactor: number,
  maxHorizonSec: number,
): number | null {
  if (sigma0 === null) {
    return null;
  }
  const ratio = maxHorizonSec > 0 ? absDtSec / maxHorizonSec : 0;
  return sigma0 * (1 + horizonFactor * ratio);
}

/**
 * Computes the 4D RTN relative geometry frame at elapsed time `t` (seconds from epoch).
 * Target is fixed at the origin [0, 0, 0].
 * Chaser follows linear relative motion around TCA: r(t) = r0 + v_rel * (t - t_tca).
 * Sigmas scale linearly with |t - t_tca|: sigma(t) = sigma0 * (1 + horizonFactor * |t - t_tca| / maxHorizonSec).
 */
export function buildFrame(
  data: CdmFrameInput,
  t: number,
  options: BuildFrameOptions = {},
): FrameState {
  const tTcaSec = data.time_to_tca * SECONDS_PER_DAY;
  const dt = t - tTcaSec;
  const absDt = Math.abs(dt);

  const horizonFactor = options.horizonFactor ?? 0.5;
  const maxHorizonSec = options.maxHorizonSec ?? Math.max(Math.abs(tTcaSec), SECONDS_PER_DAY);
  const tcaEpsilonSec = options.tcaEpsilonSec ?? 1e-6;

  const targetPos: Vec3 = [0, 0, 0];
  const r0: Vec3 = [
    data.relative_position_r,
    data.relative_position_t,
    data.relative_position_n,
  ];
  const vRel: Vec3 = [
    data.relative_velocity_r,
    data.relative_velocity_t,
    data.relative_velocity_n,
  ];

  const chaserPos: Vec3 = [
    r0[0] + vRel[0] * dt,
    r0[1] + vRel[1] * dt,
    r0[2] + vRel[2] * dt,
  ];

  const distance = Math.hypot(chaserPos[0], chaserPos[1], chaserPos[2]);
  const relativeSpeed = Math.hypot(vRel[0], vRel[1], vRel[2]);

  const targetSigma: Sigma3 = [
    scaleSigma(sanitizeSigma(data.t_sigma_r), absDt, horizonFactor, maxHorizonSec),
    scaleSigma(sanitizeSigma(data.t_sigma_t), absDt, horizonFactor, maxHorizonSec),
    scaleSigma(sanitizeSigma(data.t_sigma_n), absDt, horizonFactor, maxHorizonSec),
  ];

  const chaserSigma: Sigma3 = [
    scaleSigma(sanitizeSigma(data.c_sigma_r), absDt, horizonFactor, maxHorizonSec),
    scaleSigma(sanitizeSigma(data.c_sigma_t), absDt, horizonFactor, maxHorizonSec),
    scaleSigma(sanitizeSigma(data.c_sigma_n), absDt, horizonFactor, maxHorizonSec),
  ];

  return {
    targetPos,
    chaserPos,
    distance,
    relativeSpeed,
    targetSigma,
    chaserSigma,
    isAtTca: absDt <= tcaEpsilonSec,
    timeToTcaSec: tTcaSec - t,
  };
}
