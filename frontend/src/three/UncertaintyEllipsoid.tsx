import React, { useMemo } from 'react';
import * as THREE from 'three';
import { Line } from '@react-three/drei';

export interface UncertaintyEllipsoidProps {
  /** Center position of the ellipsoid in scene coordinates */
  position: [number, number, number];
  /**
   * 3x3 position covariance matrix in scene-unit^2 (or km^2 * scale^2).
   * If null, undefined, or invalid, nothing is rendered (never fabricated).
   */
  covariance?: number[][] | null;
  /** Sigma multiplier (default 3.0 for 3-sigma ellipsoid) */
  sigmaScale?: number;
  /** Scale factor converting covariance units to scene units (default 1.0) */
  unitScale?: number;
  /** Ellipsoid color */
  color?: string;
  /** Show 3 principal axes */
  showAxes?: boolean;
  /** Low-performance graphics mode */
  lowPerf?: boolean;
}

interface EigenResult {
  radii: [number, number, number];
  quaternion: THREE.Quaternion;
}

/**
 * Computes eigenvalues and eigenvectors of a 3x3 symmetric positive-definite matrix
 * using Jacobi rotations. Returns null if matrix is invalid or non-positive.
 */
function solveSymmetric3x3Eigen(
  cov: number[][],
  sigmaScale: number,
  unitScale: number
): EigenResult | null {
  if (!Array.isArray(cov) || cov.length !== 3) return null;
  for (let i = 0; i < 3; i++) {
    if (!Array.isArray(cov[i]) || cov[i].length !== 3) return null;
    for (let j = 0; j < 3; j++) {
      if (!Number.isFinite(cov[i][j])) return null;
    }
  }

  // Symmetrize
  const A = [
    [cov[0][0], 0.5 * (cov[0][1] + cov[1][0]), 0.5 * (cov[0][2] + cov[2][0])],
    [0.5 * (cov[0][1] + cov[1][0]), cov[1][1], 0.5 * (cov[1][2] + cov[2][1])],
    [0.5 * (cov[0][2] + cov[2][0]), 0.5 * (cov[1][2] + cov[2][1]), cov[2][2]],
  ];

  const V = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ];

  // Jacobi eigenvalue iteration (max 25 sweeps)
  for (let iter = 0; iter < 25; iter++) {
    let p = 0;
    let q = 1;
    let maxVal = Math.abs(A[0][1]);
    if (Math.abs(A[0][2]) > maxVal) {
      maxVal = Math.abs(A[0][2]);
      p = 0;
      q = 2;
    }
    if (Math.abs(A[1][2]) > maxVal) {
      maxVal = Math.abs(A[1][2]);
      p = 1;
      q = 2;
    }
    if (maxVal < 1e-12) break;

    const app = A[p][p];
    const aqq = A[q][q];
    const apq = A[p][q];
    const tau = (aqq - app) / (2 * apq);
    const t = tau >= 0 ? 1 / (tau + Math.sqrt(1 + tau * tau)) : -1 / (-tau + Math.sqrt(1 + tau * tau));
    const c = 1 / Math.sqrt(1 + t * t);
    const s = t * c;

    A[p][p] = app - t * apq;
    A[q][q] = aqq + t * apq;
    A[p][q] = 0;
    A[q][p] = 0;

    for (let r = 0; r < 3; r++) {
      if (r !== p && r !== q) {
        const arp = A[r][p];
        const arq = A[r][q];
        A[r][p] = c * arp - s * arq;
        A[p][r] = A[r][p];
        A[r][q] = s * arp + c * arq;
        A[q][r] = A[r][q];
      }
    }

    for (let r = 0; r < 3; r++) {
      const vrp = V[r][p];
      const vrq = V[r][q];
      V[r][p] = c * vrp - s * vrq;
      V[r][q] = s * vrp + c * vrq;
    }
  }

  const eigvals = [A[0][0], A[1][1], A[2][2]];
  if (eigvals.some((v) => !Number.isFinite(v) || v <= 0)) {
    return null;
  }

  const radii: [number, number, number] = [
    Math.sqrt(eigvals[0]) * sigmaScale * unitScale,
    Math.sqrt(eigvals[1]) * sigmaScale * unitScale,
    Math.sqrt(eigvals[2]) * sigmaScale * unitScale,
  ];

  // Build rotation matrix from eigenvectors
  const rotMat = new THREE.Matrix4().set(
    V[0][0], V[0][1], V[0][2], 0,
    V[1][0], V[1][1], V[1][2], 0,
    V[2][0], V[2][1], V[2][2], 0,
    0, 0, 0, 1
  );
  const quaternion = new THREE.Quaternion().setFromRotationMatrix(rotMat);

  return { radii, quaternion };
}

export const UncertaintyEllipsoid: React.FC<UncertaintyEllipsoidProps> = ({
  position,
  covariance,
  sigmaScale = 3.0,
  unitScale = 1.0,
  color = '#00D9FF',
  showAxes = true,
  lowPerf = false,
}) => {
  const eigen = useMemo(() => {
    if (!covariance) return null;
    return solveSymmetric3x3Eigen(covariance, sigmaScale, unitScale);
  }, [covariance, sigmaScale, unitScale]);

  // Never fabricate an arbitrary ellipsoid when valid covariance data is missing
  if (!eigen) return null;

  const { radii, quaternion } = eigen;
  const segments = lowPerf ? 16 : 28;

  return (
    <group position={position} quaternion={quaternion}>
      {/* Translucent Uncertainty Ellipsoid */}
      <mesh scale={radii}>
        <sphereGeometry args={[1, segments, segments]} />
        <meshBasicMaterial
          color={color}
          transparent
          opacity={0.18}
          wireframe={lowPerf}
          depthWrite={false}
        />
      </mesh>

      {/* Principal Axes */}
      {showAxes && (
        <group>
          <Line
            points={[[-radii[0], 0, 0], [radii[0], 0, 0]]}
            color={color}
            lineWidth={1}
            transparent
            opacity={0.7}
          />
          <Line
            points={[[0, -radii[1], 0], [0, radii[1], 0]]}
            color={color}
            lineWidth={1}
            transparent
            opacity={0.7}
          />
          <Line
            points={[[0, 0, -radii[2]], [0, 0, radii[2]]]}
            color={color}
            lineWidth={1}
            transparent
            opacity={0.7}
          />
        </group>
      )}
    </group>
  );
};

export default UncertaintyEllipsoid;
