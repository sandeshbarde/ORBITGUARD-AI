import React, { useMemo } from 'react';
import * as THREE from 'three';
import type { Sigma3, Vec3 } from '../types';

export interface EllipsoidLayerProps {
  targetPos: Vec3;
  chaserPos: Vec3;
  targetSigma: Sigma3;
  chaserSigma: Sigma3;
  sceneScale: number;
  trueScale: boolean;
  amplification: number;
  targetColor: string;
  chaserColor: string;
}

interface SingleEllipsoidProps {
  position: Vec3;
  sigma: Sigma3;
  sceneScale: number;
  scaleFactor: number;
  color: string;
  renderOrder: number;
}

const SingleEllipsoid: React.FC<SingleEllipsoidProps> = ({
  position,
  sigma,
  sceneScale,
  scaleFactor,
  color,
  renderOrder,
}) => {
  const valid = sigma[0] !== null && sigma[1] !== null && sigma[2] !== null;

  const scaleVec = useMemo<[number, number, number]>(() => {
    if (!valid) return [0, 0, 0];
    return [
      Math.max(1e-4, (sigma[0] as number) * sceneScale * scaleFactor),
      Math.max(1e-4, (sigma[1] as number) * sceneScale * scaleFactor),
      Math.max(1e-4, (sigma[2] as number) * sceneScale * scaleFactor),
    ];
  }, [valid, sigma, sceneScale, scaleFactor]);

  if (!valid) return null;

  return (
    <group
      position={[
        position[0] * sceneScale,
        position[1] * sceneScale,
        position[2] * sceneScale,
      ]}
      scale={scaleVec}
    >
      <mesh renderOrder={renderOrder}>
        <sphereGeometry args={[1, 24, 18]} />
        <meshBasicMaterial
          color={color}
          transparent
          opacity={0.18}
          depthWrite={false}
          side={THREE.DoubleSide}
        />
      </mesh>
      <mesh renderOrder={renderOrder + 1}>
        <sphereGeometry args={[1, 16, 12]} />
        <meshBasicMaterial
          color={color}
          wireframe
          transparent
          opacity={0.35}
          depthWrite={false}
        />
      </mesh>
    </group>
  );
};

export const EllipsoidLayer: React.FC<EllipsoidLayerProps> = ({
  targetPos,
  chaserPos,
  targetSigma,
  chaserSigma,
  sceneScale,
  trueScale,
  amplification,
  targetColor,
  chaserColor,
}) => {
  const scaleFactor = trueScale ? 1 : amplification;

  return (
    <group>
      <SingleEllipsoid
        position={targetPos}
        sigma={targetSigma}
        sceneScale={sceneScale}
        scaleFactor={scaleFactor}
        color={targetColor}
        renderOrder={10}
      />
      <SingleEllipsoid
        position={chaserPos}
        sigma={chaserSigma}
        sceneScale={sceneScale}
        scaleFactor={scaleFactor}
        color={chaserColor}
        renderOrder={12}
      />
    </group>
  );
};
