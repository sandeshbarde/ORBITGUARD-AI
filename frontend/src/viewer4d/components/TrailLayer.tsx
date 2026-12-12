import React, { useEffect, useMemo, useRef } from 'react';
import * as THREE from 'three';
import type { Vec3 } from '../types';

export const MAX_TRAIL_POINTS = 300;

export interface TrailLayerProps {
  chaserPos: Vec3;
  sceneScale: number;
  color: string;
  resetKey: string | number;
}

export const TrailLayer: React.FC<TrailLayerProps> = ({
  chaserPos,
  sceneScale,
  color,
  resetKey,
}) => {
  const ringRef = useRef<Float32Array>(new Float32Array(MAX_TRAIL_POINTS * 3));
  const countRef = useRef<number>(0);
  const headRef = useRef<number>(0);

  const geometry = useMemo(() => {
    const geom = new THREE.BufferGeometry();
    const positions = new Float32Array(MAX_TRAIL_POINTS * 3);
    geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geom.setDrawRange(0, 0);
    return geom;
  }, []);

  useEffect(() => {
    ringRef.current.fill(0);
    countRef.current = 0;
    headRef.current = 0;
    geometry.setDrawRange(0, 0);
  }, [resetKey, geometry]);

  useEffect(() => {
    const x = chaserPos[0] * sceneScale;
    const y = chaserPos[1] * sceneScale;
    const z = chaserPos[2] * sceneScale;

    const ring = ringRef.current;
    const idx = headRef.current;
    ring[idx * 3] = x;
    ring[idx * 3 + 1] = y;
    ring[idx * 3 + 2] = z;

    headRef.current = (idx + 1) % MAX_TRAIL_POINTS;
    countRef.current = Math.min(MAX_TRAIL_POINTS, countRef.current + 1);

    const posAttr = geometry.getAttribute('position') as THREE.BufferAttribute;
    const out = posAttr.array as Float32Array;
    const count = countRef.current;
    const start = count < MAX_TRAIL_POINTS ? 0 : headRef.current;

    for (let i = 0; i < count; i++) {
      const srcIdx = (start + i) % MAX_TRAIL_POINTS;
      out[i * 3] = ring[srcIdx * 3];
      out[i * 3 + 1] = ring[srcIdx * 3 + 1];
      out[i * 3 + 2] = ring[srcIdx * 3 + 2];
    }

    posAttr.needsUpdate = true;
    geometry.setDrawRange(0, count);
  }, [chaserPos, sceneScale, geometry]);

  const lineObject = useMemo(() => {
    const mat = new THREE.LineBasicMaterial({
      color,
      transparent: true,
      opacity: 0.75,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    return new THREE.Line(geometry, mat);
  }, [geometry, color]);

  return <primitive object={lineObject} />;
};
