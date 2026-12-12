import React, { useEffect, useMemo, useRef } from 'react';
import * as THREE from 'three';
import { useFrame } from '@react-three/fiber';

export interface AtmosphereProps {
  /** Radius of Earth in scene units (default 1.0) */
  earthRadius?: number;
  /** Show restrained cloud layer */
  showClouds?: boolean;
  /** Low-performance graphics mode */
  lowPerf?: boolean;
}

function createProceduralCloudTexture(width: number, height: number): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');

  if (ctx) {
    ctx.clearRect(0, 0, width, height);
    let seed = 1337;
    const rand = () => {
      seed = (seed * 1664525 + 1013904223) % 4294967296;
      return seed / 4294967296;
    };

    for (let i = 0; i < 90; i++) {
      const cx = rand() * width;
      const cy = height * 0.1 + rand() * (height * 0.8);
      const rx = (0.02 + rand() * 0.08) * width;
      const ry = (0.01 + rand() * 0.03) * height;
      ctx.fillStyle = `rgba(220, 238, 255, ${0.06 + rand() * 0.12})`;
      ctx.beginPath();
      ctx.ellipse(cx, cy, rx, ry, rand() * Math.PI, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  const texture = new THREE.CanvasTexture(canvas);
  texture.wrapS = THREE.RepeatWrapping;
  texture.wrapT = THREE.ClampToEdgeWrapping;
  texture.needsUpdate = true;
  return texture;
}

const ATMOSPHERE_VERTEX_SHADER = `
  varying vec3 vNormal;
  void main() {
    vNormal = normalize(normalMatrix * normal);
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

const ATMOSPHERE_FRAGMENT_SHADER = `
  varying vec3 vNormal;
  void main() {
    float intensity = pow(0.62 - dot(vNormal, vec3(0.0, 0.0, 1.0)), 3.2);
    gl_FragColor = vec4(0.0, 0.85, 1.0, 1.0) * intensity * 0.48;
  }
`;

export const Atmosphere: React.FC<AtmosphereProps> = ({
  earthRadius = 1.0,
  showClouds = true,
  lowPerf = false,
}) => {
  const cloudRef = useRef<THREE.Mesh>(null);
  const segments = lowPerf ? 24 : 48;

  const cloudTexture = useMemo(() => {
    if (!showClouds || lowPerf) return null;
    return createProceduralCloudTexture(512, 256);
  }, [showClouds, lowPerf]);

  useEffect(() => {
    return () => {
      if (cloudTexture) cloudTexture.dispose();
    };
  }, [cloudTexture]);

  useFrame((_, delta) => {
    if (cloudRef.current && !lowPerf) {
      cloudRef.current.rotation.y += delta * 0.008;
    }
  });

  return (
    <group>
      {/* Subtle Atmospheric Scattering Rim Glow */}
      <mesh>
        <sphereGeometry args={[earthRadius * 1.045, segments, segments]} />
        <shaderMaterial
          vertexShader={ATMOSPHERE_VERTEX_SHADER}
          fragmentShader={ATMOSPHERE_FRAGMENT_SHADER}
          blending={THREE.AdditiveBlending}
          side={THREE.BackSide}
          transparent
          depthWrite={false}
        />
      </mesh>

      {/* Restrained Cloud Layer (skipped in lowPerf mode to save fill-rate & memory) */}
      {showClouds && !lowPerf && cloudTexture && (
        <mesh ref={cloudRef}>
          <sphereGeometry args={[earthRadius * 1.014, segments, segments]} />
          <meshStandardMaterial
            map={cloudTexture}
            transparent
            opacity={0.45}
            depthWrite={false}
            roughness={1}
          />
        </mesh>
      )}
    </group>
  );
};

export default Atmosphere;
