import React, { useEffect, useMemo, useRef } from 'react';
import * as THREE from 'three';
import { useFrame } from '@react-three/fiber';
import { Line } from '@react-three/drei';

export interface EarthProps {
  /** Radius of Earth in scene units (default 1.0 = 6,371 km) */
  radius?: number;
  /** Show geographic latitude/longitude grid */
  showGrid?: boolean;
  /** Show equatorial plane disc/ring */
  showEquatorialPlane?: boolean;
  /** Show ECI reference axes (X, Y, Z) */
  showAxes?: boolean;
  /** Rotate Earth slowly in real-time */
  autoRotate?: boolean;
  /** Low-performance graphics mode for 8 GB RAM CPU-first systems */
  lowPerf?: boolean;
}

/**
 * Generates a procedural equirectangular Earth texture on an HTMLCanvasElement.
 * Avoids external network texture fetches and keeps memory footprint small.
 */
function createProceduralEarthTexture(width: number, height: number): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');

  if (ctx) {
    // Deep ocean gradient
    const oceanGrad = ctx.createLinearGradient(0, 0, 0, height);
    oceanGrad.addColorStop(0, '#0a192f');
    oceanGrad.addColorStop(0.5, '#0b2545');
    oceanGrad.addColorStop(1, '#0a192f');
    ctx.fillStyle = oceanGrad;
    ctx.fillRect(0, 0, width, height);

    // Deterministic pseudo-random landmass patches for realistic silhouette
    let seed = 42;
    const rand = () => {
      seed = (seed * 1664525 + 1013904223) % 4294967296;
      return seed / 4294967296;
    };

    ctx.fillStyle = '#1b4332';
    for (let i = 0; i < 65; i++) {
      const cx = rand() * width;
      const cy = height * 0.15 + rand() * (height * 0.7);
      const rx = (0.03 + rand() * 0.1) * width;
      const ry = (0.04 + rand() * 0.12) * height;
      ctx.beginPath();
      ctx.ellipse(cx, cy, rx, ry, rand() * Math.PI, 0, Math.PI * 2);
      ctx.fill();
    }

    // Subtle highland/desert accents
    ctx.fillStyle = 'rgba(116, 140, 105, 0.35)';
    for (let i = 0; i < 40; i++) {
      const cx = rand() * width;
      const cy = height * 0.2 + rand() * (height * 0.6);
      const rx = (0.02 + rand() * 0.05) * width;
      const ry = (0.02 + rand() * 0.06) * height;
      ctx.beginPath();
      ctx.ellipse(cx, cy, rx, ry, rand() * Math.PI, 0, Math.PI * 2);
      ctx.fill();
    }

    // Polar ice caps
    ctx.fillStyle = 'rgba(210, 230, 245, 0.65)';
    ctx.fillRect(0, 0, width, height * 0.07);
    ctx.fillRect(0, height * 0.93, width, height * 0.07);
  }

  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.wrapS = THREE.RepeatWrapping;
  texture.wrapT = THREE.ClampToEdgeWrapping;
  texture.needsUpdate = true;
  return texture;
}

export const Earth: React.FC<EarthProps> = ({
  radius = 1.0,
  showGrid = true,
  showEquatorialPlane = true,
  showAxes = true,
  autoRotate = false,
  lowPerf = false,
}) => {
  const earthGroupRef = useRef<THREE.Group>(null);

  const segments = lowPerf ? 32 : 64;
  const texWidth = lowPerf ? 512 : 1024;
  const texHeight = lowPerf ? 256 : 512;

  const earthTexture = useMemo(
    () => createProceduralEarthTexture(texWidth, texHeight),
    [texWidth, texHeight]
  );

  useEffect(() => {
    return () => {
      earthTexture.dispose();
    };
  }, [earthTexture]);

  useFrame((_, delta) => {
    if (autoRotate && earthGroupRef.current) {
      earthGroupRef.current.rotation.y += delta * 0.02;
    }
  });

  // Precompute geographic grid lines (latitudes & longitudes)
  const gridLines = useMemo(() => {
    if (!showGrid) return [];
    const lines: [number, number, number][][] = [];
    const r = radius * 1.002;
    const step = lowPerf ? 30 : 15;

    // Latitude circles
    for (let lat = -60; lat <= 60; lat += step) {
      const phi = (90 - lat) * (Math.PI / 180);
      const pts: [number, number, number][] = [];
      for (let lon = 0; lon <= 360; lon += 10) {
        const theta = lon * (Math.PI / 180);
        pts.push([
          r * Math.sin(phi) * Math.cos(theta),
          r * Math.cos(phi),
          r * Math.sin(phi) * Math.sin(theta),
        ]);
      }
      lines.push(pts);
    }

    // Longitude meridians
    for (let lon = 0; lon < 360; lon += step * 2) {
      const theta = lon * (Math.PI / 180);
      const pts: [number, number, number][] = [];
      for (let lat = -90; lat <= 90; lat += 10) {
        const phi = (90 - lat) * (Math.PI / 180);
        pts.push([
          r * Math.sin(phi) * Math.cos(theta),
          r * Math.cos(phi),
          r * Math.sin(phi) * Math.sin(theta),
        ]);
      }
      lines.push(pts);
    }
    return lines;
  }, [radius, showGrid, lowPerf]);

  const axisLen = radius * 1.65;

  return (
    <group ref={earthGroupRef}>
      {/* Main Earth Sphere */}
      <mesh receiveShadow castShadow>
        <sphereGeometry args={[radius, segments, segments]} />
        <meshStandardMaterial
          map={earthTexture}
          roughness={0.85}
          metalness={0.1}
        />
      </mesh>

      {/* Geographic Grid */}
      {showGrid &&
        gridLines.map((pts, idx) => (
          <Line
            key={idx}
            points={pts}
            color="#3478F6"
            transparent
            opacity={0.18}
            lineWidth={0.75}
          />
        ))}

      {/* Equatorial Plane */}
      {showEquatorialPlane && (
        <mesh rotation={[-Math.PI / 2, 0, 0]}>
          <ringGeometry args={[radius * 1.05, radius * 2.2, lowPerf ? 32 : 64]} />
          <meshBasicMaterial
            color="#00D9FF"
            transparent
            opacity={0.06}
            side={THREE.DoubleSide}
            depthWrite={false}
          />
        </mesh>
      )}

      {/* ECI Reference Axes */}
      {showAxes && (
        <group>
          <Line
            points={[[0, 0, 0], [axisLen, 0, 0]]}
            color="#FF4D64"
            lineWidth={1.2}
            transparent
            opacity={0.55}
          />
          <Line
            points={[[0, 0, 0], [0, axisLen, 0]]}
            color="#2CE6A6"
            lineWidth={1.2}
            transparent
            opacity={0.55}
          />
          <Line
            points={[[0, 0, 0], [0, 0, axisLen]]}
            color="#3478F6"
            lineWidth={1.2}
            transparent
            opacity={0.55}
          />
        </group>
      )}
    </group>
  );
};

export default Earth;
