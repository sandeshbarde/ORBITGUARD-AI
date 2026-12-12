import React, { useCallback, useRef } from 'react';
import * as THREE from 'three';
import { Canvas } from '@react-three/fiber';
import { OrbitControls, Stars } from '@react-three/drei';
import type { OrbitControls as OrbitControlsImpl } from 'three-stdlib';
import { RotateCcw } from 'lucide-react';
import { Earth } from './Earth';
import { Atmosphere } from './Atmosphere';
import { Satellite } from './Satellite';
import { OrbitPath } from './OrbitPath';
import { UncertaintyEllipsoid } from './UncertaintyEllipsoid';

export interface SceneProps {
  /** Trajectory points for Object A in scene coordinates */
  pointsA?: [number, number, number][];
  /** Trajectory points for Object B in scene coordinates */
  pointsB?: [number, number, number][];
  /** Current position of Object A */
  currentPosA?: [number, number, number];
  /** Current position of Object B */
  currentPosB?: [number, number, number];
  /** TCA position of Object A */
  tcaPointA?: [number, number, number];
  /** TCA position of Object B */
  tcaPointB?: [number, number, number];
  /** Miss distance in km at TCA */
  missDistanceKm?: number | null;
  /** 3x3 position covariance matrix for Object A (null/undefined if unavailable) */
  covarianceA?: number[][] | null;
  /** 3x3 position covariance matrix for Object B (null/undefined if unavailable) */
  covarianceB?: number[][] | null;
  /** Labels for Object A and B */
  labelA?: string;
  labelB?: string;
  /** Currently selected satellite */
  selectedObject?: 'A' | 'B' | null;
  /** Callback when a satellite is clicked */
  onSelectObject?: (obj: 'A' | 'B' | null) => void;
  /** Visual toggles */
  showGrid?: boolean;
  showEquatorialPlane?: boolean;
  showAxes?: boolean;
  showAtmosphere?: boolean;
  showClouds?: boolean;
  showUncertainty?: boolean;
  showLabels?: boolean;
  showRelativeVector?: boolean;
  showMissDistance?: boolean;
  /** Low-performance graphics mode for 8 GB RAM Windows 11 CPU-first execution */
  lowPerf?: boolean;
  /** Optional className for container */
  className?: string;
}

const DEFAULT_CAMERA_POS: [number, number, number] = [2.6, 1.6, 2.8];

export const Scene: React.FC<SceneProps> = ({
  pointsA = [],
  pointsB = [],
  currentPosA = [1.35, 0.25, 0],
  currentPosB = [-1.25, -0.3, 0.45],
  tcaPointA,
  tcaPointB,
  missDistanceKm,
  covarianceA = null,
  covarianceB = null,
  labelA = 'Object A (Target)',
  labelB = 'Object B (Chaser)',
  selectedObject = null,
  onSelectObject,
  showGrid = true,
  showEquatorialPlane = true,
  showAxes = true,
  showAtmosphere = true,
  showClouds = true,
  showUncertainty = true,
  showLabels = true,
  showRelativeVector = true,
  showMissDistance = true,
  lowPerf = false,
  className = '',
}) => {
  const controlsRef = useRef<OrbitControlsImpl>(null);

  const handleResetCamera = useCallback(() => {
    if (controlsRef.current) {
      controlsRef.current.object.position.set(...DEFAULT_CAMERA_POS);
      controlsRef.current.target.set(0, 0, 0);
      controlsRef.current.update();
    }
  }, []);

  return (
    <div className={`relative w-full h-full min-h-[420px] bg-[#050914] rounded-xl overflow-hidden ${className}`}>
      {/* Camera Reset Button */}
      <button
        type="button"
        onClick={handleResetCamera}
        className="absolute top-3 right-3 z-10 flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-[#0B1424]/85 hover:bg-[#3478F6]/25 border border-[#3478F6]/30 text-xs font-medium text-slate-200 backdrop-blur-md transition-colors"
        title="Reset Camera View"
      >
        <RotateCcw className="w-3.5 h-3.5 text-[#00D9FF]" />
        Reset View
      </button>

      <Canvas
        dpr={lowPerf ? [1, 1] : [1, 1.5]}
        camera={{ position: DEFAULT_CAMERA_POS, fov: 45, near: 0.1, far: 100 }}
        gl={{
          antialias: !lowPerf,
          powerPreference: lowPerf ? 'low-power' : 'default',
          toneMapping: THREE.ACESFilmicToneMapping,
          toneMappingExposure: 1.05,
        }}
        onPointerMissed={() => onSelectObject?.(null)}
      >
        <color attach="background" args={['#050914']} />

        {/* Lighting */}
        <ambientLight intensity={0.45} />
        <directionalLight position={[5, 3, 4]} intensity={1.35} color="#ffffff" />
        <directionalLight position={[-4, -2, -3]} intensity={0.25} color="#3478F6" />

        {/* Starfield */}
        <Stars
          radius={40}
          depth={25}
          count={lowPerf ? 600 : 1800}
          factor={2.5}
          saturation={0.2}
          fade={!lowPerf}
          speed={0}
        />

        {/* Earth & Reference Frame */}
        <Earth
          radius={1.0}
          showGrid={showGrid}
          showEquatorialPlane={showEquatorialPlane}
          showAxes={showAxes}
          lowPerf={lowPerf}
        />

        {/* Atmosphere & Clouds */}
        {showAtmosphere && (
          <Atmosphere earthRadius={1.0} showClouds={showClouds} lowPerf={lowPerf} />
        )}

        {/* Orbital Trajectories & Miss-Distance */}
        <OrbitPath
          pointsA={pointsA}
          pointsB={pointsB}
          currentPosA={currentPosA}
          currentPosB={currentPosB}
          tcaPointA={tcaPointA}
          tcaPointB={tcaPointB}
          missDistanceKm={missDistanceKm}
          showRelativeVector={showRelativeVector}
          showMissDistance={showMissDistance}
        />

        {/* Satellites */}
        <Satellite
          position={currentPosA}
          role="A"
          label={labelA}
          selected={selectedObject === 'A'}
          showLabel={showLabels}
          onSelect={() => onSelectObject?.('A')}
        />

        <Satellite
          position={currentPosB}
          role="B"
          label={labelB}
          selected={selectedObject === 'B'}
          showLabel={showLabels}
          onSelect={() => onSelectObject?.('B')}
        />

        {/* 3D Uncertainty Ellipsoids (only rendered when valid covariance data exists) */}
        {showUncertainty && (
          <>
            <UncertaintyEllipsoid
              position={currentPosA}
              covariance={covarianceA}
              color="#00D9FF"
              lowPerf={lowPerf}
            />
            <UncertaintyEllipsoid
              position={currentPosB}
              covariance={covarianceB}
              color="#FF4D64"
              lowPerf={lowPerf}
            />
          </>
        )}

        <OrbitControls
          ref={controlsRef}
          enableDamping
          dampingFactor={0.08}
          minDistance={1.4}
          maxDistance={12}
        />
      </Canvas>
    </div>
  );
};

export default Scene;
