import React from 'react';
import { Line, Html } from '@react-three/drei';

export interface OrbitPathProps {
  /** Trajectory points for Object A in scene coordinates */
  pointsA: [number, number, number][];
  /** Trajectory points for Object B in scene coordinates */
  pointsB: [number, number, number][];
  /** Current position of Object A */
  currentPosA?: [number, number, number];
  /** Current position of Object B */
  currentPosB?: [number, number, number];
  /** Position of Object A at Time of Closest Approach (TCA) */
  tcaPointA?: [number, number, number];
  /** Position of Object B at Time of Closest Approach (TCA) */
  tcaPointB?: [number, number, number];
  /** Miss distance in km (for display label) */
  missDistanceKm?: number | null;
  /** Show relative position vector between current positions */
  showRelativeVector?: boolean;
  /** Show miss-distance line at TCA */
  showMissDistance?: boolean;
  /** Show TCA closest approach markers */
  showTcaMarkers?: boolean;
}

export const OrbitPath: React.FC<OrbitPathProps> = ({
  pointsA,
  pointsB,
  currentPosA,
  currentPosB,
  tcaPointA,
  tcaPointB,
  missDistanceKm,
  showRelativeVector = true,
  showMissDistance = true,
  showTcaMarkers = true,
}) => {
  const tcaMidpoint: [number, number, number] | null =
    tcaPointA && tcaPointB
      ? [
          (tcaPointA[0] + tcaPointB[0]) / 2,
          (tcaPointA[1] + tcaPointB[1]) / 2,
          (tcaPointA[2] + tcaPointB[2]) / 2,
        ]
      : null;

  return (
    <group>
      {/* Object A Orbital Trajectory (Cyan) */}
      {pointsA.length >= 2 && (
        <Line
          points={pointsA}
          color="#00D9FF"
          lineWidth={1.5}
          transparent
          opacity={0.75}
        />
      )}

      {/* Object B Orbital Trajectory (Amber/Red) */}
      {pointsB.length >= 2 && (
        <Line
          points={pointsB}
          color="#FFB547"
          lineWidth={1.5}
          transparent
          opacity={0.75}
        />
      )}

      {/* Relative Position Vector (Current A -> B) */}
      {showRelativeVector && currentPosA && currentPosB && (
        <Line
          points={[currentPosA, currentPosB]}
          color="#9865FF"
          lineWidth={1.4}
          dashed
          dashSize={0.04}
          gapSize={0.03}
          transparent
          opacity={0.8}
        />
      )}

      {/* Miss-Distance Line at TCA */}
      {showMissDistance && tcaPointA && tcaPointB && (
        <group>
          <Line
            points={[tcaPointA, tcaPointB]}
            color="#FF4D64"
            lineWidth={2.0}
            transparent
            opacity={0.95}
          />
          {tcaMidpoint && missDistanceKm != null && Number.isFinite(missDistanceKm) && (
            <Html position={tcaMidpoint} center distanceFactor={8} style={{ pointerEvents: 'none' }}>
              <div className="px-1.5 py-0.5 rounded text-[10px] font-mono whitespace-nowrap bg-[#050914]/85 border border-[#FF4D64]/70 text-[#FF4D64]">
                TCA Miss: {missDistanceKm.toFixed(2)} km
              </div>
            </Html>
          )}
        </group>
      )}

      {/* Closest Approach Markers */}
      {showTcaMarkers && tcaPointA && (
        <mesh position={tcaPointA}>
          <sphereGeometry args={[0.022, 16, 16]} />
          <meshBasicMaterial color="#00D9FF" />
        </mesh>
      )}

      {showTcaMarkers && tcaPointB && (
        <mesh position={tcaPointB}>
          <sphereGeometry args={[0.022, 16, 16]} />
          <meshBasicMaterial color="#FF4D64" />
        </mesh>
      )}
    </group>
  );
};

export default OrbitPath;
