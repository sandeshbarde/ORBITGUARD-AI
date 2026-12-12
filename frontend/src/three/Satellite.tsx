import React, { useRef } from 'react';
import * as THREE from 'three';
import { useFrame } from '@react-three/fiber';
import { Html } from '@react-three/drei';

export interface SatelliteProps {
  /** Position in 3D scene coordinates */
  position: [number, number, number];
  /** Object A (cyan) vs Object B (amber/red) */
  role: 'A' | 'B';
  /** Display label (e.g., "Target (Object A)" or NORAD ID) */
  label?: string;
  /** Whether this satellite is currently selected */
  selected?: boolean;
  /** Show HTML label above satellite */
  showLabel?: boolean;
  /** Callback when satellite is clicked */
  onSelect?: () => void;
  /** Scale multiplier */
  scale?: number;
}

export const Satellite: React.FC<SatelliteProps> = ({
  position,
  role,
  label,
  selected = false,
  showLabel = true,
  onSelect,
  scale = 1,
}) => {
  const ringRef = useRef<THREE.Mesh>(null);
  const accentColor = role === 'A' ? '#00D9FF' : '#FF4D64';
  const secondaryColor = role === 'A' ? '#3478F6' : '#FFB547';
  const displayLabel = label || (role === 'A' ? 'Object A (Target)' : 'Object B (Chaser)');

  useFrame((_, delta) => {
    if (ringRef.current && selected) {
      ringRef.current.rotation.z += delta * 1.2;
    }
  });

  return (
    <group
      position={position}
      scale={0.032 * scale}
      onClick={(e) => {
        e.stopPropagation();
        onSelect?.();
      }}
    >
      {/* Central Satellite Bus */}
      <mesh>
        <boxGeometry args={[1.0, 0.8, 1.2]} />
        <meshStandardMaterial
          color="#cbd5e1"
          metalness={0.75}
          roughness={0.25}
          emissive={accentColor}
          emissiveIntensity={selected ? 0.35 : 0.12}
        />
      </mesh>

      {/* Communications Dish */}
      <mesh position={[0, 0.65, 0]}>
        <cylinderGeometry args={[0.45, 0.12, 0.3, 12]} />
        <meshStandardMaterial color={secondaryColor} metalness={0.6} roughness={0.3} />
      </mesh>

      {/* Left Solar Panel */}
      <mesh position={[-1.85, 0, 0]}>
        <boxGeometry args={[2.2, 0.06, 0.9]} />
        <meshStandardMaterial
          color="#0f294a"
          metalness={0.5}
          roughness={0.2}
          emissive={accentColor}
          emissiveIntensity={0.22}
        />
      </mesh>

      {/* Right Solar Panel */}
      <mesh position={[1.85, 0, 0]}>
        <boxGeometry args={[2.2, 0.06, 0.9]} />
        <meshStandardMaterial
          color="#0f294a"
          metalness={0.5}
          roughness={0.2}
          emissive={accentColor}
          emissiveIntensity={0.22}
        />
      </mesh>

      {/* Solar Panel Strut */}
      <mesh rotation={[0, 0, Math.PI / 2]}>
        <cylinderGeometry args={[0.06, 0.06, 3.6, 8]} />
        <meshStandardMaterial color="#94a3b8" metalness={0.8} roughness={0.3} />
      </mesh>

      {/* Selection Highlight Ring */}
      {selected && (
        <mesh ref={ringRef} rotation={[Math.PI / 2, 0, 0]}>
          <ringGeometry args={[2.6, 2.95, 32]} />
          <meshBasicMaterial
            color={accentColor}
            transparent
            opacity={0.85}
            side={THREE.DoubleSide}
          />
        </mesh>
      )}

      {/* Compact Mission Control Label */}
      {showLabel && (
        <Html
          position={[0, 1.8, 0]}
          center
          distanceFactor={8}
          style={{ pointerEvents: 'none' }}
        >
          <div
            className="px-2 py-0.5 rounded text-[10px] font-mono whitespace-nowrap border backdrop-blur-sm"
            style={{
              backgroundColor: 'rgba(5, 9, 20, 0.82)',
              borderColor: accentColor,
              color: '#e2e8f0',
              boxShadow: `0 0 8px ${accentColor}40`,
            }}
          >
            <span
              className="inline-block w-1.5 h-1.5 rounded-full mr-1.5"
              style={{ backgroundColor: accentColor }}
            />
            {displayLabel}
          </div>
        </Html>
      )}
    </group>
  );
};

export default Satellite;
