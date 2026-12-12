import React from 'react';
import { Canvas } from '@react-three/fiber';
import { OrbitControls } from '@react-three/drei';
import { Satellite } from '../../three/Satellite';

interface SatellitePreviewProps {
  label: string;
}

export const SatellitePreview: React.FC<SatellitePreviewProps> = ({ label }) => (
  <div className="h-32 overflow-hidden rounded-lg border border-slate-800 bg-[#030812]">
    <Canvas
      frameloop="demand"
      dpr={1}
      gl={{ alpha: true, antialias: false, powerPreference: 'low-power' }}
      camera={{ position: [0, 0, 1.15], fov: 42 }}
    >
      <ambientLight intensity={0.75} />
      <pointLight position={[2, 2, 3]} intensity={3} />
      <Satellite
        position={[0, 0, 0]}
        role="A"
        label={label}
        showLabel={false}
        selected
        scale={4.5}
      />
      <OrbitControls enablePan={false} enableZoom={false} />
    </Canvas>
  </div>
);
