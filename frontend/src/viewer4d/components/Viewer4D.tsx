import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Canvas, useFrame, useThree } from '@react-three/fiber';
import { Html, Line, OrbitControls, Stars } from '@react-three/drei';
import * as THREE from 'three';
import { EffectComposer } from 'three/examples/jsm/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/examples/jsm/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/examples/jsm/postprocessing/UnrealBloomPass.js';
import type { OrbitControls as OrbitControlsImpl } from 'three-stdlib';
import { Eye, Sparkles } from 'lucide-react';
import { buildFrame, SECONDS_PER_DAY } from '../buildFrame';
import type { CdmFrameInput, FrameState, Vec3 } from '../types';
import { DataSourceBanner, DataSourceFooter } from './DataSourceBanner';
import { EllipsoidLayer } from './EllipsoidLayer';
import { HudCards, formatDistance } from './HudCards';
import { TimeScrubber, type ViewerPlaybackSpeed } from './TimeScrubber';
import { TrailLayer } from './TrailLayer';
import { recordRenderFrame } from '../../services/renderMetrics';

export interface Viewer4DProps {
  data: CdmFrameInput;
  eventId?: string;
  isSynthetic?: boolean;
  windowSec?: number;
}

const DEFAULT_CAMERA_POS: [number, number, number] = [14, 10, 14];
const STEP_SEC = 1.0;

/**
 * Bloom post-processing using Three.js EffectComposer + UnrealBloomPass (threshold = 0.8).
 */
const BloomEffect: React.FC<{ enabled: boolean }> = ({ enabled }) => {
  const { gl, scene, camera, size } = useThree();
  const composerRef = useRef<EffectComposer | null>(null);

  useEffect(() => {
    if (!enabled) {
      composerRef.current?.dispose();
      composerRef.current = null;
      return;
    }

    const composer = new EffectComposer(gl);
    const renderPass = new RenderPass(scene, camera);
    const bloomPass = new UnrealBloomPass(
      new THREE.Vector2(size.width, size.height),
      0.55, // strength
      0.4,  // radius
      0.8,  // threshold ~0.8
    );
    composer.addPass(renderPass);
    composer.addPass(bloomPass);
    composerRef.current = composer;

    return () => {
      composer.dispose();
      composerRef.current = null;
    };
  }, [enabled, gl, scene, camera]);

  useEffect(() => {
    if (composerRef.current) {
      composerRef.current.setSize(size.width, size.height);
    }
  }, [size.width, size.height]);

  useFrame(() => {
    recordRenderFrame('4D RTN');
    if (enabled && composerRef.current) {
      composerRef.current.render();
    } else {
      gl.render(scene, camera);
    }
  }, 1);

  return null;
};

interface ObjectDotsProps {
  targetPos: Vec3;
  chaserPos: Vec3;
  sceneScale: number;
  targetColor: string;
  chaserColor: string;
}

/**
 * Renders Target and Chaser object dots using a single InstancedMesh.
 */
const ObjectDots: React.FC<ObjectDotsProps> = ({
  targetPos,
  chaserPos,
  sceneScale,
  targetColor,
  chaserColor,
}) => {
  const meshRef = useRef<THREE.InstancedMesh>(null);
  const dummy = useMemo(() => new THREE.Object3D(), []);

  useEffect(() => {
    const mesh = meshRef.current;
    if (!mesh) return;

    dummy.position.set(
      targetPos[0] * sceneScale,
      targetPos[1] * sceneScale,
      targetPos[2] * sceneScale,
    );
    dummy.scale.setScalar(1);
    dummy.updateMatrix();
    mesh.setMatrixAt(0, dummy.matrix);
    mesh.setColorAt(0, new THREE.Color(targetColor));

    dummy.position.set(
      chaserPos[0] * sceneScale,
      chaserPos[1] * sceneScale,
      chaserPos[2] * sceneScale,
    );
    dummy.scale.setScalar(1);
    dummy.updateMatrix();
    mesh.setMatrixAt(1, dummy.matrix);
    mesh.setColorAt(1, new THREE.Color(chaserColor));

    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
  }, [targetPos, chaserPos, sceneScale, targetColor, chaserColor, dummy]);

  return (
    <instancedMesh ref={meshRef} args={[undefined, undefined, 2]}>
      <sphereGeometry args={[0.32, 20, 16]} />
      <meshBasicMaterial toneMapped={false} />
    </instancedMesh>
  );
};

interface RtnSceneProps {
  frame: FrameState;
  tcaChaserPos: Vec3;
  sceneScale: number;
  trueScale: boolean;
  amplification: number;
  colorBlindSafe: boolean;
  reducedMotion: boolean;
  resetKey: string | number;
  controlsRef: React.RefObject<OrbitControlsImpl>;
}

const RtnScene: React.FC<RtnSceneProps> = ({
  frame,
  tcaChaserPos,
  sceneScale,
  trueScale,
  amplification,
  colorBlindSafe,
  reducedMotion,
  resetKey,
  controlsRef,
}) => {
  const targetColor = colorBlindSafe ? '#0072B2' : '#34D399';
  const chaserColor = colorBlindSafe ? '#E69F00' : '#F43F5E';
  const tcaMarkerColor = colorBlindSafe ? '#CC79A7' : '#FBBF24';

  const targetScenePos: [number, number, number] = [
    frame.targetPos[0] * sceneScale,
    frame.targetPos[1] * sceneScale,
    frame.targetPos[2] * sceneScale,
  ];
  const chaserScenePos: [number, number, number] = [
    frame.chaserPos[0] * sceneScale,
    frame.chaserPos[1] * sceneScale,
    frame.chaserPos[2] * sceneScale,
  ];
  const midpointScenePos: [number, number, number] = [
    (targetScenePos[0] + chaserScenePos[0]) * 0.5,
    (targetScenePos[1] + chaserScenePos[1]) * 0.5,
    (targetScenePos[2] + chaserScenePos[2]) * 0.5,
  ];
  const tcaScenePos: [number, number, number] = [
    tcaChaserPos[0] * sceneScale,
    tcaChaserPos[1] * sceneScale,
    tcaChaserPos[2] * sceneScale,
  ];

  return (
    <>
      <color attach="background" args={['#02040A']} />
      <fog attach="fog" args={['#02040A', 35, 110]} />

      {!reducedMotion && (
        <Stars radius={65} depth={35} count={1800} factor={2.5} saturation={0} fade speed={0.4} />
      )}

      {/* Subtle RTN grid floor */}
      <gridHelper args={[40, 20, '#1E293B', '#0B1324']} position={[0, -4, 0]} />

      {/* RTN axis indicators */}
      <axesHelper args={[5]} />

      {/* Instanced object dots (Target at origin, Chaser at r0 + v_rel * dt) */}
      <ObjectDots
        targetPos={frame.targetPos}
        chaserPos={frame.chaserPos}
        sceneScale={sceneScale}
        targetColor={targetColor}
        chaserColor={chaserColor}
      />

      {/* Ring-buffer trail for Chaser */}
      <TrailLayer
        chaserPos={frame.chaserPos}
        sceneScale={sceneScale}
        color={chaserColor}
        resetKey={resetKey}
      />

      {/* Covariance ellipsoids */}
      <EllipsoidLayer
        targetPos={frame.targetPos}
        chaserPos={frame.chaserPos}
        targetSigma={frame.targetSigma}
        chaserSigma={frame.chaserSigma}
        sceneScale={sceneScale}
        trueScale={trueScale}
        amplification={amplification}
        targetColor={targetColor}
        chaserColor={chaserColor}
      />

      {/* Live miss-distance line & instantaneous distance readout */}
      <Line
        points={[targetScenePos, chaserScenePos]}
        color="#38BDF8"
        lineWidth={1.5}
        dashed
        dashSize={0.4}
        gapSize={0.25}
      />
      <Html position={midpointScenePos} center distanceFactor={18}>
        <div className="pointer-events-none whitespace-nowrap rounded border border-sky-500/40 bg-[#02040A]/85 px-1.5 py-0.5 font-mono text-[10px] text-sky-200">
          {formatDistance(frame.distance)}
        </div>
      </Html>

      {/* Closest-approach marker exactly at TCA */}
      <mesh position={tcaScenePos}>
        <octahedronGeometry args={[0.28, 0]} />
        <meshBasicMaterial color={tcaMarkerColor} wireframe toneMapped={false} />
      </mesh>
      {frame.isAtTca && (
        <Html position={tcaScenePos} center distanceFactor={16}>
          <div className="pointer-events-none -mt-6 whitespace-nowrap rounded border border-amber-400/60 bg-amber-500/20 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-amber-200">
            TCA
          </div>
        </Html>
      )}

      <OrbitControls
        ref={controlsRef}
        enableDamping={!reducedMotion}
        dampingFactor={0.07}
        minDistance={3}
        maxDistance={75}
      />

      <BloomEffect enabled={!reducedMotion} />
    </>
  );
};

export const Viewer4D: React.FC<Viewer4DProps> = ({
  data,
  eventId,
  isSynthetic = false,
  windowSec = 60,
}) => {
  const tcaTimeSec = data.time_to_tca * SECONDS_PER_DAY;
  const minTimeSec = tcaTimeSec - windowSec;
  const maxTimeSec = tcaTimeSec + windowSec;

  const [currentTimeSec, setCurrentTimeSec] = useState<number>(minTimeSec);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [speed, setSpeed] = useState<ViewerPlaybackSpeed>(1);
  const [trueScale, setTrueScale] = useState<boolean>(false);
  const [amplification, setAmplification] = useState<number>(25);
  const [colorBlindSafe, setColorBlindSafe] = useState<boolean>(false);
  const [reducedMotion, setReducedMotion] = useState<boolean>(false);

  const controlsRef = useRef<OrbitControlsImpl>(null);
  const containerRef = useRef<HTMLDivElement>(null);

  // Reset timeline when event data changes
  useEffect(() => {
    setCurrentTimeSec(tcaTimeSec - windowSec);
    setIsPlaying(false);
  }, [tcaTimeSec, windowSec, eventId]);

  // Playback loop
  useEffect(() => {
    if (!isPlaying) return;
    const interval = window.setInterval(() => {
      setCurrentTimeSec((prev) => {
        const next = prev + 0.1 * speed;
        if (next >= maxTimeSec) {
          setIsPlaying(false);
          return maxTimeSec;
        }
        return next;
      });
    }, 100);
    return () => window.clearInterval(interval);
  }, [isPlaying, speed, maxTimeSec]);

  const frame = useMemo(() => buildFrame(data, currentTimeSec), [data, currentTimeSec]);
  const tcaFrame = useMemo(() => buildFrame(data, tcaTimeSec), [data, tcaTimeSec]);

  // Scale meters to Three.js world units so the conjunction fits comfortably in view
  const sceneScale = useMemo(() => {
    const refDist = Math.max(data.miss_distance, 100);
    return 6 / refDist;
  }, [data.miss_distance]);

  const handleResetCamera = useCallback(() => {
    if (controlsRef.current) {
      controlsRef.current.object.position.set(...DEFAULT_CAMERA_POS);
      controlsRef.current.target.set(0, 0, 0);
      controlsRef.current.update();
    }
  }, []);

  const handleJumpToTca = useCallback(() => {
    setIsPlaying(false);
    setCurrentTimeSec(tcaTimeSec);
  }, [tcaTimeSec]);

  // Keyboard shortcuts: Space=play/pause, ArrowLeft/Right=step, R=reset camera
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (target && (target.tagName === 'INPUT' || target.tagName === 'SELECT' || target.tagName === 'TEXTAREA')) {
        return;
      }
      if (e.code === 'Space') {
        e.preventDefault();
        setIsPlaying((p) => !p);
      } else if (e.code === 'ArrowLeft') {
        e.preventDefault();
        setIsPlaying(false);
        setCurrentTimeSec((prev) => Math.max(minTimeSec, prev - STEP_SEC));
      } else if (e.code === 'ArrowRight') {
        e.preventDefault();
        setIsPlaying(false);
        setCurrentTimeSec((prev) => Math.min(maxTimeSec, prev + STEP_SEC));
      } else if (e.key === 'r' || e.key === 'R') {
        e.preventDefault();
        handleResetCamera();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [minTimeSec, maxTimeSec, handleResetCamera]);

  return (
    <div
      ref={containerRef}
      className="flex flex-col gap-3 rounded-xl border border-slate-800/80 bg-[#02040A] p-3 text-slate-100"
    >
      <DataSourceBanner isSynthetic={isSynthetic} eventId={eventId} />

      <HudCards
        frame={frame}
        reportedMissDistance={data.miss_distance}
        reportedLog10Pc={data.risk}
        colorBlindSafe={colorBlindSafe}
      />

      {/* 3D RTN Viewport */}
      <div className="relative h-[380px] w-full overflow-hidden rounded-lg border border-slate-800/80 bg-[#02040A] sm:h-[460px]">
        <Canvas
          camera={{ position: DEFAULT_CAMERA_POS, fov: 45, near: 0.1, far: 250 }}
          dpr={[1, 1.5]}
          frameloop={isPlaying ? 'always' : 'demand'}
          gl={{ antialias: false, powerPreference: 'low-power' }}
        >
          <RtnScene
            frame={frame}
            tcaChaserPos={tcaFrame.chaserPos}
            sceneScale={sceneScale}
            trueScale={trueScale}
            amplification={amplification}
            colorBlindSafe={colorBlindSafe}
            reducedMotion={reducedMotion}
            resetKey={eventId ?? 'default'}
            controlsRef={controlsRef}
          />
        </Canvas>
      </div>

      {/* Controls Bar: Ellipsoid Scale & Accessibility */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-slate-800/80 bg-[#050A18]/85 px-3 py-2 text-xs">
        <div className="flex flex-wrap items-center gap-3">
          <label className="inline-flex cursor-pointer items-center gap-1.5 text-slate-200">
            <input
              type="checkbox"
              checked={trueScale}
              onChange={(e) => setTrueScale(e.target.checked)}
              className="rounded border-slate-700 bg-slate-900 accent-sky-400"
            />
            <span>True-scale covariance (1:1)</span>
          </label>

          <label className="flex flex-wrap items-center gap-2 text-slate-300">
            <span>amplified, not true size ({amplification}x)</span>
            <input
              type="range"
              aria-label="Covariance amplification"
              min={1}
              max={200}
              step={1}
              disabled={trueScale}
              value={amplification}
              onChange={(e) => setAmplification(Number(e.target.value))}
              className="h-1.5 w-28 cursor-pointer accent-sky-400 disabled:opacity-40"
            />
          </label>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <button
            type="button"
            onClick={() => setColorBlindSafe((v) => !v)}
            aria-pressed={colorBlindSafe}
            className={`inline-flex items-center gap-1.5 rounded border px-2 py-1 text-xs transition ${
              colorBlindSafe
                ? 'border-sky-400/60 bg-sky-500/20 text-sky-200'
                : 'border-slate-700 bg-slate-900/80 text-slate-300 hover:bg-slate-800'
            }`}
          >
            <Eye className="h-3.5 w-3.5" />
            <span>Colour-blind-safe</span>
          </button>

          <button
            type="button"
            onClick={() => setReducedMotion((v) => !v)}
            aria-pressed={reducedMotion}
            className={`inline-flex items-center gap-1.5 rounded border px-2 py-1 text-xs transition ${
              reducedMotion
                ? 'border-sky-400/60 bg-sky-500/20 text-sky-200'
                : 'border-slate-700 bg-slate-900/80 text-slate-300 hover:bg-slate-800'
            }`}
          >
            <Sparkles className="h-3.5 w-3.5" />
            <span>Reduced motion</span>
          </button>
        </div>
      </div>

      <TimeScrubber
        currentTimeSec={currentTimeSec}
        minTimeSec={minTimeSec}
        maxTimeSec={maxTimeSec}
        tcaTimeSec={tcaTimeSec}
        timeToTcaSec={frame.timeToTcaSec}
        isPlaying={isPlaying}
        speed={speed}
        onTogglePlay={() => setIsPlaying((p) => !p)}
        onSeek={(t) => {
          setIsPlaying(false);
          setCurrentTimeSec(t);
        }}
        onSpeedChange={setSpeed}
        onJumpToTca={handleJumpToTca}
      />

      <DataSourceFooter />
    </div>
  );
};
