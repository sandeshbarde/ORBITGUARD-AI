import React from 'react';
import { Play, Pause, Crosshair } from 'lucide-react';
import { formatTimeToTca } from './HudCards';

export const PLAYBACK_SPEEDS = [0.25, 0.5, 1, 2, 4, 8, 16] as const;
export type ViewerPlaybackSpeed = (typeof PLAYBACK_SPEEDS)[number];

export interface TimeScrubberProps {
  currentTimeSec: number;
  minTimeSec: number;
  maxTimeSec: number;
  tcaTimeSec: number;
  timeToTcaSec: number;
  isPlaying: boolean;
  speed: ViewerPlaybackSpeed;
  onTogglePlay: () => void;
  onSeek: (timeSec: number) => void;
  onSpeedChange: (speed: ViewerPlaybackSpeed) => void;
  onJumpToTca: () => void;
}

export const TimeScrubber: React.FC<TimeScrubberProps> = ({
  currentTimeSec,
  minTimeSec,
  maxTimeSec,
  tcaTimeSec,
  timeToTcaSec,
  isPlaying,
  speed,
  onTogglePlay,
  onSeek,
  onSpeedChange,
  onJumpToTca,
}) => {
  const span = Math.max(1e-6, maxTimeSec - minTimeSec);
  const tcaPercent = Math.max(0, Math.min(100, ((tcaTimeSec - minTimeSec) / span) * 100));

  return (
    <div className="flex flex-col gap-2 rounded-lg border border-slate-800/80 bg-[#050A18]/90 px-3 py-2.5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={onTogglePlay}
            aria-label={isPlaying ? 'Pause playback' : 'Play playback'}
            className="inline-flex items-center gap-1.5 rounded-md border border-sky-500/40 bg-sky-500/15 px-2.5 py-1 text-xs font-medium text-sky-200 transition hover:bg-sky-500/25 focus:outline-none focus:ring-2 focus:ring-sky-400"
          >
            {isPlaying ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
            <span>{isPlaying ? 'Pause' : 'Play'}</span>
          </button>

          <button
            type="button"
            onClick={onJumpToTca}
            className="inline-flex items-center gap-1.5 rounded-md border border-amber-500/40 bg-amber-500/15 px-2.5 py-1 text-xs font-medium text-amber-200 transition hover:bg-amber-500/25 focus:outline-none focus:ring-2 focus:ring-amber-400"
          >
            <Crosshair className="h-3.5 w-3.5" />
            <span>Jump to TCA</span>
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <span className="font-mono text-xs font-semibold text-slate-200">
            {formatTimeToTca(timeToTcaSec)}
          </span>
          <label className="flex items-center gap-1.5 text-xs text-slate-400">
            <span>Speed</span>
            <select
              aria-label="Playback speed"
              value={speed}
              onChange={(e) => onSpeedChange(Number(e.target.value) as ViewerPlaybackSpeed)}
              className="rounded border border-slate-700 bg-slate-900 px-1.5 py-0.5 font-mono text-xs text-slate-200 focus:border-sky-400 focus:outline-none"
            >
              {PLAYBACK_SPEEDS.map((s) => (
                <option key={s} value={s}>
                  {s}x
                </option>
              ))}
            </select>
          </label>
        </div>
      </div>

      <div className="relative flex items-center py-1">
        <div
          className="pointer-events-none absolute top-0 bottom-0 w-0.5 bg-amber-400/80"
          style={{ left: `${tcaPercent}%` }}
          title="TCA"
        />
        <input
          type="range"
          aria-label="Conjunction timeline"
          min={minTimeSec}
          max={maxTimeSec}
          step={0.05}
          value={currentTimeSec}
          onChange={(e) => onSeek(Number(e.target.value))}
          className="h-1.5 w-full cursor-pointer appearance-none rounded-lg bg-slate-800 accent-sky-400"
        />
      </div>
    </div>
  );
};
