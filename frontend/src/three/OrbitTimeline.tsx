import React from 'react';
import { Play, Pause, RotateCcw, AlertTriangle } from 'lucide-react';

export type PlaybackSpeed = 0.5 | 1 | 2 | 5;

export interface OrbitTimelineProps {
  /** Current playback time in seconds */
  currentTimeSec: number;
  /** Total simulation duration in seconds */
  durationSec: number;
  /** Time of Closest Approach (TCA) in seconds from simulation start */
  tcaTimeSec: number;
  /** Whether playback is currently running */
  isPlaying: boolean;
  /** Current playback speed multiplier */
  speed: PlaybackSpeed;
  /** Toggle play/pause */
  onTogglePlay: () => void;
  /** Restart playback to t = 0 */
  onRestart: () => void;
  /** Change playback speed */
  onSpeedChange: (speed: PlaybackSpeed) => void;
  /** Scrub time slider */
  onSeek: (timeSec: number) => void;
  /** Clearly label synthetic demo mode when propagation model is unavailable */
  isSyntheticDemo?: boolean;
}

function formatDuration(seconds: number): string {
  const abs = Math.abs(Math.round(seconds));
  const hrs = Math.floor(abs / 3600);
  const mins = Math.floor((abs % 3600) / 60);
  const secs = abs % 60;
  const pad = (n: number) => n.toString().padStart(2, '0');
  return `${pad(hrs)}:${pad(mins)}:${pad(secs)}`;
}

const SPEEDS: PlaybackSpeed[] = [0.5, 1, 2, 5];

export const OrbitTimeline: React.FC<OrbitTimelineProps> = ({
  currentTimeSec,
  durationSec,
  tcaTimeSec,
  isPlaying,
  speed,
  onTogglePlay,
  onRestart,
  onSpeedChange,
  onSeek,
  isSyntheticDemo = false,
}) => {
  const deltaToTca = currentTimeSec - tcaTimeSec;
  const tcaPrefix = deltaToTca <= 0 ? 'T-' : 'T+';
  const tcaColor = Math.abs(deltaToTca) < 30 ? 'text-[#FF4D64]' : 'text-[#00D9FF]';

  return (
    <div className="w-full rounded-xl bg-[#0B1424]/90 backdrop-blur-md border border-[#3478F6]/25 px-4 py-3 flex flex-col gap-2.5 shadow-lg">
      <div className="flex flex-wrap items-center justify-between gap-3">
        {/* Playback Controls */}
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={onTogglePlay}
            className="flex items-center justify-center w-8 h-8 rounded-lg bg-[#00D9FF]/15 hover:bg-[#00D9FF]/25 border border-[#00D9FF]/40 text-[#00D9FF] transition-colors"
            title={isPlaying ? 'Pause' : 'Play'}
          >
            {isPlaying ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4" />}
          </button>

          <button
            type="button"
            onClick={onRestart}
            className="flex items-center justify-center w-8 h-8 rounded-lg bg-[#050914]/60 hover:bg-[#3478F6]/20 border border-[#3478F6]/30 text-slate-300 transition-colors"
            title="Restart"
          >
            <RotateCcw className="w-4 h-4" />
          </button>

          {/* Speed Selector */}
          <div className="flex items-center bg-[#050914]/70 rounded-lg p-0.5 border border-[#3478F6]/20 ml-1">
            {SPEEDS.map((s) => (
              <button
                key={s}
                type="button"
                onClick={() => onSpeedChange(s)}
                className={`px-2 py-1 text-xs font-mono rounded-md transition-colors ${
                  speed === s
                    ? 'bg-[#3478F6] text-white'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                {s}x
              </button>
            ))}
          </div>
        </div>

        {/* TCA Countdown & Synthetic Demo Badge */}
        <div className="flex items-center gap-3">
          {isSyntheticDemo && (
            <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[11px] font-medium bg-[#FFB547]/15 border border-[#FFB547]/40 text-[#FFB547]">
              <AlertTriangle className="w-3.5 h-3.5" />
              Synthetic Demo Mode (Propagation Model Unavailable)
            </span>
          )}

          <div className="text-right font-mono">
            <span className="text-[11px] text-slate-400 mr-2">TCA COUNTDOWN</span>
            <span className={`text-sm font-semibold ${tcaColor}`}>
              {tcaPrefix} {formatDuration(deltaToTca)}
            </span>
          </div>
        </div>
      </div>

      {/* Time Slider */}
      <div className="flex items-center gap-3">
        <span className="text-xs font-mono text-slate-400 w-16">
          {formatDuration(currentTimeSec)}
        </span>
        <input
          type="range"
          min={0}
          max={durationSec > 0 ? durationSec : 1}
          step={1}
          value={currentTimeSec}
          onChange={(e) => onSeek(Number(e.target.value))}
          className="flex-1 h-1.5 bg-[#050914] rounded-lg appearance-none cursor-pointer accent-[#00D9FF]"
        />
        <span className="text-xs font-mono text-slate-400 w-16 text-right">
          {formatDuration(durationSec)}
        </span>
      </div>
    </div>
  );
};

export default OrbitTimeline;
