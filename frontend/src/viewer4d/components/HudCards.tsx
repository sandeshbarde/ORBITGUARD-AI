import React from 'react';
import type { FrameState } from '../types';

export interface HudCardsProps {
  frame: FrameState;
  reportedMissDistance: number;
  reportedLog10Pc?: number | null;
  colorBlindSafe: boolean;
}

export function formatTimeToTca(timeToTcaSec: number): string {
  const sign = timeToTcaSec >= 0 ? 'T-' : 'T+';
  const abs = Math.abs(timeToTcaSec);
  const hours = Math.floor(abs / 3600);
  const minutes = Math.floor((abs % 3600) / 60);
  const seconds = abs % 60;
  if (hours > 0) {
    return `${sign}${hours}h ${String(minutes).padStart(2, '0')}m ${seconds.toFixed(1).padStart(4, '0')}s`;
  }
  if (minutes > 0) {
    return `${sign}${minutes}m ${seconds.toFixed(1).padStart(4, '0')}s`;
  }
  return `${sign}${seconds.toFixed(2)}s`;
}

export function formatDistance(meters: number): string {
  if (meters >= 1000) {
    return `${(meters / 1000).toFixed(3)} km (${meters.toFixed(1)} m)`;
  }
  return `${meters.toFixed(2)} m`;
}

export const HudCards: React.FC<HudCardsProps> = ({
  frame,
  reportedMissDistance,
  reportedLog10Pc,
  colorBlindSafe,
}) => {
  const legendItems = colorBlindSafe
    ? [
        { label: 'Nominal', colorClass: 'bg-[#0072B2]' },
        { label: 'Warning', colorClass: 'bg-[#E69F00]' },
        { label: 'Critical', colorClass: 'bg-[#CC79A7]' },
      ]
    : [
        { label: 'Nominal', colorClass: 'bg-emerald-400' },
        { label: 'Warning', colorClass: 'bg-amber-400' },
        { label: 'Critical', colorClass: 'bg-rose-500' },
      ];

  const riskSeverity =
    reportedLog10Pc !== null && reportedLog10Pc !== undefined
      ? reportedLog10Pc >= -4
        ? 'critical'
        : reportedLog10Pc >= -6
          ? 'warning'
          : 'nominal'
      : 'nominal';

  const riskTextColor = colorBlindSafe
    ? riskSeverity === 'critical'
      ? 'text-[#CC79A7]'
      : riskSeverity === 'warning'
        ? 'text-[#E69F00]'
        : 'text-[#0072B2]'
    : riskSeverity === 'critical'
      ? 'text-rose-400'
      : riskSeverity === 'warning'
        ? 'text-amber-300'
        : 'text-emerald-400';

  return (
    <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-5">
      <div className="rounded-lg border border-slate-800/80 bg-[#050A18]/85 px-3 py-2">
        <div className="text-[11px] uppercase tracking-wider text-slate-400">
          Instantaneous Distance
        </div>
        <div className="mt-0.5 font-mono text-sm font-semibold text-slate-100">
          {formatDistance(frame.distance)}
        </div>
        <div className="text-[11px] text-slate-400">
          TCA Miss: {formatDistance(reportedMissDistance)}
        </div>
      </div>

      <div className="rounded-lg border border-slate-800/80 bg-[#050A18]/85 px-3 py-2">
        <div className="text-[11px] uppercase tracking-wider text-slate-400">
          Relative Speed
        </div>
        <div className="mt-0.5 font-mono text-sm font-semibold text-sky-300">
          {frame.relativeSpeed.toFixed(2)} m/s
        </div>
        <div className="text-[11px] text-slate-400">
          {(frame.relativeSpeed / 1000).toFixed(3)} km/s
        </div>
      </div>

      <div className="rounded-lg border border-slate-800/80 bg-[#050A18]/85 px-3 py-2">
        <div className="text-[11px] uppercase tracking-wider text-slate-400">
          Time to TCA
        </div>
        <div className="mt-0.5 font-mono text-sm font-semibold text-slate-100">
          {formatTimeToTca(frame.timeToTcaSec)}
        </div>
        <div className="text-[11px] text-slate-400">
          {frame.isAtTca ? 'At Closest Approach (TCA)' : 'Relative RTN epoch'}
        </div>
      </div>

      <div className="rounded-lg border border-slate-800/80 bg-[#050A18]/85 px-3 py-2">
        <div className="text-[11px] uppercase tracking-wider text-slate-400">
          Reported log10 Pc
        </div>
        <div className={`mt-0.5 font-mono text-sm font-semibold ${riskTextColor}`}>
          {reportedLog10Pc !== null && reportedLog10Pc !== undefined
            ? reportedLog10Pc.toFixed(2)
            : 'N/A'}
        </div>
        <div className="text-[11px] text-slate-400">CDM reported (not predicted)</div>
      </div>

      <div className="rounded-lg border border-slate-800/80 bg-[#050A18]/85 px-3 py-2">
        <div className="text-[11px] uppercase tracking-wider text-slate-400">
          Risk Legend {colorBlindSafe ? '(CB-Safe)' : ''}
        </div>
        <div className="mt-1.5 flex flex-wrap items-center gap-2.5">
          {legendItems.map((item) => (
            <span key={item.label} className="inline-flex items-center gap-1.5 text-xs text-slate-200">
              <span className={`h-2.5 w-2.5 rounded-full ${item.colorClass}`} />
              {item.label}
            </span>
          ))}
        </div>
      </div>
    </div>
  );
};
