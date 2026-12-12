import React from 'react';
import { Database, AlertTriangle } from 'lucide-react';

export interface DataSourceBannerProps {
  isSynthetic?: boolean;
  eventId?: string;
}

export const DataSourceBanner: React.FC<DataSourceBannerProps> = ({
  isSynthetic = false,
  eventId,
}) => {
  return (
    <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-800/80 bg-[#050A18]/90 px-3 py-2 text-xs text-slate-300">
      <div className="flex flex-wrap items-center gap-2">
        <span className="inline-flex items-center gap-1.5 font-medium text-sky-300">
          <Database className="h-3.5 w-3.5 shrink-0" />
          ESA CDM, relative RTN frame
        </span>
        {eventId && (
          <span className="rounded bg-slate-800/80 px-1.5 py-0.5 font-mono text-[11px] text-slate-400">
            {eventId}
          </span>
        )}
        {isSynthetic && (
          <span className="inline-flex items-center gap-1 rounded border border-amber-500/40 bg-amber-500/15 px-2 py-0.5 font-mono text-[11px] font-semibold text-amber-300">
            <AlertTriangle className="h-3 w-3 shrink-0" />
            [SYNTHETIC ILLUSTRATIVE DATA]
          </span>
        )}
      </div>
      <span className="text-[11px] text-slate-400">
        Target-centered RTN (Radial, Transverse, Normal)
      </span>
    </div>
  );
};

export const DataSourceFooter: React.FC = () => {
  return (
    <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-800/70 pt-2 text-[11px] text-slate-400">
      <span>research prototype, not for operational use</span>
      <span>Space: Play/Pause · ←/→: Step · R: Reset Camera</span>
    </div>
  );
};
