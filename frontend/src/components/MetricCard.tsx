import React from 'react';
import type { LucideIcon } from 'lucide-react';

export interface MetricCardProps {
  label: string;
  value: string | number;
  unit?: string;
  sublabel?: string;
  icon?: LucideIcon;
  accent?: 'cyan' | 'blue' | 'purple' | 'amber' | 'red' | 'success';
  className?: string;
}

const ACCENT_MAP = {
  cyan: 'text-[#00D9FF] border-[#00D9FF]/25 bg-[#00D9FF]/10',
  blue: 'text-[#3478F6] border-[#3478F6]/25 bg-[#3478F6]/10',
  purple: 'text-[#9865FF] border-[#9865FF]/25 bg-[#9865FF]/10',
  amber: 'text-[#FFB547] border-[#FFB547]/25 bg-[#FFB547]/10',
  red: 'text-[#FF4D64] border-[#FF4D64]/25 bg-[#FF4D64]/10',
  success: 'text-[#2CE6A6] border-[#2CE6A6]/25 bg-[#2CE6A6]/10',
};

export const MetricCard: React.FC<MetricCardProps> = ({
  label,
  value,
  unit,
  sublabel,
  icon: Icon,
  accent = 'cyan',
  className = '',
}) => {
  return (
    <div className={`glass-panel glass-panel-hover rounded-xl p-4 ${className}`}>
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0">
          <p className="text-xs font-medium uppercase tracking-wider text-slate-400">
            {label}
          </p>
          <div className="mt-2 flex items-baseline gap-1.5">
            <span className="tabular-nums text-2xl font-semibold text-slate-50">
              {value}
            </span>
            {unit && <span className="text-xs font-medium text-slate-400">{unit}</span>}
          </div>
          {sublabel && <p className="mt-1.5 text-xs text-slate-400">{sublabel}</p>}
        </div>
        {Icon && (
          <div className={`rounded-lg border p-2 ${ACCENT_MAP[accent]}`}>
            <Icon className="h-4 w-4" />
          </div>
        )}
      </div>
    </div>
  );
};
