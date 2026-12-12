import React from 'react';

export type BadgeVariant =
  | 'success'
  | 'info'
  | 'warning'
  | 'danger'
  | 'purple'
  | 'neutral';

export interface StatusBadgeProps {
  label: string;
  variant?: BadgeVariant;
  dot?: boolean;
  className?: string;
}

const VARIANT_CLASSES: Record<BadgeVariant, string> = {
  success: 'bg-[#2CE6A6]/10 text-[#2CE6A6] border-[#2CE6A6]/30',
  info: 'bg-[#00D9FF]/10 text-[#00D9FF] border-[#00D9FF]/30',
  warning: 'bg-[#FFB547]/10 text-[#FFB547] border-[#FFB547]/30',
  danger: 'bg-[#FF4D64]/10 text-[#FF4D64] border-[#FF4D64]/30',
  purple: 'bg-[#9865FF]/10 text-[#9865FF] border-[#9865FF]/30',
  neutral: 'bg-slate-700/30 text-slate-300 border-slate-600/40',
};

const DOT_CLASSES: Record<BadgeVariant, string> = {
  success: 'bg-[#2CE6A6]',
  info: 'bg-[#00D9FF]',
  warning: 'bg-[#FFB547]',
  danger: 'bg-[#FF4D64]',
  purple: 'bg-[#9865FF]',
  neutral: 'bg-slate-400',
};

export const StatusBadge: React.FC<StatusBadgeProps> = ({
  label,
  variant = 'neutral',
  dot = true,
  className = '',
}) => {
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium ${VARIANT_CLASSES[variant]} ${className}`}
    >
      {dot && <span className={`h-1.5 w-1.5 rounded-full ${DOT_CLASSES[variant]}`} />}
      {label}
    </span>
  );
};
