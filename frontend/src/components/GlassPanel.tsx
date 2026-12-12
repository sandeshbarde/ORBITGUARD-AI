import React from 'react';

export interface GlassPanelProps {
  children: React.ReactNode;
  className?: string;
  title?: string;
  subtitle?: string;
  headerRight?: React.ReactNode;
  hoverable?: boolean;
  noPadding?: boolean;
}

export const GlassPanel: React.FC<GlassPanelProps> = ({
  children,
  className = '',
  title,
  subtitle,
  headerRight,
  hoverable = false,
  noPadding = false,
}) => {
  return (
    <section
      className={`glass-panel rounded-xl ${hoverable ? 'glass-panel-hover' : ''} ${
        noPadding ? '' : 'p-5'
      } ${className}`}
    >
      {(title || subtitle || headerRight) && (
        <div
          className={`flex items-start justify-between gap-4 ${
            noPadding ? 'px-5 pt-5 pb-3' : 'mb-4'
          }`}
        >
          <div>
            {title && (
              <h2 className="text-sm font-semibold tracking-wide text-slate-100 uppercase">
                {title}
              </h2>
            )}
            {subtitle && <p className="mt-0.5 text-xs text-slate-400">{subtitle}</p>}
          </div>
          {headerRight && <div className="shrink-0">{headerRight}</div>}
        </div>
      )}
      {children}
    </section>
  );
};
