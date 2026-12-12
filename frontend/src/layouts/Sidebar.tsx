import React from 'react';
import {
  Activity,
  AlertTriangle,
  BarChart3,
  BrainCircuit,
  ChevronLeft,
  ChevronRight,
  Compass,
  Database,
  Globe,
  Orbit,
  Radar,
  Settings,
  ShieldAlert,
  SlidersHorizontal,
} from 'lucide-react';
import { useAppStore } from '../store/useAppStore';
import type { AvailabilityStatus, NavPageId } from '../types/orbitguard';

interface NavItem {
  id: NavPageId;
  label: string;
  icon: React.ComponentType<{ className?: string }>;
}

const NAV_ITEMS: NavItem[] = [
  { id: 'mission-overview', label: 'Mission Overview', icon: Radar },
  { id: 'earth-explorer', label: '3D/4D Earth Explorer', icon: Globe },
  { id: 'satellite-tracking', label: 'Satellite Tracking', icon: Orbit },
  { id: 'conjunction-analysis', label: 'Conjunction Analysis', icon: Compass },
  { id: 'collision-risk', label: 'Collision Risk AI', icon: ShieldAlert },
  { id: 'bayesian-uncertainty', label: 'Bayesian Uncertainty', icon: Activity },
  { id: 'risk-calibration', label: 'Risk Calibration', icon: SlidersHorizontal },
  { id: 'ood-detection', label: 'OOD Detection', icon: AlertTriangle },
  { id: 'maneuver-support', label: 'Maneuver Support', icon: Compass },
  { id: 'dataset-explorer', label: 'Dataset Explorer', icon: Database },
  { id: 'model-intelligence', label: 'Model Intelligence', icon: BrainCircuit },
  { id: 'research-analytics', label: 'Research Analytics', icon: BarChart3 },
  { id: 'system-settings', label: 'System Settings', icon: Settings },
];

function statusDotColor(status: AvailabilityStatus): string {
  switch (status) {
    case 'available':
      return 'bg-[#2CE6A6]';
    case 'degraded':
      return 'bg-[#FFB547]';
    case 'unavailable':
      return 'bg-[#FF4D64]';
    default:
      return 'bg-slate-500';
  }
}

export const Sidebar: React.FC = () => {
  const { activePage, setActivePage, sidebarCollapsed, toggleSidebar, systemStatus } =
    useAppStore();

  return (
    <aside
      className={`glass-panel flex h-screen flex-col border-r border-[#00D9FF]/15 transition-all duration-200 ${
        sidebarCollapsed ? 'w-16' : 'w-64'
      }`}
    >
      <div className="flex h-14 items-center justify-between border-b border-slate-800/80 px-3">
        {!sidebarCollapsed && (
          <div className="flex items-center gap-2.5 overflow-hidden">
            <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-[#00D9FF]/15 border border-[#00D9FF]/40">
              <img
                src="/orbitguard-shield-mark.png"
                alt=""
                className="h-full w-full object-contain p-0.5"
              />
            </div>
            <div className="truncate">
              <div className="text-sm font-bold tracking-wider text-white">
                ORBITGUARD <span className="text-[#00D9FF]">AI</span>
              </div>
              <div className="text-[10px] uppercase tracking-widest text-slate-400">
                Mission Control
              </div>
            </div>
          </div>
        )}
        <button
          type="button"
          onClick={toggleSidebar}
          aria-label={sidebarCollapsed ? 'Expand sidebar' : 'Collapse sidebar'}
          className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-800/70 hover:text-[#00D9FF]"
        >
          {sidebarCollapsed ? (
            <ChevronRight className="h-4 w-4" />
          ) : (
            <ChevronLeft className="h-4 w-4" />
          )}
        </button>
      </div>

      <nav className="flex-1 space-y-1 overflow-y-auto px-2 py-3">
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          const active = activePage === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => setActivePage(item.id)}
              title={sidebarCollapsed ? item.label : undefined}
              className={`flex w-full items-center gap-3 rounded-lg px-2.5 py-2 text-left text-xs font-medium transition-colors ${
                active
                  ? 'bg-[#00D9FF]/15 text-[#00D9FF] border border-[#00D9FF]/30'
                  : 'text-slate-300 hover:bg-slate-800/60 hover:text-white border border-transparent'
              }`}
            >
              <Icon className="h-4 w-4 shrink-0" />
              {!sidebarCollapsed && <span className="truncate">{item.label}</span>}
            </button>
          );
        })}
      </nav>

      <div className="border-t border-slate-800/80 p-3 text-xs">
        {sidebarCollapsed ? (
          <div className="flex flex-col items-center gap-2">
            <span
              title={`API: ${systemStatus.apiStatus}`}
              className={`h-2 w-2 rounded-full ${statusDotColor(systemStatus.apiStatus)}`}
            />
            <span
              title={`Dataset: ${systemStatus.datasetStatus}`}
              className={`h-2 w-2 rounded-full ${statusDotColor(systemStatus.datasetStatus)}`}
            />
            <span
              title={`Models: ${systemStatus.modelsStatus}`}
              className={`h-2 w-2 rounded-full ${statusDotColor(systemStatus.modelsStatus)}`}
            />
          </div>
        ) : (
          <div className="space-y-1.5">
            <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
              System Status
            </div>
            <div className="flex items-center justify-between text-slate-300">
              <span>API</span>
              <span className="inline-flex items-center gap-1.5 capitalize">
                <span
                  className={`h-2 w-2 rounded-full ${statusDotColor(
                    systemStatus.apiStatus
                  )}`}
                />
                {systemStatus.apiStatus}
              </span>
            </div>
            <div className="flex items-center justify-between text-slate-300">
              <span>Dataset</span>
              <span className="inline-flex items-center gap-1.5 capitalize">
                <span
                  className={`h-2 w-2 rounded-full ${statusDotColor(
                    systemStatus.datasetStatus
                  )}`}
                />
                {systemStatus.datasetStatus}
              </span>
            </div>
            <div className="flex items-center justify-between text-slate-300">
              <span>Models</span>
              <span className="inline-flex items-center gap-1.5 capitalize">
                <span
                  className={`h-2 w-2 rounded-full ${statusDotColor(
                    systemStatus.modelsStatus
                  )}`}
                />
                {systemStatus.modelsStatus}
              </span>
            </div>
          </div>
        )}
      </div>
    </aside>
  );
};
