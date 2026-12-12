import React, { useEffect, useState } from 'react';
import { Cpu, Maximize2, Minimize2, Search } from 'lucide-react';
import { StatusBadge } from '../components/StatusBadge';
import { useAppStore } from '../store/useAppStore';

export const TopBar: React.FC = () => {
  const {
    searchQuery,
    setSearchQuery,
    lowPerfMode,
    toggleLowPerfMode,
    systemStatus,
  } = useAppStore();

  const [utcNow, setUtcNow] = useState(() => new Date().toISOString().slice(11, 19));
  const [isFullscreen, setIsFullscreen] = useState(false);

  useEffect(() => {
    const id = window.setInterval(() => {
      setUtcNow(new Date().toISOString().slice(11, 19));
    }, 1000);
    return () => window.clearInterval(id);
  }, []);

  const handleFullscreen = async () => {
    try {
      if (!document.fullscreenElement) {
        await document.documentElement.requestFullscreen();
        setIsFullscreen(true);
      } else {
        await document.exitFullscreen();
        setIsFullscreen(false);
      }
    } catch {
      // Ignore fullscreen permission errors
    }
  };

  const missionBadge =
    systemStatus.apiStatus === 'available'
      ? { label: 'MISSION ONLINE', variant: 'success' as const }
      : systemStatus.apiStatus === 'degraded'
      ? { label: 'DEGRADED', variant: 'warning' as const }
      : { label: 'API OFFLINE', variant: 'danger' as const };

  return (
    <header className="glass-panel flex h-14 shrink-0 items-center justify-between gap-4 border-b border-[#00D9FF]/15 px-5">
      <div className="flex items-center gap-3">
        <StatusBadge label={missionBadge.label} variant={missionBadge.variant} />
        <div className="hidden items-center gap-1.5 font-mono text-xs text-slate-300 sm:flex">
          <span className="text-slate-500">UTC</span>
          <span className="tabular-nums text-[#00D9FF]">{utcNow}Z</span>
        </div>
      </div>

      <div className="flex flex-1 items-center justify-end gap-3">
        <div className="relative w-full max-w-xs">
          <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-400" />
          <input
            type="text"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            placeholder="Search event ID..."
            className="w-full rounded-lg border border-slate-700/80 bg-[#050914]/80 py-1.5 pl-8 pr-3 text-xs text-slate-100 placeholder-slate-500 focus:border-[#00D9FF]/60 focus:outline-none"
          />
        </div>

        <button
          type="button"
          onClick={toggleLowPerfMode}
          title="Toggle Low-Performance 3D Graphics Mode"
          className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition-colors ${
            lowPerfMode
              ? 'border-[#FFB547]/50 bg-[#FFB547]/15 text-[#FFB547]'
              : 'border-slate-700/80 bg-[#050914]/60 text-slate-300 hover:border-[#00D9FF]/40'
          }`}
        >
          <Cpu className="h-3.5 w-3.5" />
          <span className="hidden md:inline">
            {lowPerfMode ? 'Low-Perf 3D' : 'Standard 3D'}
          </span>
        </button>

        <button
          type="button"
          onClick={handleFullscreen}
          aria-label="Toggle fullscreen"
          className="rounded-lg border border-slate-700/80 bg-[#050914]/60 p-1.5 text-slate-300 hover:border-[#00D9FF]/40 hover:text-white"
        >
          {isFullscreen ? (
            <Minimize2 className="h-4 w-4" />
          ) : (
            <Maximize2 className="h-4 w-4" />
          )}
        </button>
      </div>
    </header>
  );
};
