import React, { createContext, useCallback, useContext, useEffect, useState } from 'react';
import { api } from '../services/api';
import type { AvailabilityStatus, NavPageId } from '../types/orbitguard';

export interface SystemStatusState {
  apiStatus: AvailabilityStatus;
  datasetStatus: AvailabilityStatus;
  modelsStatus: AvailabilityStatus;
  lastCheckedUtc: string | null;
}

interface AppContextValue {
  activePage: NavPageId;
  setActivePage: (page: NavPageId) => void;
  sidebarCollapsed: boolean;
  setSidebarCollapsed: (collapsed: boolean) => void;
  toggleSidebar: () => void;
  lowPerfMode: boolean;
  setLowPerfMode: (enabled: boolean) => void;
  toggleLowPerfMode: () => void;
  searchQuery: string;
  setSearchQuery: (q: string) => void;
  selectedEventId: string | number | null;
  setSelectedEventId: (id: string | number | null) => void;
  systemStatus: SystemStatusState;
  refreshSystemStatus: () => Promise<void>;
}

const AppContext = createContext<AppContextValue | null>(null);

export const AppProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [activePage, setActivePage] = useState<NavPageId>('mission-overview');
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [lowPerfMode, setLowPerfMode] = useState(false);
  const [searchQuery, setSearchQuery] = useState('');
  const [selectedEventId, setSelectedEventId] = useState<string | number | null>(null);
  const [systemStatus, setSystemStatus] = useState<SystemStatusState>({
    apiStatus: 'unknown',
    datasetStatus: 'unknown',
    modelsStatus: 'unknown',
    lastCheckedUtc: null,
  });

  const refreshSystemStatus = useCallback(async () => {
    try {
      const health = await api.health();
      setSystemStatus({
        apiStatus: health.status === 'ok' || health.status === 'healthy' ? 'available' : 'degraded',
        datasetStatus: health.dataset_available ? 'available' : 'unavailable',
        modelsStatus: health.models_available ? 'available' : 'unavailable',
        lastCheckedUtc: health.timestamp_utc || new Date().toISOString(),
      });
    } catch {
      setSystemStatus({
        apiStatus: 'unavailable',
        datasetStatus: 'unknown',
        modelsStatus: 'unknown',
        lastCheckedUtc: new Date().toISOString(),
      });
    }
  }, []);

  useEffect(() => {
    void refreshSystemStatus();
    const timer = window.setInterval(() => {
      void refreshSystemStatus();
    }, 30000);
    return () => window.clearInterval(timer);
  }, [refreshSystemStatus]);

  const toggleSidebar = useCallback(() => {
    setSidebarCollapsed((prev) => !prev);
  }, []);

  const toggleLowPerfMode = useCallback(() => {
    setLowPerfMode((prev) => !prev);
  }, []);

  return (
    <AppContext.Provider
      value={{
        activePage,
        setActivePage,
        sidebarCollapsed,
        setSidebarCollapsed,
        toggleSidebar,
        lowPerfMode,
        setLowPerfMode,
        toggleLowPerfMode,
        searchQuery,
        setSearchQuery,
        selectedEventId,
        setSelectedEventId,
        systemStatus,
        refreshSystemStatus,
      }}
    >
      {children}
    </AppContext.Provider>
  );
};

export function useAppStore(): AppContextValue {
  const ctx = useContext(AppContext);
  if (!ctx) {
    throw new Error('useAppStore must be used within AppProvider');
  }
  return ctx;
}
