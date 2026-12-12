import React, { Suspense, lazy } from 'react';
import { MainLayout } from './layouts/MainLayout';
import { AppProvider, useAppStore } from './store/useAppStore';
import type { NavPageId } from './types/orbitguard';

const PAGE_COMPONENTS: Record<NavPageId, React.LazyExoticComponent<React.ComponentType>> = {
  'mission-overview': lazy(() =>
    import('./pages/MissionOverview').then(({ MissionOverview }) => ({ default: MissionOverview }))
  ),
  'earth-explorer': lazy(() =>
    import('./pages/EarthExplorer').then(({ EarthExplorer }) => ({ default: EarthExplorer }))
  ),
  'satellite-tracking': lazy(() =>
    import('./pages/SatelliteTracking').then(({ SatelliteTracking }) => ({
      default: SatelliteTracking,
    }))
  ),
  'conjunction-analysis': lazy(() =>
    import('./pages/ConjunctionAnalysis').then(({ ConjunctionAnalysis }) => ({
      default: ConjunctionAnalysis,
    }))
  ),
  'collision-risk': lazy(() =>
    import('./pages/CollisionRiskIntelligence').then(({ CollisionRiskIntelligence }) => ({
      default: CollisionRiskIntelligence,
    }))
  ),
  'bayesian-uncertainty': lazy(() =>
    import('./pages/BayesianUncertainty').then(({ BayesianUncertainty }) => ({
      default: BayesianUncertainty,
    }))
  ),
  'risk-calibration': lazy(() =>
    import('./pages/RiskCalibration').then(({ RiskCalibration }) => ({ default: RiskCalibration }))
  ),
  'ood-detection': lazy(() =>
    import('./pages/OodDetection').then(({ OodDetection }) => ({ default: OodDetection }))
  ),
  'maneuver-support': lazy(() =>
    import('./pages/ManeuverDecisionSupport').then(({ ManeuverDecisionSupport }) => ({
      default: ManeuverDecisionSupport,
    }))
  ),
  'dataset-explorer': lazy(() =>
    import('./pages/DatasetExplorer').then(({ DatasetExplorer }) => ({ default: DatasetExplorer }))
  ),
  'model-intelligence': lazy(() =>
    import('./pages/ModelIntelligence').then(({ ModelIntelligence }) => ({
      default: ModelIntelligence,
    }))
  ),
  'research-analytics': lazy(() =>
    import('./pages/ResearchAnalytics').then(({ ResearchAnalytics }) => ({
      default: ResearchAnalytics,
    }))
  ),
  'system-settings': lazy(() =>
    import('./pages/SystemSettings').then(({ SystemSettings }) => ({ default: SystemSettings }))
  ),
};

const PageRouter: React.FC = () => {
  const { activePage } = useAppStore();
  const ActivePage = PAGE_COMPONENTS[activePage];

  return (
    <Suspense
      fallback={
        <div className="p-6 text-sm text-slate-400" role="status">
          Loading mission module...
        </div>
      }
    >
      <ActivePage />
    </Suspense>
  );
};

export const App: React.FC = () => {
  return (
    <AppProvider>
      <MainLayout>
        <PageRouter />
      </MainLayout>
    </AppProvider>
  );
};

export default App;
