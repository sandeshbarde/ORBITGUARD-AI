import React, { useCallback, useEffect, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  BrainCircuit,
  CheckCircle2,
  Clock3,
  RefreshCw,
  ScanSearch,
  SlidersHorizontal,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { DataTable, GlassPanel, LoadingSkeleton, StatusBadge } from '../components';
import type { ManagedModelLoadStatus, ManagedModelStatus } from '../types/orbitguard';
import { api } from '../services/api';
import type { ExperimentRun, ExperimentsResponse, ModelManagementStatusResponse } from '../types/orbitguard';

type ModelAction = 'load' | 'reload';
type BackendConnection = 'checking' | 'online' | 'offline' | 'endpoint_error';

const OFFLINE_MODEL_CATALOGUE: Array<Pick<
  ManagedModelStatus,
  'id' | 'name' | 'description' | 'artifact_path'
>> = [
  {
    id: 'collision-risk',
    name: 'Collision Risk Prediction',
    description: 'Predicts collision risk from validated conjunction features.',
    artifact_path: 'models/collision_risk_prediction/model.joblib',
  },
  {
    id: 'bayesian-uncertainty',
    name: 'Bayesian Uncertainty Estimation',
    description: 'Estimates predictive uncertainty for collision-risk outputs.',
    artifact_path: 'models/bayesian_uncertainty/model.joblib',
  },
  {
    id: 'risk-calibration',
    name: 'Risk Calibration',
    description: 'Calibrates risk predictions and prediction intervals.',
    artifact_path: 'models/risk_calibration/model.joblib',
  },
  {
    id: 'ood-detection',
    name: 'OOD Detection',
    description: 'Monitors whether inputs fall outside the model training distribution.',
    artifact_path: 'models/ood_detection/model.joblib',
  },
];

const MODEL_ICONS: Record<string, React.ComponentType<{ className?: string }>> = {
  'collision-risk': ShieldModelIcon,
  'bayesian-uncertainty': Activity,
  'risk-calibration': SlidersHorizontal,
  'ood-detection': ScanSearch,
};

function ShieldModelIcon({ className }: { className?: string }) {
  return <BrainCircuit className={className} />;
}

function modelStatusVariant(status: ManagedModelLoadStatus) {
  if (status === 'loaded') return 'success';
  if (status === 'loading') return 'info';
  if (status === 'error') return 'danger';
  return 'warning';
}

function modelStatusLabel(status: ManagedModelLoadStatus): string {
  if (status === 'not_loaded') return 'Not Loaded';
  return status.replace('_', ' ').replace(/\b\w/g, (letter) => letter.toUpperCase());
}

function formatTimestamp(value?: string | null): string {
  if (!value) return 'Never';
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return 'Timestamp unavailable';
  return date.toISOString().replace('T', ' ').replace(/\.\d{3}Z$/, ' UTC');
}

function trainingVariant(status: string) {
  if (status.toLowerCase() === 'recorded') return 'info';
  if (status.toLowerCase() === 'error') return 'danger';
  return 'neutral';
}

function MetricChart({ runs }: { runs: ExperimentRun[] }) {
  return (
    <div className="mb-6 h-64 w-full">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={runs}>
          <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
          <XAxis dataKey="model_name" stroke="#94a3b8" fontSize={12} />
          <YAxis stroke="#94a3b8" fontSize={12} />
          <Tooltip
            contentStyle={{
              backgroundColor: '#0B1424',
              borderColor: '#1e293b',
              color: '#f8fafc',
            }}
          />
          <Legend />
          <Bar dataKey="rmse" name="RMSE" fill="#00D9FF" radius={[4, 4, 0, 0]} />
          <Bar dataKey="mae" name="MAE" fill="#9865FF" radius={[4, 4, 0, 0]} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

function ModelCard({
  model,
  busy,
  onLoad,
}: {
  model: ManagedModelStatus;
  busy: boolean;
  onLoad: (action: ModelAction, modelId: string) => void;
}) {
  const Icon = MODEL_ICONS[model.id] ?? BrainCircuit;
  const displayedStatus = busy ? 'loading' : model.status;

  return (
    <article className="flex min-w-0 flex-col rounded-xl border border-slate-800/90 bg-[#07101D]/90 p-4 shadow-lg shadow-black/10">
      <div className="flex items-start justify-between gap-3">
        <div className="flex min-w-0 items-start gap-3">
          <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-lg border border-cyan-400/20 bg-cyan-400/10">
            <Icon className="h-5 w-5 text-cyan-300" />
          </div>
          <div className="min-w-0">
            <h3 className="text-sm font-semibold text-slate-100">{model.name}</h3>
            <p className="mt-1 text-xs leading-5 text-slate-400">{model.description}</p>
          </div>
        </div>
        <StatusBadge
          label={busy ? 'Loading' : modelStatusLabel(model.status)}
          variant={busy ? 'info' : modelStatusVariant(model.status)}
        />
      </div>

      <div className="mt-4 grid grid-cols-2 gap-x-4 gap-y-3 text-xs">
        <div>
          <p className="text-slate-500">Model version</p>
          <p className="mt-1 font-mono text-slate-200">{model.model_version || 'Not declared'}</p>
        </div>
        <div>
          <p className="text-slate-500">Prediction capability</p>
          <p className="mt-1 text-slate-200">{model.prediction_capability}</p>
        </div>
        <div className="col-span-2">
          <p className="text-slate-500">Expected model file</p>
          <code className="mt-1 block break-all rounded bg-slate-950/70 px-2 py-1.5 font-mono text-[11px] text-cyan-100/80">
            {model.artifact_path}
          </code>
          <p className="mt-1 text-[11px] text-slate-500">
            {model.artifact_exists === null
              ? 'File state cannot be checked while the backend is offline'
              : model.artifact_exists
              ? 'Artifact discovered on disk'
              : 'Artifact not found on disk'}
          </p>
        </div>
        <div>
          <p className="text-slate-500">Last loaded (UTC)</p>
          <p className="mt-1 inline-flex items-center gap-1 text-slate-200">
            <Clock3 className="h-3 w-3 text-slate-500" />
            {formatTimestamp(model.last_loaded_utc)}
          </p>
        </div>
        <div>
          <p className="text-slate-500">Training status</p>
          <div className="mt-1">
            <StatusBadge label={model.training_status} variant={trainingVariant(model.training_status)} />
          </div>
        </div>
        <div className="col-span-2">
          <p className="text-slate-500">Validation status</p>
          <p className="mt-1 leading-5 text-slate-300">{model.validation_status}</p>
          {model.validation_strategy && (
            <p className="mt-1 text-[11px] text-slate-500">
              Recorded strategy: {model.validation_strategy}
            </p>
          )}
        </div>
      </div>

      <div className="mt-3 rounded-lg border border-slate-800/80 bg-slate-950/50 px-3 py-2">
        <p className="text-xs leading-5 text-slate-400">{model.training_message}</p>
        {model.training_run_count > 0 && (
          <p className="mt-1 text-[11px] text-slate-500">
            {model.training_run_count} linked run(s)
            {model.last_training_utc ? ` · latest ${formatTimestamp(model.last_training_utc)}` : ''}
          </p>
        )}
      </div>

      {model.reason && (
        <div
          className={`mt-3 flex gap-2 rounded-lg border px-3 py-2 text-xs leading-5 ${
            model.status === 'error'
              ? 'border-rose-500/30 bg-rose-500/5 text-rose-200'
              : 'border-amber-500/25 bg-amber-500/5 text-amber-100'
          }`}
          role={model.status === 'error' ? 'alert' : 'status'}
        >
          <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
          <span>{model.reason}</span>
        </div>
      )}

      <div className="mt-auto flex justify-end pt-4">
        <button
          type="button"
          onClick={() => onLoad(model.status === 'loaded' ? 'reload' : 'load', model.id)}
          disabled={busy || model.status === 'loading'}
          className="inline-flex items-center gap-2 rounded-lg border border-cyan-500/35 bg-cyan-500/10 px-3 py-2 text-xs font-medium text-cyan-200 transition hover:bg-cyan-500/20 disabled:cursor-not-allowed disabled:opacity-50"
        >
          {busy ? (
            <RefreshCw className="h-3.5 w-3.5 animate-spin" />
          ) : model.status === 'loaded' ? (
            <RefreshCw className="h-3.5 w-3.5" />
          ) : (
            <Activity className="h-3.5 w-3.5" />
          )}
          {model.status === 'loaded' ? 'Reload model' : 'Retry loading'}
        </button>
      </div>
    </article>
  );
}

export const ModelIntelligence: React.FC = () => {
  const [modelsData, setModelsData] = useState<ModelManagementStatusResponse | null>(null);
  const [experimentsData, setExperimentsData] = useState<ExperimentsResponse | null>(null);
  const [backendConnection, setBackendConnection] = useState<BackendConnection>('checking');
  const [healthCheckedAt, setHealthCheckedAt] = useState<string | null>(null);
  const [registryLoading, setRegistryLoading] = useState(true);
  const [experimentsLoading, setExperimentsLoading] = useState(true);
  const [registryError, setRegistryError] = useState<string | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [experimentsError, setExperimentsError] = useState<string | null>(null);
  const [actionInProgress, setActionInProgress] = useState<string | null>(null);
  const [actionNotice, setActionNotice] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);

  const refreshRegistry = useCallback(async () => {
    setRegistryLoading(true);
    setRegistryError(null);
    setHealthError(null);
    const [statusResult, healthResult] = await Promise.allSettled([
      api.modelManagementStatus(),
      api.modelManagementHealth(),
    ]);

    if (statusResult.status === 'fulfilled') {
      setModelsData(statusResult.value);
    } else {
      setRegistryError(
        statusResult.reason instanceof Error
          ? statusResult.reason.message
          : 'Could not reach the model registry API.'
      );
    }

    if (healthResult.status === 'fulfilled') {
      setBackendConnection('online');
      setHealthCheckedAt(healthResult.value.checked_at_utc);
    } else {
      const errorText =
        healthResult.reason instanceof Error ? healthResult.reason.message : '';
      const registryReturnedHttpError =
        statusResult.status === 'rejected' &&
        statusResult.reason instanceof Error &&
        /^API \d{3}:/.test(statusResult.reason.message);
      setBackendConnection(
        statusResult.status === 'fulfilled'
          ? 'online'
          : /^API \d{3}:/.test(errorText) || registryReturnedHttpError
            ? 'endpoint_error'
            : 'offline'
      );
      setHealthError(
        healthResult.reason instanceof Error
          ? healthResult.reason.message
          : 'Model backend health check failed.'
      );
    }
    setRegistryLoading(false);
  }, []);

  const refreshExperiments = useCallback(async () => {
    setExperimentsLoading(true);
    setExperimentsError(null);
    try {
      setExperimentsData(await api.experiments());
    } catch (err) {
      setExperimentsError(
        err instanceof Error ? err.message : 'Failed to load recorded experiment results.'
      );
    } finally {
      setExperimentsLoading(false);
    }
  }, []);

  useEffect(() => {
    void refreshRegistry();
    void refreshExperiments();
  }, [refreshExperiments, refreshRegistry]);

  const handleModelAction = useCallback(
    async (action: ModelAction, modelId?: string) => {
      const actionKey = modelId ?? `${action}-all`;
      setActionInProgress(actionKey);
      setActionNotice(null);
      setActionError(null);
      try {
        const result =
          action === 'reload' ? await api.reloadModels(modelId) : await api.loadModels(modelId);
        setModelsData(result);
        const affected = modelId
          ? result.models.filter((model) => model.id === modelId)
          : result.models;
        const loaded = affected.filter((model) => model.status === 'loaded').length;
        const notLoaded = affected.length - loaded;
        setActionNotice(
          notLoaded === 0
            ? `${loaded} model${loaded === 1 ? '' : 's'} loaded successfully.`
            : `${loaded} loaded; ${notLoaded} unavailable. Check each card for its exact reason and expected file.`
        );
        await refreshRegistry();
      } catch (err) {
        setActionError(
          err instanceof Error ? err.message : 'Model load request failed.'
        );
      } finally {
        setActionInProgress(null);
      }
    },
    [refreshRegistry]
  );

  const chartRuns = (experimentsData?.runs ?? []).filter(
    (run) => run.rmse !== undefined || run.mae !== undefined
  );
  const displayedModels =
    modelsData?.models ??
    (registryError
      ? OFFLINE_MODEL_CATALOGUE.map((model) => ({
          ...model,
          status: 'error' as const,
          artifact_exists: null,
          validation_status: 'Unknown — backend registry could not be reached.',
          prediction_capability: 'Unknown — backend registry could not be reached.',
          training_status: 'Unknown',
          training_message: 'Training records cannot be queried while the backend is offline.',
          training_run_count: 0,
          reason: registryError,
        }))
      : []);
  const modelCount = modelsData?.model_count ?? OFFLINE_MODEL_CATALOGUE.length;
  const loadedCount = modelsData?.loaded_count ?? 0;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <BrainCircuit className="h-5 w-5 text-cyan-300" />
            <h1 className="text-xl font-semibold text-white">ML Model Center</h1>
          </div>
          <p className="mt-1 text-sm text-slate-400">
            Registered serving artifacts, loading state, and linked training evidence
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <StatusBadge
            label={{
              checking: 'Checking backend',
              online: 'Backend connected',
              offline: 'Backend disconnected',
              endpoint_error: 'Backend reachable · Model API unavailable',
            }[backendConnection]}
            variant={
              backendConnection === 'online'
                ? 'success'
                : backendConnection === 'endpoint_error'
                ? 'warning'
                : backendConnection === 'offline'
                ? 'danger'
                : 'neutral'
            }
          />
          <button
            type="button"
            onClick={() => void refreshRegistry()}
            disabled={registryLoading}
            className="inline-flex items-center gap-2 rounded-lg border border-slate-700 bg-slate-900/70 px-3 py-2 text-xs font-medium text-slate-200 transition hover:border-cyan-500/40 hover:text-cyan-200 disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${registryLoading ? 'animate-spin' : ''}`} />
            Refresh status
          </button>
        </div>
      </div>

      {healthError && (
        <GlassPanel className="border-amber-500/30 bg-amber-500/5">
          <p className="text-xs text-amber-100">
            Model-management health endpoint error: {healthError}
          </p>
        </GlassPanel>
      )}

      <GlassPanel
        title="ML Model Center"
        subtitle="Model files are discovered from the backend registry; a recorded experiment is not a loaded serving model."
        headerRight={
          <div className="flex flex-wrap items-center justify-end gap-2">
            <StatusBadge
              label={`${loadedCount} / ${modelCount} loaded`}
              variant={loadedCount > 0 ? 'success' : 'warning'}
            />
            <button
              type="button"
              onClick={() => void handleModelAction('load')}
              disabled={Boolean(actionInProgress) || registryLoading}
              className="rounded-lg border border-cyan-500/35 bg-cyan-500/10 px-3 py-2 text-xs font-medium text-cyan-200 hover:bg-cyan-500/20 disabled:opacity-50"
            >
              {actionInProgress === 'load-all' ? 'Loading…' : 'Load available'}
            </button>
            <button
              type="button"
              onClick={() => void handleModelAction('reload')}
              disabled={Boolean(actionInProgress) || registryLoading}
              className="rounded-lg border border-slate-700 bg-slate-900/70 px-3 py-2 text-xs font-medium text-slate-300 hover:text-white disabled:opacity-50"
            >
              {actionInProgress === 'reload-all' ? 'Reloading…' : 'Reload all'}
            </button>
          </div>
        }
      >
        {registryError && (
          <div
            className="mb-4 flex flex-col items-start gap-3 rounded-xl border border-rose-500/30 bg-rose-500/5 p-4 sm:flex-row sm:items-center sm:justify-between"
            role="alert"
          >
            <div>
              <p className="text-sm font-semibold text-rose-200">Model registry unavailable</p>
              <p className="mt-1 break-all text-xs text-rose-100/80">{registryError}</p>
            </div>
            <button
              type="button"
              onClick={() => void refreshRegistry()}
              className="shrink-0 rounded-lg border border-rose-400/30 px-3 py-2 text-xs text-rose-100 hover:bg-rose-500/10"
            >
              Retry status
            </button>
          </div>
        )}
        {registryLoading && !modelsData && !registryError ? (
          <LoadingSkeleton rows={4} />
        ) : displayedModels.length > 0 ? (
          <>
            {loadedCount === 0 && !registryError && (
              <div className="mb-4 flex gap-3 rounded-xl border border-amber-400/25 bg-amber-400/5 p-4">
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-300" />
                <div>
                  <p className="text-sm font-medium text-amber-100">Models unavailable for inference</p>
                  <p className="mt-1 text-xs leading-5 text-slate-300">
                    No registered artifacts are loaded. The cards below show each expected file,
                    actual discovery status, and linked training records. Loading will not create
                    model files or generate predictions.
                  </p>
                </div>
              </div>
            )}

            {actionNotice && (
              <div
                className="mb-4 flex items-center gap-2 rounded-lg border border-cyan-500/20 bg-cyan-500/5 px-3 py-2 text-xs text-cyan-100"
                role="status"
              >
                <CheckCircle2 className="h-4 w-4 shrink-0" />
                {actionNotice}
              </div>
            )}
            {actionError && (
              <div
                className="mb-4 rounded-lg border border-rose-500/30 bg-rose-500/5 px-3 py-2 text-xs text-rose-100"
                role="alert"
              >
                Model action failed: {actionError}
              </div>
            )}

            <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
              {displayedModels.map((model) => (
                <ModelCard
                  key={model.id}
                  model={model}
                  busy={actionInProgress === model.id}
                  onLoad={(action, id) => void handleModelAction(action, id)}
                />
              ))}
            </div>
            {modelsData?.models.length === 0 && (
              <div className="mt-4 rounded-lg border border-slate-800 bg-slate-950/50 p-4 text-sm text-slate-400">
                The backend returned an empty model registry. Check the registry configuration.
              </div>
            )}
            {healthCheckedAt && (
              <p className="mt-3 text-right text-[11px] text-slate-500">
                Backend health checked {formatTimestamp(healthCheckedAt)}
              </p>
            )}
          </>
        ) : null}
      </GlassPanel>

      <GlassPanel
        title="Experiment Comparison"
        subtitle="Charts use recorded evaluation results only; no synthetic metrics are shown."
        headerRight={
          <button
            type="button"
            onClick={() => void refreshExperiments()}
            disabled={experimentsLoading}
            className="inline-flex items-center gap-2 rounded-lg border border-slate-700 bg-slate-900/70 px-3 py-1.5 text-xs text-slate-300 hover:text-cyan-200 disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${experimentsLoading ? 'animate-spin' : ''}`} />
            Refresh runs
          </button>
        }
      >
        {experimentsError && (
          <p className="mb-3 rounded-lg border border-rose-500/30 bg-rose-500/5 px-3 py-2 text-xs text-rose-100">
            {experimentsError}
          </p>
        )}
        {chartRuns.length > 0 && <MetricChart runs={chartRuns} />}

        {experimentsData?.runs && experimentsData.runs.length > 0 ? (
          <DataTable
            rowKey={(run) => String(run.run_id)}
            columns={[
              { key: 'run_id', header: 'Run ID' },
              { key: 'model_name', header: 'Model' },
              { key: 'experiment_type', header: 'Type' },
              {
                key: 'rmse',
                header: 'RMSE',
                render: (run) =>
                  typeof run.rmse === 'number' ? run.rmse.toFixed(4) : 'N/A',
              },
              {
                key: 'r2',
                header: 'R²',
                render: (run) => (typeof run.r2 === 'number' ? run.r2.toFixed(4) : 'N/A'),
              },
              {
                key: 'coverage',
                header: 'Coverage',
                render: (run) =>
                  typeof run.coverage === 'number'
                    ? `${(run.coverage * 100).toFixed(1)}%`
                    : 'N/A',
              },
              { key: 'status', header: 'Status' },
            ]}
            data={experimentsData.runs.map((run) => ({ ...run }))}
          />
        ) : (
          !experimentsLoading && (
            <p className="text-sm text-slate-400">
              {experimentsData?.message || 'No recorded experiment runs are available.'}
            </p>
          )
        )}
      </GlassPanel>
    </div>
  );
};

export default ModelIntelligence;
