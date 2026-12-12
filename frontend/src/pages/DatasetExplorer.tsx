import React, { useCallback, useEffect, useState } from 'react';
import { CheckCircle2, Database, RefreshCw, XCircle, AlertCircle } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { DataTable, GlassPanel, LoadingSkeleton, MetricCard, StatusBadge } from '../components';
import { api } from '../services/api';
import type { DatasetSummaryResponse, DatasetValidationResponse } from '../types/orbitguard';

export const DatasetExplorer: React.FC = () => {
  const [summary, setSummary] = useState<DatasetSummaryResponse | null>(null);
  const [validation, setValidation] = useState<DatasetValidationResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadData = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [sumRes, valRes] = await Promise.all([
        api.datasetSummary(),
        api.datasetValidation(),
      ]);
      setSummary(sumRes);
      setValidation(valRes);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load dataset metadata');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadData();
  }, [loadData]);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold text-white">Dataset Explorer</h1>
          <p className="text-sm text-slate-400">
            ESA collision dataset summary, schema, missingness, and validation
          </p>
        </div>
        <button
          type="button"
          onClick={() => void loadData()}
          disabled={loading}
          className="inline-flex items-center gap-2 rounded-lg border border-cyan-500/40 bg-cyan-500/10 px-3 py-1.5 text-sm font-medium text-cyan-300 transition hover:bg-cyan-500/20 disabled:opacity-50"
        >
          <RefreshCw className={`h-4 w-4 ${loading ? 'animate-spin' : ''}`} />
          Refresh
        </button>
      </div>

      {error && (
        <GlassPanel className="border-rose-500/40 bg-rose-500/10">
          <p className="text-sm text-rose-300">{error}</p>
        </GlassPanel>
      )}

      {loading && !summary ? (
        <LoadingSkeleton rows={5} />
      ) : (
        <>
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <MetricCard
                label="Dataset Rows"
                value={
                  summary?.total_rows !== undefined
                    ? summary.total_rows.toLocaleString()
                    : 'N/A'
                }
              icon={Database}
            />
            <MetricCard
                label="Unique Events"
                value={
                  summary?.total_events !== undefined
                    ? summary.total_events.toLocaleString()
                    : 'N/A'
                }
            />
            <MetricCard
                label="Dataset Columns"
                value={
                  summary?.feature_count !== undefined ? summary.feature_count : 'N/A'
                }
            />
            <GlassPanel className="flex flex-col justify-between">
              <span className="text-xs uppercase tracking-wider text-slate-400">
                Validation Status
              </span>
              <div className="mt-2">
                {validation?.available ? (
                  <StatusBadge
                    variant={validation.passed ? 'success' : 'warning'}
                    label={validation.passed ? 'Passed' : 'Warnings / Failed'}
                  />
                ) : (
                  <StatusBadge variant="danger" label="Unavailable" />
                )}
              </div>
            </GlassPanel>
          </div>

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <GlassPanel>
              <h2 className="mb-4 text-sm font-semibold text-white">Validation Checks</h2>
              {validation?.checks && validation.checks.length > 0 ? (
                <div className="space-y-2">
                  {validation.checks.map((chk, idx) => (
                    <div
                      key={idx}
                      className="flex items-start justify-between gap-3 rounded-lg border border-slate-800 bg-slate-900/50 p-3"
                    >
                      <div className="flex items-start gap-2.5">
                        {chk.status === 'pass' ? (
                          <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-400" />
                        ) : chk.status === 'warn' ? (
                          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
                        ) : (
                          <XCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
                        )}
                        <div>
                          <p className="text-sm font-medium text-slate-200">{chk.name}</p>
                          <p className="text-xs text-slate-400">{chk.detail}</p>
                        </div>
                      </div>
                      <StatusBadge
                        variant={
                          chk.status === 'pass'
                            ? 'success'
                            : chk.status === 'warn'
                            ? 'warning'
                            : 'danger'
                        }
                        label={chk.status.toUpperCase()}
                      />
                    </div>
                  ))}
                </div>
              ) : (
                <p className="text-sm text-slate-400">
                  {validation?.message || 'No validation checks available.'}
                </p>
              )}
            </GlassPanel>

            <GlassPanel>
              <h2 className="mb-4 text-sm font-semibold text-white">Top Missingness Columns (%)</h2>
              {validation?.missingness_top && validation.missingness_top.length > 0 ? (
                <div className="h-72 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={validation.missingness_top}
                      layout="vertical"
                      margin={{ top: 5, right: 20, left: 30, bottom: 5 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                      <XAxis type="number" stroke="#94a3b8" fontSize={12} unit="%" />
                      <YAxis
                        type="category"
                        dataKey="column"
                        stroke="#94a3b8"
                        fontSize={11}
                        width={130}
                      />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: '#0B1424',
                          borderColor: '#1e293b',
                          color: '#f8fafc',
                        }}
                      />
                      <Bar dataKey="missing_pct" name="Missing %" fill="#FFB547" radius={[0, 4, 4, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <p className="text-sm text-slate-400">No missingness breakdown available.</p>
              )}
            </GlassPanel>
          </div>

          <GlassPanel>
            <h2 className="mb-4 text-sm font-semibold text-white">Dataset Schema</h2>
            {validation?.schema_columns && validation.schema_columns.length > 0 ? (
              <DataTable
                rowKey={(row) => row.name}
                columns={[
                  { key: 'name', header: 'Column' },
                  { key: 'dtype', header: 'Data Type' },
                  {
                    key: 'non_null_pct',
                    header: 'Non-Null %',
                    render: (row) =>
                      row.non_null_pct !== undefined ? `${row.non_null_pct.toFixed(1)}%` : 'N/A',
                  },
                ]}
                data={validation.schema_columns}
              />
            ) : (
              <p className="text-sm text-slate-400">Schema information unavailable.</p>
            )}
          </GlassPanel>
        </>
      )}
    </div>
  );
};

export default DatasetExplorer;
