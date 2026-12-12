import React, { useEffect, useState, useCallback } from 'react';
import { Search, ChevronLeft, ChevronRight, AlertTriangle } from 'lucide-react';
import { DataTable, GlassPanel, LoadingSkeleton, StatusBadge, type DataTableColumn } from '../components';
import { api } from '../services/api';
import { useAppStore } from '../store/useAppStore';
import type { ConjunctionEvent } from '../types/orbitguard';

export const ConjunctionAnalysis: React.FC = () => {
  const { selectedEventId, setSelectedEventId } = useAppStore();
  const [events, setEvents] = useState<ConjunctionEvent[]>([]);
  const [total, setTotal] = useState(0);
  const [page, setPage] = useState(1);
  const pageSize = 12;
  const [search, setSearch] = useState('');
  const [sortBy, setSortBy] = useState('risk');
  const [sortDir, setSortDir] = useState<'asc' | 'desc'>('desc');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [detail, setDetail] = useState<ConjunctionEvent | null>(null);

  const loadEvents = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.events({
        page,
        page_size: pageSize,
        search: search.trim() || undefined,
        sort_by: sortBy,
        sort_dir: sortDir,
      });
      setEvents(res.events ?? []);
      setTotal(res.total ?? 0);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load conjunction events');
    } finally {
      setLoading(false);
    }
  }, [page, search, sortBy, sortDir]);

  useEffect(() => {
    void loadEvents();
  }, [loadEvents]);

  useEffect(() => {
    if (!selectedEventId) {
      setDetail(null);
      return;
    }
    api
      .eventDetail(selectedEventId)
      .then((res) => setDetail(res.event ?? null))
      .catch(() => setDetail(null));
  }, [selectedEventId]);

  const columns: DataTableColumn<ConjunctionEvent>[] = [
    {
      key: 'event_id',
      header: 'Event ID',
      render: (row) => <span className="font-mono text-cyan-300">#{String(row.event_id)}</span>,
    },
    {
      key: 'time_to_tca',
      header: 'Time to TCA (h)',
      render: (row) =>
        row.time_to_tca !== undefined ? Number(row.time_to_tca).toFixed(2) : '—',
    },
    {
      key: 'miss_distance',
      header: 'Miss Distance (m)',
      render: (row) =>
        row.miss_distance !== undefined ? Number(row.miss_distance).toFixed(1) : '—',
    },
    {
      key: 'relative_speed',
      header: 'Rel. Speed (m/s)',
      render: (row) =>
        row.relative_speed !== undefined ? Number(row.relative_speed).toFixed(1) : '—',
    },
    {
      key: 'risk',
      header: 'Log-Risk',
      render: (row) => {
        const val = row.risk !== undefined ? Number(row.risk) : null;
        if (val === null) return '—';
        const variant = val > -4 ? 'danger' : val > -6 ? 'warning' : 'success';
        return <StatusBadge variant={variant} label={val.toFixed(3)} />;
      },
    },
  ];

  const totalPages = Math.max(1, Math.ceil(total / pageSize));

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-100">
            Conjunction Analysis
          </h1>
          <p className="text-sm text-slate-400">
            Searchable, sortable CDM event catalog with detailed conjunction inspection.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <div className="relative">
            <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-400" />
            <input
              type="text"
              value={search}
              onChange={(e) => {
                setPage(1);
                setSearch(e.target.value);
              }}
              placeholder="Search event ID..."
              className="rounded-lg border border-slate-700 bg-slate-900/90 py-2 pl-9 pr-3 text-sm text-slate-100 placeholder-slate-500 focus:border-cyan-400 focus:outline-none"
            />
          </div>

          <select
            value={`${sortBy}:${sortDir}`}
            onChange={(e) => {
              const [col, dir] = e.target.value.split(':');
              setSortBy(col);
              setSortDir(dir as 'asc' | 'desc');
            }}
            className="rounded-lg border border-slate-700 bg-slate-900/90 px-3 py-2 text-sm text-slate-100 focus:border-cyan-400 focus:outline-none"
          >
            <option value="risk:desc">Highest Risk</option>
            <option value="risk:asc">Lowest Risk</option>
            <option value="miss_distance:asc">Smallest Miss Distance</option>
            <option value="time_to_tca:asc">Soonest TCA</option>
          </select>
        </div>
      </div>

      {error && (
        <GlassPanel className="border-rose-500/40 bg-rose-950/20 p-4 text-sm text-rose-300">
          <div className="flex items-center gap-2">
            <AlertTriangle className="h-4 w-4" />
            <span>{error}</span>
          </div>
        </GlassPanel>
      )}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <GlassPanel className="p-4 lg:col-span-2">
          {loading ? (
            <LoadingSkeleton className="h-80 w-full" />
          ) : (
            <>
              <DataTable
                columns={columns}
                data={events}
                rowKey={(row, idx) => String(row.event_id ?? idx)}
                onRowClick={(row) => setSelectedEventId(row.event_id)}
                emptyMessage="No conjunction events found."
              />
              <div className="mt-4 flex items-center justify-between text-xs text-slate-400">
                <span>
                  Page {page} of {totalPages} ({total.toLocaleString()} events)
                </span>
                <div className="flex items-center gap-2">
                  <button
                    disabled={page <= 1}
                    onClick={() => setPage((p) => Math.max(1, p - 1))}
                    className="rounded border border-slate-700 p-1.5 hover:bg-slate-800 disabled:opacity-40"
                  >
                    <ChevronLeft className="h-4 w-4" />
                  </button>
                  <button
                    disabled={page >= totalPages}
                    onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
                    className="rounded border border-slate-700 p-1.5 hover:bg-slate-800 disabled:opacity-40"
                  >
                    <ChevronRight className="h-4 w-4" />
                  </button>
                </div>
              </div>
            </>
          )}
        </GlassPanel>

        <GlassPanel className="p-5">
          <h2 className="mb-3 text-base font-semibold text-slate-100">
            Event Detail
          </h2>
          {detail ? (
            <div className="space-y-3 text-sm">
              <div className="flex items-center justify-between border-b border-slate-800 pb-2">
                <span className="text-slate-400">Event ID</span>
                <span className="font-mono text-cyan-300">#{String(detail.event_id)}</span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-slate-400">Log-Risk</span>
                <span className="font-mono text-slate-100">
                  {detail.risk !== undefined ? Number(detail.risk).toFixed(4) : '—'}
                </span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-slate-400">Max Risk Est.</span>
                <span className="font-mono text-slate-100">
                  {detail.max_risk_estimate !== undefined
                    ? Number(detail.max_risk_estimate).toFixed(4)
                    : '—'}
                </span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-slate-400">Miss Distance</span>
                <span className="font-mono text-slate-100">
                  {detail.miss_distance !== undefined
                    ? `${Number(detail.miss_distance).toFixed(2)} m`
                    : '—'}
                </span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-slate-400">Relative Speed</span>
                <span className="font-mono text-slate-100">
                  {detail.relative_speed !== undefined
                    ? `${Number(detail.relative_speed).toFixed(2)} m/s`
                    : '—'}
                </span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-slate-400">Geocentric Lat.</span>
                <span className="font-mono text-slate-100">
                  {detail.geocentric_latitude !== undefined
                    ? `${Number(detail.geocentric_latitude).toFixed(2)}°`
                    : '—'}
                </span>
              </div>
            </div>
          ) : (
            <p className="text-sm text-slate-400">
              Select a conjunction event from the table to inspect its parameters.
            </p>
          )}
        </GlassPanel>
      </div>
    </div>
  );
};
