"""Bounded in-memory request metrics for local performance diagnostics."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import UTC, datetime
from threading import Lock
from typing import Any

import psutil


@dataclass(frozen=True)
class RequestSample:
    route: str
    status_code: int
    duration_ms: float
    response_bytes: int | None


class RequestMetrics:
    def __init__(self, sample_limit: int = 256) -> None:
        self._samples: deque[RequestSample] = deque(maxlen=sample_limit)
        self._active_requests = 0
        self._lock = Lock()
        self._process = psutil.Process()
        self._process.cpu_percent(interval=None)

    def begin(self) -> None:
        with self._lock:
            self._active_requests += 1

    def finish(
        self,
        route: str,
        status_code: int,
        duration_ms: float,
        response_bytes: int | None,
        *,
        record: bool = True,
    ) -> None:
        with self._lock:
            self._active_requests = max(0, self._active_requests - 1)
            if record:
                self._samples.append(
                    RequestSample(route, status_code, duration_ms, response_bytes)
                )

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            samples = tuple(self._samples)
            active_requests = self._active_requests

        grouped: dict[str, list[RequestSample]] = defaultdict(list)
        for sample in samples:
            grouped[sample.route].append(sample)

        endpoints = []
        for route, route_samples in grouped.items():
            known_sizes = [
                sample.response_bytes
                for sample in route_samples
                if sample.response_bytes is not None
            ]
            failures = sum(sample.status_code >= 400 for sample in route_samples)
            endpoints.append(
                {
                    "route": route,
                    "request_count": len(route_samples),
                    "average_duration_ms": round(
                        sum(sample.duration_ms for sample in route_samples) / len(route_samples),
                        2,
                    ),
                    "max_duration_ms": round(
                        max(sample.duration_ms for sample in route_samples), 2
                    ),
                    "failure_rate_percent": round(100 * failures / len(route_samples), 2),
                    "average_response_bytes": (
                        round(sum(known_sizes) / len(known_sizes), 1)
                        if known_sizes
                        else None
                    ),
                }
            )
        endpoints.sort(key=lambda endpoint: endpoint["average_duration_ms"], reverse=True)

        failure_count = sum(sample.status_code >= 400 for sample in samples)
        known_sizes = [
            sample.response_bytes
            for sample in samples
            if sample.response_bytes is not None
        ]
        try:
            process_cpu_percent = self._process.cpu_percent(interval=None)
            process_memory_mb = self._process.memory_info().rss / (1024 * 1024)
        except psutil.Error:
            process_cpu_percent = None
            process_memory_mb = None

        return {
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "sample_count": len(samples),
            "failed_request_count": failure_count,
            "failure_rate_percent": (
                round(100 * failure_count / len(samples), 2) if samples else None
            ),
            "average_response_ms": (
                round(sum(sample.duration_ms for sample in samples) / len(samples), 2)
                if samples
                else None
            ),
            "average_response_bytes": (
                round(sum(known_sizes) / len(known_sizes), 1) if known_sizes else None
            ),
            "active_requests": active_requests,
            "slowest_endpoints": endpoints[:5],
            "process_cpu_percent": (
                round(process_cpu_percent, 2) if process_cpu_percent is not None else None
            ),
            "process_memory_mb": (
                round(process_memory_mb, 2) if process_memory_mb is not None else None
            ),
        }


request_metrics = RequestMetrics()
