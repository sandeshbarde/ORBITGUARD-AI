"""SYNTHETIC TEST FIXTURES ONLY — never used as real ESA CDM data.

Provides deterministic synthetic Conjunction Data Message (CDM) DataFrames
for unit, integration, and validation tests in OrbitGuard AI.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_synthetic_cdm_df(
    n_events: int = 20,
    cdms_per_event: int = 4,
    seed: int = 42,
    include_nulls: bool = False,
) -> pd.DataFrame:
    """Generate a deterministic synthetic CDM DataFrame for testing.

    All values are synthetic and clearly labeled for test isolation.
    """
    rng = np.random.default_rng(seed)
    rows: list[dict[str, float | int]] = []

    for event_idx in range(n_events):
        event_id = 1000 + event_idx
        base_miss = float(rng.uniform(50.0, 15000.0))
        base_speed = float(rng.uniform(1000.0, 15000.0))
        base_risk = float(np.clip(-np.log10(max(base_miss, 1.0)) - rng.uniform(0.5, 4.0), -10.0, -1.0))

        tca_steps = np.sort(rng.uniform(0.1, 7.0, size=cdms_per_event))[::-1]
        for step_idx, tca in enumerate(tca_steps):
            miss_dist = max(5.0, base_miss + float(rng.normal(0.0, 20.0)))
            rel_speed = max(100.0, base_speed + float(rng.normal(0.0, 50.0)))
            t_sig_r = float(rng.uniform(5.0, 120.0))
            t_sig_t = float(rng.uniform(10.0, 400.0))
            t_sig_n = float(rng.uniform(5.0, 150.0))
            c_sig_r = float(rng.uniform(5.0, 150.0))
            c_sig_t = float(rng.uniform(10.0, 500.0))
            c_sig_n = float(rng.uniform(5.0, 180.0))

            risk = float(np.clip(base_risk + 0.05 * step_idx + float(rng.normal(0.0, 0.15)), -12.0, 0.0))

            row: dict[str, float | int] = {
                "event_id": event_id,
                "time_to_tca": float(tca),
                "risk": risk,
                "miss_distance": miss_dist,
                "relative_speed": rel_speed,
                "t_sigma_r": t_sig_r,
                "t_sigma_t": t_sig_t,
                "t_sigma_n": t_sig_n,
                "c_sigma_r": c_sig_r,
                "c_sigma_t": c_sig_t,
                "c_sigma_n": c_sig_n,
                "t_j2k_sma": float(7000.0 + rng.normal(0.0, 50.0)),
                "t_j2k_ecc": float(rng.uniform(0.0001, 0.02)),
                "t_j2k_inc": float(rng.uniform(20.0, 98.0)),
                "c_j2k_sma": float(7000.0 + rng.normal(0.0, 50.0)),
                "c_j2k_ecc": float(rng.uniform(0.0001, 0.02)),
                "c_j2k_inc": float(rng.uniform(20.0, 98.0)),
            }
            if include_nulls and event_idx % 5 == 0 and step_idx == 0:
                row["t_sigma_t"] = float("nan")
            rows.append(row)

    return pd.DataFrame(rows)
