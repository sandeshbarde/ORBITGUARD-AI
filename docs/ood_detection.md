# Out-of-Distribution (OOD) Detection

ORBITGUARD AI monitors incoming Conjunction Data Messages (CDMs) for distribution shifts and anomalous orbital regimes. When an input is flagged as OOD, the system issues an **abstention / human-review warning**.

## Implemented Components (`src/orbitguard/ood/`)

| Symbol | Module | Role |
| :--- | :--- | :--- |
| `MahalanobisOOD` | `mahalanobis.py` | Computes Mahalanobis distance in standardized feature space against the training distribution. |
| `IsolationForestOOD` | `isolation_forest.py` | Tree-based anomaly detection for non-linear multivariate outliers. |
| `compute_psi`, `compute_ks_test`, `compute_feature_drift_report` | `feature_drift.py` | Population Stability Index (PSI) and Kolmogorov-Smirnov (KS) two-sample drift tests. |
| `DistributionMonitor` | `distribution_monitor.py` | Tracks batch-level feature drift over time. |
| `UnifiedOODDetector`, `OODStatus` | `detector.py` | Combines Mahalanobis and Isolation Forest scores into a unified OOD decision (`is_ood`, `score`, `reason`). |
| `generate_ood_report`, `save_ood_report` | `ood_report.py` | Generates and saves OOD/drift reports. |

## CLI Usage

```powershell
python scripts/detect_ood.py
```

Thresholds and detector parameters are configured in `configs/ood_config.yaml`.
