# Data Dictionary (ESA CDM Dataset)

ORBITGUARD AI operates on Conjunction Data Messages (CDMs) from the ESA Collision Avoidance Challenge dataset.

## Core Identifiers & Target

| Column | Type | Description | Role |
| :--- | :--- | :--- | :--- |
| `event_id` | `int` / `str` | Unique identifier for a conjunction event (multiple CDMs may share an `event_id`). | Grouping key for train/val/test splits (prevents leakage). |
| `mission_id` | `int` / `str` | Identifier for the protected spacecraft mission. | Metadata / filtering. |
| `time_to_tca` | `float` | Time remaining until Time of Closest Approach (days). | Predictor & temporal ordering. |
| `risk` | `float` | Target variable: $\log_{10}(P_c)$, where $P_c$ is collision probability. | **Target only** — strictly excluded from predictors. |

## Orbital & Conjunction Geometry Features

| Column | Description |
| :--- | :--- |
| `miss_distance` | Predicted minimum separation distance between target and chaser at TCA (meters). |
| `relative_speed` | Magnitude of relative velocity at TCA (m/s). |
| `relative_position_r`, `_t`, `_n` | Relative position components in the Radial, Transverse, Normal (RTN) frame (meters). |
| `relative_velocity_r`, `_t`, `_n` | Relative velocity components in the RTN frame (m/s). |
| `t_sigma_r`, `t_sigma_t`, `t_sigma_n` | Target position 1-sigma uncertainties in RTN (meters). |
| `c_sigma_r`, `c_sigma_t`, `c_sigma_n` | Chaser position 1-sigma uncertainties in RTN (meters). |
| `t_cr_r`, `t_ct_r`, `t_ct_t`, `t_cn_r`, `t_cn_t`, `t_cn_n` | Target position covariance correlation/off-diagonal terms. |
| `c_cr_r`, `c_ct_r`, `c_ct_t`, `c_cn_r`, `c_cn_t`, `c_cn_n` | Chaser position covariance correlation/off-diagonal terms. |

## Space Weather & Physical Parameters

| Column | Description |
| :--- | :--- |
| `c_object_type` | Chaser object type (e.g., `DEBRIS`, `PAYLOAD`, `ROCKET BODY`, `UNKNOWN`). |
| `t_rcs_estimate`, `c_rcs_estimate` | Radar Cross Section (RCS) estimates ($m^2$). |
| `t_h_apo`, `t_h_per`, `c_h_apo`, `c_h_per` | Apogee and perigee altitudes (km). |
| `t_j2k_inc`, `c_j2k_inc` | Orbital inclination in J2000 frame (degrees). |
| `t_j2k_ecc`, `c_j2k_ecc` | Orbital eccentricity. |
| `F10.7`, `AP` | Solar flux index (F10.7) and geomagnetic index (Ap). |

> **Note**: Exact predictor selection and excluded columns are governed by `configs/features.yaml` and `get_predictor_columns()` in `src/orbitguard/data/preprocessing.py`.
