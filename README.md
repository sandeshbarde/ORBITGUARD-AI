# ORBITGUARD AI

**CPU-First Probabilistic Space Collision Avoidance & Uncertainty-Aware Decision Support**

ORBITGUARD AI is an aerospace-grade, CPU-first machine learning and decision-support system built for the ESA Collision Avoidance Challenge dataset (Conjunction Data Messages, CDMs). It estimates collision risk (`risk` = $\log_{10} P_c$), decomposes predictive uncertainty (epistemic vs. aleatoric), calibrates confidence intervals, flags Out-of-Distribution (OOD) conjunctions, and compares hypothetical maneuver options using expected cost $J(a) = C_c \cdot P_c(a) + C_m(a) + C_{\text{mission}}(a)$.

> **Safety & Integrity Guarantees**
> - **No Data Fabrication**: Never invents orbital parameters or silently imputes missing CDM values.
> - **No Target Leakage**: `risk` is strictly excluded from predictors; all train/validation/test splits are grouped by `event_id`.
> - **Advisory Only**: Never auto-executes maneuvers; OOD predictions trigger abstention/human-review alerts.

---

## Windows 11 PowerShell Installation & Setup

Tested on **Windows 11**, **Python 3.11**, **CPU-only**, **8 GB RAM**. See [docs/WINDOWS_11_SETUP.md](docs/WINDOWS_11_SETUP.md) for VS Code and 8 GB RAM optimization details.

```powershell
cd "C:\Users\<your-user>\OneDrive\Desktop\ORBITGUARD AI"
python -m venv .venv
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-dev.txt
pip install -e .
```

---

## Execution Guide

### 1. Validate Dataset & Schema
```powershell
python scripts/validate_dataset.py
```

### 2. Train & Evaluate Models
```powershell
python scripts/train.py
python scripts/train_uncertainty.py
python scripts/evaluate.py
python scripts/evaluate_uncertainty.py
python scripts/calibrate_risk.py
python scripts/detect_ood.py
```

### 3. Launch the Mission Control Dashboard
```powershell
python scripts/run_dashboard.py
```
Or directly via Streamlit:
```powershell
streamlit run dashboard/app.py
```

#### Dashboard Pages (`dashboard/pages/`)
1. **Overview**: Dataset validation status, model training status, latest prediction, uncertainty & OOD summary.
2. **ESA Dataset Explorer**: Browse CDM records, filter by `event_id`, inspect missingness and distributions.
3. **Collision Risk Prediction**: Run trained models on selected conjunction events and inspect predicted $\log_{10}(P_c)$.
4. **3D Orbit Visualization**: Interactive 3D Earth, satellite trajectories, closest approach, TCA, miss distance, and covariance ellipsoids.
5. **Bayesian Uncertainty Analysis**: Epistemic vs. aleatoric uncertainty decomposition and prediction intervals.
6. **Risk Calibration**: Calibration curves, residual distributions, interval coverage, and risk-range diagnostics.
7. **OOD Detection**: OOD status, score, feature drift, and reliability warnings.
8. **Hypothetical Maneuver Support**: Advisory-only what-if miss-distance & trajectory comparison.
9. **Model Performance**: Actual recorded MAE, RMSE, $R^2$, Spearman, training time, and memory usage.

### 4. Run Unit Tests
```powershell
pytest -v
```

---

## 4D WebGL Conjunction Viewer

An interactive 4D (3D space + time) relative-motion conjunction viewer built with React Three Fiber and Three.js (`frontend/src/viewer4d/`), integrated into `EarthExplorer` under the **4D RTN Conjunction Viewer** mode tab.

### How to Run

```powershell
cd frontend
npm.cmd install
npm.cmd run dev
```

Open the local Vite URL (default `http://localhost:5173`) and select the **4D RTN Conjunction Viewer** tab.

To run type-checking, unit tests, and the Playwright smoke test:

```powershell
cd frontend
npx.cmd tsc --noEmit
npx.cmd vitest run
npx.cmd playwright test tests/viewer4d.spec.ts
```

### Data Format

The viewer consumes ESA Conjunction Data Message (CDM) parameters in the **Radial–Transverse–Normal (RTN)** relative frame:

- `miss_distance` (m)
- `relative_position_r`, `relative_position_t`, `relative_position_n` (m)
- `relative_velocity_r`, `relative_velocity_t`, `relative_velocity_n` (m/s)
- `t_sigma_r`, `t_sigma_t`, `t_sigma_n` and `c_sigma_r`, `c_sigma_t`, `c_sigma_n` (1-sigma position uncertainties in m; sentinel values `>= 1e6` are masked to `null`)
- `time_to_tca` (days)
- `risk` (reported $\log_{10} P_c$, displayed as reported, not a model prediction)

### Limitations

- **Relative RTN Frame Only**: Renders target at `[0, 0, 0]` and chaser along `r0 + v_rel * (t - t_tca)` using linear relative motion; does not render Earth or absolute inertial orbits.
- **Amplified Covariance Ellipsoids**: Covariance ellipsoids are visually amplified by default (labelled *"amplified, not true size"*) unless the true-scale toggle is enabled.
- **Research Prototype**: Intended for research and exploratory visualization only, not for operational collision avoidance.

## Cesium Earth Mission Control

The React Earth Explorer integrates a NASA GIBS Earth globe, CelesTrak active TLE catalogue, SGP4 propagation, UTC playback, and a selected-satellite Three.js model preview. The existing 4D RTN viewer remains available. Satellite locations are marked **PROPAGATED**, source snapshots **LIVE/CACHED**, static imagery and conjunction research records **HISTORICAL**. Historical conjunction records are not placed on Earth because the dataset lacks absolute TCA timestamps and NORAD IDs.

See [docs/mission_control.md](docs/mission_control.md) for Windows PowerShell setup, run commands, API routes, test commands, data provenance, and current limitations.

---

## Project Structure
```text
ORBITGUARD AI/
├── configs/                # YAML configs (config.yaml, features.yaml, model_config.yaml, ...)
├── dashboard/              # Streamlit mission-control UI, pages, components & services
├── data/                   # raw/, interim/, processed/, external/
├── docs/                   # Comprehensive technical & deployment documentation
├── logs/                   # Runtime logs
├── models/                 # Saved model artifacts
├── notebooks/              # 01_dataset_exploration.ipynb .. 05_model_evaluation.ipynb
├── reports/                # Validation, calibration, and evaluation reports
├── scripts/                # CLI training, evaluation, calibration, OOD & dashboard scripts
├── src/orbitguard/         # Core Python package
└── tests/                  # Pytest unit & integration test suite
```

---

## Documentation Index

- **Architecture & Methodology**: [architecture.md](docs/architecture.md) | [methodology.md](docs/methodology.md) | [experimental_protocol.md](docs/experimental_protocol.md) | [limitations.md](docs/limitations.md)
- **Data & Validation**: [data_dictionary.md](docs/data_dictionary.md) | [dataset_validation.md](docs/dataset_validation.md)
- **Modeling & Reliability**: [machine_learning.md](docs/machine_learning.md) | [bayesian_uncertainty.md](docs/bayesian_uncertainty.md) | [calibration.md](docs/calibration.md) | [ood_detection.md](docs/ood_detection.md)
- **Visualization & UI**: [orbit_visualization.md](docs/orbit_visualization.md) | [dashboard_guide.md](docs/dashboard_guide.md)
- **3D/4D Mission Control**: [mission_control.md](docs/mission_control.md)
- **Setup, API & Ops**: [WINDOWS_11_SETUP.md](docs/WINDOWS_11_SETUP.md) | [DEPLOYMENT_GUIDE.md](docs/DEPLOYMENT_GUIDE.md) | [api_reference.md](docs/api_reference.md) | [troubleshooting.md](docs/troubleshooting.md)

---

## Contributing, Security & License

- **Contributing**: See [CONTRIBUTING.md](CONTRIBUTING.md)
- **Changelog**: See [CHANGELOG.md](CHANGELOG.md)
- **Security**: See [SECURITY.md](SECURITY.md)
- **License**: [MIT License](LICENSE)
