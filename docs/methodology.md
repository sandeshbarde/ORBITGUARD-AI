# Methodology

ORBITGUARD AI formulates spacecraft collision risk assessment as **uncertainty-aware continuous regression** of $\log_{10}(P_c)$ (`risk`), paired with **post-hoc calibration**, **Out-of-Distribution (OOD) detection**, and **expected-cost maneuver decision support**.

## 1. Problem Formulation

- **Target**: $y = \log_{10}(P_c) \in (-\infty, 0]$.
- **Event-Level Grouping**: Each conjunction event has a unique `event_id` with multiple time-ordered CDMs (`time_to_tca`). All splits (`split_by_event_id`, `event_level_split`, `iter_event_kfold`) group strictly by `event_id` to prevent temporal or event leakage.
- **No Data Fabrication**: Missing CDM values are never silently invented; missingness is tracked explicitly.

## 2. Predictive Modeling & Uncertainty Decomposition

Point predictions alone are insufficient for safety-critical orbital operations. ORBITGUARD AI decomposes total predictive variance into:

$$\sigma_{\text{total}}^2(x) = \sigma_{\text{epistemic}}^2(x) + \sigma_{\text{aleatoric}}^2(x)$$

- **Epistemic Uncertainty** ($\sigma_{\text{epistemic}}$): Model uncertainty due to limited training data, estimated via Bayesian Ridge posterior variance (`BayesianRidgeUncertaintyRegressor`) or Bootstrap Ensemble variance (`BootstrapEnsembleUncertaintyRegressor`).
- **Aleatoric Uncertainty** ($\sigma_{\text{aleatoric}}$): Irreducible data/measurement noise, estimated via homoscedastic residual variance (`estimate_homoscedastic_aleatoric_std`).

## 3. Calibration & Conformal Intervals

- **Isotonic Calibration** (`IsotonicRiskCalibrator`): Aligns predicted risk with empirical risk levels.
- **Split Conformal Prediction** (`SplitConformalRegressor`): Provides distribution-free, finite-sample coverage guarantees for prediction intervals.

## 4. Out-of-Distribution (OOD) Detection

Before trusting any prediction, `UnifiedOODDetector` evaluates:
- **Mahalanobis Distance** (`MahalanobisOOD`): Distance in standardized feature space.
- **Isolation Forest** (`IsolationForestOOD`): Anomaly score for non-linear/multivariate outliers.
- **Feature Drift** (`compute_psi`, `compute_ks_test`): Population Stability Index and Kolmogorov-Smirnov tests.

If an input is flagged as OOD, ORBITGUARD AI surfaces an explicit **abstention / human-review warning**.

## 5. Advisory Maneuver Decision Support

In `src/orbitguard/decision/maneuver_support.py`, candidate maneuver scenarios $a$ are compared using expected cost:

$$J(a) = C_c \cdot P_c(a) + C_m(a) + C_{\text{mission}}(a)$$

where $C_c$ is collision consequence cost, $C_m(a)$ is maneuver fuel/operational cost, and $C_{\text{mission}}(a)$ is mission-impact cost. All outputs are **strictly advisory**.
