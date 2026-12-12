# A Covariance-Aware Bayesian Framework for Satellite Collision Risk Prediction, Uncertainty Calibration, and Risk-Aware Maneuver Decision Support

**Project**: ORBITGUARD AI  
**Target Venue**: *Acta Astronautica* / *Journal of Guidance, Control, and Dynamics* / *Advances in Space Research*  
**Status**: Pre-evaluation methodological & architectural manuscript (experimental results marked *Not yet evaluated* per strict results policy).

---

## 1. Title & Metadata

- **Title**: A Covariance-Aware Bayesian Framework for Satellite Collision Risk Prediction, Uncertainty Calibration, and Risk-Aware Maneuver Decision Support
- **Keywords**: Satellite Collision Avoidance, Conjunction Data Messages (CDM), Bayesian Uncertainty Quantification, Conformal Prediction, Out-of-Distribution Detection, Covariance Realism, Maneuver Decision Support

---

## 2. Abstract

The proliferation of resident space objects in Low Earth Orbit (LEO) has elevated conjunction assessment and collision avoidance from an occasional operational task to a continuous, high-stakes decision problem. Machine learning models trained on historical Conjunction Data Messages (CDMs) offer a promising avenue for forecasting conjunction risk evolution, yet operational adoption remains constrained by uncalibrated point predictions, data leakage across multi-CDM events, distribution shift between training and operational regimes, and incomplete covariance information.

We present **ORBITGUARD AI**, a covariance-aware Bayesian and conformal framework for satellite collision risk prediction, uncertainty calibration, out-of-distribution (OOD) detection, and risk-aware maneuver decision support. Our methodology explicitly distinguishes between five oft-conflated quantities: (i) ESA $\log_{10}(\text{risk})$ labels, (ii) model-predicted $\log_{10}(\text{risk})$, (iii) verified physical collision probability ($P_c$), (iv) simulated Monte Carlo outcomes, and (v) observed physical collisions. We enforce strict event-level data splitting to prevent temporal and event-identity leakage, analyze the implications of ESA test-set high-risk enrichment, and examine the assumptions underlying conformal prediction under covariate shift. Experimental evaluation of the implemented pipeline is currently **Not yet evaluated**; we provide the complete experimental protocol and pending evaluation tables required to benchmark the framework on the ESA Collision Avoidance Challenge dataset.

---

## 3. Keywords

Space Situational Awareness (SSA); Conjunction Data Message (CDM); Collision Probability; Bayesian Deep Learning; Conformal Prediction; Uncertainty Calibration; Out-of-Distribution Detection; Orbital Mechanics.

---

## 4. Introduction & Orbital Debris Context

The orbital environment in Low Earth Orbit (LEO) is experiencing exponential growth in active satellites and trackable debris, amplifying the risk of cascading collisions first theorized by Kessler and Cour-Palais (1978) [@kessler1978collision]. Satellite operators rely on Conjunction Data Messages (CDMs), standardized by the Consultative Committee for Space Data Systems (CCSDS) [@ccsds2013cdm], to assess close approaches between a primary spacecraft (target) and a secondary object (chaser).

For each conjunction event, multiple CDMs are issued sequentially over the days leading up to the Time of Closest Approach (TCA). Operators must decide whether to execute an avoidance maneuver—incurring propellant expenditure, mission interruption, and potential secondary conjunctions—or to accept the residual collision risk. Traditional physics-based collision probability ($P_c$) estimators [@foster1992parametric; @alfano2005numerical; @chan2008spacecraft] depend heavily on accurate state vectors and position/velocity covariance matrices, which are frequently unavailable, uncalibrated, or missing cross-covariance terms in operational feeds.

Machine learning approaches, catalyzed by the European Space Agency (ESA) Collision Avoidance Challenge [@uriot2022spacecraft], have demonstrated that data-driven models can forecast the evolution of conjunction risk from CDM time series. However, deploying point-estimate models in safety-critical astrodynamics without rigorous uncertainty quantification, calibration guarantees, and distribution-shift detection poses severe operational hazards. ORBITGUARD AI addresses this gap by integrating covariance-aware feature engineering, Bayesian uncertainty estimation, conformal prediction, OOD detection, and risk-aware maneuver decision support into a unified, reproducible architecture.

---

## 5. Problem Formulation & Scientific Distinctions

A central contribution of ORBITGUARD AI is the strict semantic and mathematical separation of five quantities that are frequently conflated in machine learning studies of spaceflight safety:

1. **ESA $\log_{10}(\text{risk})$ Labels ($y_{\text{ESA}}$)**: The target variable in the ESA Collision Avoidance Challenge dataset, representing the base-10 logarithm of the ESA-computed collision risk metric at the final available CDM prior to TCA.
2. **Predicted $\log_{10}(\text{risk})$ ($\hat{y}$)**: The output of a statistical or machine learning model trained to approximate $y_{\text{ESA}}$ from earlier CDMs in an event. A predicted log-risk is a statistical estimate of an upstream risk index, *not* a physical probability.
3. **Verified Physical Collision Probability ($P_c$)**: The physical probability of collision computed via 2D or 3D integration of the joint relative position probability density function over the combined hard-body radius (HBR) sphere [@foster1992parametric; @akella2000probability], conditioned on validated state vectors and calibrated covariance matrices.
4. **Simulated Outcomes**: Synthetic conjunction states, trajectories, or Monte Carlo collision counts generated under assumed dynamical and noise models. Simulated outcomes validate algorithmic behavior but do not constitute empirical orbital truth.
5. **Observed Collisions**: Actual physical impacts recorded in spaceflight operations. Because true collisions are exceedingly rare, supervised datasets like the ESA CDM corpus do not provide sufficient positive collision labels for direct empirical impact classification.

Conflating $\hat{y}$ with $P_c$ or with observed collision frequencies leads to miscalibrated maneuver thresholds and invalid safety claims. ORBITGUARD AI enforces this distinction across its data schemas, model outputs, uncertainty intervals, and decision-support interfaces.

---

## 6. Related Work

### 6.1 Orbital Conjunction Physics
Analytical and numerical methods for computing $P_c$ under short-term encounter assumptions were pioneered by Foster and Estes (1992) [@foster1992parametric], Akella and Alfriend (2000) [@akella2000probability], Alfano (2005, 2007) [@alfano2005numerical; @alfano2007review], and Chan (2008) [@chan2008spacecraft]. These methods project the 3D relative position covariance onto the 2D encounter plane orthogonal to the relative velocity vector, assuming linear relative motion and Gaussian position errors.

### 6.2 Machine Learning for Collision Avoidance
The ESA Collision Avoidance Challenge [@uriot2022spacecraft] established a benchmark for predicting final conjunction risk from sequences of CDMs. Tree-based gradient boosting methods such as XGBoost [@chen2016xgboost] and LightGBM [@ke2017lightgbm], alongside Random Forests [@breiman2001random], have proven competitive on tabular CDM features.

### 6.3 Bayesian Uncertainty, Calibration, and Conformal Prediction
Deep Ensembles [@lakshminarayanan2017simple] and Monte Carlo Dropout [@gal2016dropout] provide practical approximations to Bayesian predictive distributions. However, raw predictive variances are often miscalibrated [@guo2017calibration]. Proper scoring rules [@gneiting2007strictly] evaluate both sharpness and calibration. Distribution-free Conformal Prediction [@vovk2005algorithmic; @angelopoulos2023conformal] and Conformalized Quantile Regression (CQR) [@romano2019conformalized] offer finite-sample coverage guarantees under exchangeability, with extensions to covariate shift via weighted conformalization [@tibshirani2019conformal].

### 6.4 Out-of-Distribution Detection
In operational SSA, novel orbital regimes, solar-flux-driven drag anomalies, or sensor outages can produce inputs far from the training manifold. Isolation Forests [@liu2008isolation] and Mahalanobis distance in feature or latent space provide complementary, computationally lightweight OOD scores.

---

## 7. Dataset Description & Schema Analysis

The primary dataset is the ESA Collision Avoidance Challenge corpus [@uriot2022spacecraft], structured around CCSDS CDM records [@ccsds2013cdm]. Each row corresponds to a single CDM issued for a specific conjunction `event_id` at a given `time_to_tca` (days before closest approach). Key feature groups include:

- **Geometric & Kinematic**: Miss distance, relative speed, and relative position/velocity components in the Radial-Transverse-Normal (RTN) frame.
- **Covariance & Uncertainty**: Diagonal position/velocity standard deviations ($\sigma_r, \sigma_t, \sigma_n$) and available correlation/cross-term parameters for target and chaser.
- **Physical & Environmental**: Hard-body radius (HBR), object types, radar cross-section proxies, and space weather / atmospheric drag indicators.
- **Target**: `risk` ($\log_{10}$ collision risk).

---

## 8. Event-Level Splitting & Data Leakage Prevention

A critical methodological pitfall in CDM-based machine learning is **row-level random splitting**. Because a single conjunction `event_id` generates multiple CDMs (often 5 to 20+ messages) with highly correlated state and covariance features, random row-level splitting places CDMs from the same event in both training and validation/test sets. This causes severe data leakage and artificially inflated performance metrics.

ORBITGUARD AI enforces **strict event-level splitting** (`GroupKFold` / grouped train-calibration-test partitioning by `event_id`), ensuring that all CDMs belonging to a given conjunction event reside exclusively in one partition. Automated leakage tests in the validation suite verify zero `event_id` overlap across splits.

---

## 9. Distribution Shift & ESA Test-Set High-Risk Enrichment

In the ESA Collision Avoidance Challenge, the test set exhibits **high-risk enrichment** relative to the training set: a substantially higher proportion of test events have final $\log_{10}(\text{risk}) > -6.0$ (the typical operational maneuver threshold) [@uriot2022spacecraft]. This intentional enrichment reflects operational interest in high-risk conjunctions but introduces **label/covariate distribution shift** between training and test partitions.

Consequently:
1. Standard i.i.d. generalization bounds do not hold without accounting for shift.
2. Models trained on unadjusted training distributions may under-predict tail risk or exhibit degraded calibration in the high-risk regime.
3. OOD detection and shift-aware evaluation are essential before deploying any model to operational screening.

---

## 10. Covariance & Cross-Covariance Limitations in Operational CDMs

Operational CDMs frequently suffer from incomplete uncertainty reporting:
- **Missing Cross-Covariance**: While target and chaser position covariances ($\mathbf{C}_1, \mathbf{C}_2$) are typically reported in their respective RTN frames, cross-covariance between target and chaser (arising from shared atmospheric drag, solar radiation pressure, or common tracking-network biases) is rarely available.
- **Non-Positive-Definite Matrices**: Numerical rounding or missing off-diagonal elements can yield non-positive-definite covariance matrices, invalidating Cholesky decompositions and Mahalanobis distance calculations unless regularized.
- **Covariance Realism**: Reported covariances may be overly optimistic or conservative, leading to the well-known *dilution of probability* phenomenon [@alfano2007review], where inflating uncertainty artificially lowers $P_c$.

ORBITGUARD AI explicitly checks covariance positive-definiteness, applies eigenvalue clipping/regularization where necessary, and flags degraded covariance quality in both its physics module and 3D uncertainty ellipsoid visualizer.

---

## 11. Feature Engineering & Temporal Evolution Modeling

To capture conjunction dynamics without leaking future information, ORBITGUARD AI constructs causal, event-grouped features:
- **Kinematic & Geometric Ratios**: Mahalanobis miss distance, miss-distance-to-HBR ratio, and relative velocity magnitude.
- **Covariance Summary Statistics**: Trace, determinant (log-volume), and principal eigenvalues of the combined position covariance.
- **Temporal Evolution**: Lagged differences and rates of change ($\Delta \text{miss\_distance} / \Delta t$, $\Delta \text{risk} / \Delta t$) computed strictly from earlier CDMs within the same `event_id`.

---

## 12. Baseline & Tree-Based Predictive Models

ORBITGUARD AI benchmarks a progression of models:
1. **Persistence Baseline**: Predicting the target using the most recent available CDM's risk value.
2. **Linear / Ridge Regression**: Interpretable linear baseline on standardized features.
3. **Random Forest** [@breiman2001random]: Bagged decision trees providing robustness to nonlinearities.
4. **XGBoost** [@chen2016xgboost] & **LightGBM** [@ke2017lightgbm]: Gradient-boosted decision trees tuned for tabular CDM data.

---

## 13. Covariance-Aware Bayesian Uncertainty Quantification

Point predictions are insufficient for maneuver decisions. ORBITGUARD AI decomposes predictive uncertainty into:
- **Epistemic Uncertainty**: Model uncertainty arising from limited training data or novel conjunction geometries, estimated via Deep Ensembles [@lakshminarayanan2017simple] or Monte Carlo Dropout [@gal2016dropout].
- **Aleatoric Uncertainty**: Irreducible observation and process noise inherent in CDM measurements, modeled via heteroscedastic variance heads or quantile regression.

---

## 14. Uncertainty Calibration & Proper Scoring Rules

Raw uncertainty estimates from neural networks and ensembles are frequently miscalibrated [@guo2017calibration]. We evaluate calibration using:
- **Expected Calibration Error (ECE)** for high-risk classification probabilities ($P(\text{risk} > -6.0)$).
- **Negative Log-Likelihood (NLL)** and **Continuous Ranked Probability Score (CRPS)** as strictly proper scoring rules [@gneiting2007strictly].
- Post-hoc **Temperature Scaling** and **Isotonic Regression** fitted on the held-out event-level calibration split.

---

## 15. Conformal Prediction & Exchangeability Assumptions

To provide finite-sample coverage guarantees for $\log_{10}(\text{risk})$ intervals, ORBITGUARD AI applies **Split Conformal Prediction** and **Conformalized Quantile Regression (CQR)** [@romano2019conformalized; @angelopoulos2023conformal].

**Critical Assumption**: Standard conformal prediction guarantees marginal coverage $P(Y \in \hat{C}(X)) \ge 1 - \alpha$ *only under exchangeability* of calibration and test events. Under ESA test-set high-risk enrichment (Section 9), exchangeability is violated. Therefore, ORBITGUARD AI treats conformal intervals as nominal uncertainty bounds and pairs them with OOD detection and weighted conformalization considerations [@tibshirani2019conformal] to flag when exchangeability is likely violated.

---

## 16. Out-of-Distribution (OOD) Detection & Reliability Gating

ORBITGUARD AI implements a dual-detector OOD module:
1. **Mahalanobis Distance**: Measures distance from the training feature centroid using regularized inverse covariance.
2. **Isolation Forest** [@liu2008isolation]: Non-parametric anomaly score capturing nonlinear manifold deviations.

When an incoming CDM exceeds the OOD threshold, the system triggers a **reliability gate**, warning operators that both point predictions and conformal intervals may be unreliable.

---

## 17. Physics-Informed 2D/3D Collision Probability & Dilution of Probability

Alongside data-driven $\log_{10}(\text{risk})$ forecasting, ORBITGUARD AI includes a physics module (`src/orbitguard/physics/`) implementing 2D encounter-plane $P_c$ integration [@foster1992parametric; @alfano2005numerical]. This allows operators to compare ML-predicted log-risk against analytical $P_c$ and diagnose *dilution of probability* [@alfano2007review] when covariance inflation masks a genuinely close approach.

---

## 18. Risk-Aware Maneuver Decision Support & Cost-Benefit Tradeoffs

ORBITGUARD AI translates calibrated risk and uncertainty intervals into actionable maneuver recommendations by weighing:
- **Upper-Confidence Risk**: Using the upper conformal bound (e.g., 95% quantile) rather than the mean prediction for conservative safety screening.
- **Maneuver Cost**: Propellant $\Delta v$, mission downtime, and secondary conjunction risk.
- **OOD Status**: Escalating to human-in-the-loop astrodynamics review when OOD flags are active.

---

## 19. Interactive 3D Orbit & Conjunction Visualization Architecture

To support operator situational awareness, ORBITGUARD AI provides a Plotly-based 3D visualization engine (`src/orbitguard/visualization/`) rendering:
- 3D spherical Earth, equatorial reference plane, and coordinate axes.
- Target and chaser trajectories, TCA markers, and miss-distance vectors.
- Covariance uncertainty ellipsoids derived from eigenvalue/eigenvector decomposition.
- **Scientific Safeguard**: When actual inertial state vectors are absent from CDM records, the visualizer explicitly labels rendered geometries as *illustrative synthetic representations* rather than real orbital truth.

---

## 20. Experimental Protocol & Reproducibility Framework

All experiments are governed by `experiments/experiment_config.yaml` and tracked via `experiments/experiment_tracking.py`, recording:
- Unique `Experiment ID`, dataset version, feature configuration, model hyperparameters, random seed, training timestamp, validation strategy (event-level `GroupKFold`), metrics, runtime, and peak memory usage (targeting Windows 11, 8 GB RAM constraints).

---

## 21. Results & Comparative Evaluation

> **STRICT RESULTS POLICY**: No experimental runs have been executed in this repository yet (`models/` and `reports/` contain no trained artifacts or evaluation outputs). All metrics below are **Not yet evaluated.**

### 21.1 Model Performance Comparison (Pending)

| Model | MAE ($\log_{10}$ risk) | RMSE ($\log_{10}$ risk) | $R^2$ | High-Risk F1 ($\text{risk} > -6.0$) |
| :--- | :--- | :--- | :--- | :--- |
| Persistence Baseline | Not yet evaluated. | Not yet evaluated. | Not yet evaluated. | Not yet evaluated. |
| Ridge Regression | Not yet evaluated. | Not yet evaluated. | Not yet evaluated. | Not yet evaluated. |
| Random Forest | Not yet evaluated. | Not yet evaluated. | Not yet evaluated. | Not yet evaluated. |
| XGBoost | Not yet evaluated. | Not yet evaluated. | Not yet evaluated. | Not yet evaluated. |
| LightGBM | Not yet evaluated. | Not yet evaluated. | Not yet evaluated. | Not yet evaluated. |
| Bayesian / Ensemble | Not yet evaluated. | Not yet evaluated. | Not yet evaluated. | Not yet evaluated. |

*Required Experiment*: Execute `experiments/run_baselines.py` and `experiments/run_uncertainty.py` using event-level `GroupKFold` on the ESA CDM dataset.

### 21.2 Uncertainty Calibration & Conformal Coverage (Pending)

| Method | Empirical Coverage (90% Target) | Mean Interval Width | ECE | NLL |
| :--- | :--- | :--- | :--- | :--- |
| Uncalibrated Ensemble | Not yet evaluated. | Not yet evaluated. | Not yet evaluated. | Not yet evaluated. |
| Split Conformal Prediction | Not yet evaluated. | Not yet evaluated. | Not yet evaluated. | Not yet evaluated. |
| Conformalized Quantile Regression | Not yet evaluated. | Not yet evaluated. | Not yet evaluated. | Not yet evaluated. |

*Required Experiment*: Execute `experiments/run_calibration.py` on the held-out event-level calibration and test splits.

### 21.3 OOD Detection Performance (Pending)

| Detector | AUROC (In-Dist vs. Shifted) | FPR @ 95% TPR |
| :--- | :--- | :--- |
| Mahalanobis Distance | Not yet evaluated. | Not yet evaluated. |
| Isolation Forest | Not yet evaluated. | Not yet evaluated. |

*Required Experiment*: Execute `experiments/run_ood.py` comparing in-distribution validation events against high-risk enriched test events.

---

## 22. Ablation Studies & Sensitivity Analysis

Ablation studies evaluating (i) the impact of temporal lag features, (ii) covariance regularization strategies, and (iii) conformal coverage degradation under synthetic high-risk enrichment are **Not yet evaluated.** These will be executed via `experiments/compare_models.py` once baseline training completes.

---

## 23. Limitations, Threats to Validity & Operational Risks

1. **Unverified Experimental Performance**: All quantitative claims await execution of the experimental suite.
2. **Exchangeability Violation**: Conformal intervals may under-cover under severe operational distribution shift.
3. **Missing Cross-Covariance**: Analytical $P_c$ and Mahalanobis features remain approximate when target-chaser cross-covariance is unreported.
4. **Proxy Target**: Predicting $y_{\text{ESA}}$ is not equivalent to predicting physical collision events.

---

## 24. Future Work

- **Weighted Conformal Prediction**: Implementing likelihood-ratio weighting [@tibshirani2019conformal] to restore coverage guarantees under ESA high-risk enrichment.
- **Physics-Informed Neural Networks**: Embedding orbital dynamics directly into latent state representations.
- **Operational Validation**: Benchmarking against real-time space-track CDM feeds.

---

## 25. Conclusion

ORBITGUARD AI establishes a rigorous, covariance-aware Bayesian and conformal framework for satellite collision risk prediction and maneuver decision support. By enforcing event-level splitting, separating statistical log-risk from physical collision probability, and pairing uncertainty quantification with OOD reliability gating, the framework provides a principled foundation for trustworthy spaceflight safety systems. Full empirical validation awaits execution of the reproducible experiment suite.

---

## References

See [references.bib](file:///c:/Users/sande/OneDrive/Desktop/ORBITGUARD%20AI/research/references.bib) for the complete BibTeX bibliography.
