# Limitations & Scope

ORBITGUARD AI is a research and decision-support system with the following known limitations:

1. **Advisory-Only Decision Support**:
   - The system does not interface with spacecraft flight computers or execute orbital maneuvers.
   - `evaluate_maneuver_scenarios()` in `src/orbitguard/decision/maneuver_support.py` evaluates hypothetical scenarios using simplified cost models.

2. **Two-Body Propagation in 3D Visualization**:
   - `propagate_two_body()` (`src/orbitguard/visualization/trajectory.py`) uses idealized two-body Keplerian motion for visualization and does not model J2 perturbations, atmospheric drag, or solar radiation pressure.

3. **Homoscedastic Aleatoric Assumption**:
   - `estimate_homoscedastic_aleatoric_std()` assumes constant residual noise variance across the feature space.

4. **Dataset Scope**:
   - Models are trained on historical ESA Collision Avoidance Challenge CDM data. Conjunctions in novel orbital regimes or with different covariance conventions may be flagged as Out-of-Distribution (OOD) by `UnifiedOODDetector`.

5. **CPU-First / 8 GB RAM Constraints**:
   - Hyperparameters in `configs/model_config.yaml` are tuned for CPU-only execution on 8 GB RAM workstations; large ensemble sizes may require adjusting `n_estimators` or `n_jobs`.
