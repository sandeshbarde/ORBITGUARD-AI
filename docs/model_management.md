# ML Model Center

The Model Intelligence page reads its serving-model state from the FastAPI model
management API. The registry is defined in `configs/model_registry.yaml`; paths
are project-relative and cannot resolve outside the project root.

## Registered artifacts

| Model | Expected artifact |
| --- | --- |
| Collision Risk Prediction | `models/collision_risk_prediction/model.joblib` |
| Bayesian Uncertainty Estimation | `models/bayesian_uncertainty/model.joblib` |
| Risk Calibration | `models/risk_calibration/model.joblib` |
| OOD Detection | `models/ood_detection/model.joblib` |

Artifacts must be serialized with joblib or pickle and expose one of the
registered inference methods in `model_registry.yaml`. Scikit-learn pipelines
are supported through joblib. PyTorch is not configured in this project, so
`.pt` and `.pth` files are not loaded. Only load trusted local artifacts:
joblib/pickle deserialization can execute code contained in an artifact.

The manager checks the configured file before loading and again before
reporting a model as loaded. Missing files remain `not_loaded`; deserialization
or interface failures are reported as `error` with the reason. Optional
`metadata.json` files next to an artifact can provide `version`,
`trained_at_utc`, and `validation_status`.

Training records are matched by the experiment names declared in the registry.
They are shown separately from serving-artifact status: a training/evaluation
record does not imply a deployable artifact is present. Evaluation charts use
only recorded experiment results; no performance values or predictions are
generated for the UI.

## API

- `GET /api/v1/models/status` — discover configured files and report load,
  training, validation, version, and capability state.
- `POST /api/v1/models/load` — load all registered artifacts, or pass
  `{"model_id":"collision-risk"}` to load one.
- `POST /api/v1/models/reload` — force reload all artifacts, or one selected
  model using the same request body.
- `GET /api/v1/models/health` — backend, registry, artifact, and loaded-model
  counts.

Unavailable artifacts return their expected path and an actionable reason in
the normal status payload, so the UI can offer retry without claiming that a
model loaded.

## Training safeguards

The existing training pipeline excludes `risk` (the target) and `event_id`
from predictors and groups train/validation/test splits by `event_id`. These
guards are in `src/orbitguard/data/preprocessing.py`; model-center status does
not train or synthesize predictions.
