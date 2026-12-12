# Dataset Validation

ORBITGUARD AI enforces strict schema, physics, and integrity checks before any model training or inference occurs.

## Validation Implementation

- **Module**: `src/orbitguard/data/validator.py` (`validate_cdm_dataframe`, `ValidationResult`)
- **Reporting**: `src/orbitguard/data/dataset_report.py` (`generate_dataset_report`, `save_validation_artifacts`)
- **CLI Script**: `scripts/validate_dataset.py`

## Checks Performed

1. **Required Columns**: Verifies presence of `event_id`, `time_to_tca`, `miss_distance`, and target `risk` (for training data).
2. **Data Types & Finity**: Checks for unexpected non-numeric types, `inf` / `-inf` values, and excessive missingness.
3. **Physical Bounds**:
   - `miss_distance >= 0`
   - `time_to_tca >= 0` (for pre-TCA CDMs)
   - `risk` ($\log_{10} P_c$) within physically plausible bounds (e.g., $\le 0$).
   - Position uncertainties (`sigma_r`, `sigma_t`, `sigma_n`) non-negative.
4. **Covariance Matrix Validity** (`src/orbitguard/physics/covariance_analysis.py`):
   - `build_position_covariance_3x3()` constructs the 3x3 RTN covariance matrix.
   - `check_symmetry()` and `check_positive_semidefinite()` verify physical validity.
5. **Train/Test Schema Consistency** (`src/orbitguard/data/feature_analysis.py`):
   - `compare_train_test_schemas()` ensures test/inference data matches training schema.

## Running Validation

```powershell
python scripts/validate_dataset.py
```

Artifacts are saved to `reports/dataset_validation/` and `reports/data_quality/`.
