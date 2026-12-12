# Troubleshooting

## 1. PowerShell `Activate.ps1` Execution Policy Error
**Symptom**: `cannot be loaded because running scripts is disabled on this system.`
**Fix**: Run a process-scoped bypass before activating:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
.\.venv\Scripts\Activate.ps1
```

## 2. `ModuleNotFoundError: No module named 'orbitguard'`
**Fix**: Install the package in editable mode or run with `PYTHONPATH=src`:
```powershell
pip install -e .
```

## 3. Out of Memory on 8 GB RAM Windows 11 Machines
**Fix**:
- Close background browser tabs/applications before running `scripts/train.py`.
- Reduce `n_estimators` or set `n_jobs: 2` in `configs/model_config.yaml`.
- Use `nrows` sampling when exploring large CSVs in `dashboard/pages/02_dataset_explorer.py`.

## 4. Streamlit Dashboard Port Already in Use
**Fix**: Specify a custom port:
```powershell
streamlit run dashboard/app.py --server.port 8502
```

## 5. Missing Model Artifacts in Dashboard
**Symptom**: Dashboard reports no trained models found.
**Fix**: Run the training pipeline first:
```powershell
python scripts/train.py
python scripts/train_uncertainty.py
```
