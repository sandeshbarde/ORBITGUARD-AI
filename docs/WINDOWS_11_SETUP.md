# Windows 11 Setup Guide

This guide covers setting up ORBITGUARD AI on **Windows 11** with **VS Code**, **Python 3.11**, and **8 GB RAM** optimizations.

## 1. Prerequisites
- **Python 3.11** (64-bit) installed from [python.org](https://www.python.org/downloads/windows/) with **"Add python.exe to PATH"** checked.
- **VS Code** with the **Python** (`ms-python.python`) and **Pylance** extensions.

## 2. Virtual Environment Setup (PowerShell)
```powershell
cd "C:\Users\<your-user>\OneDrive\Desktop\ORBITGUARD AI"
python -m venv .venv
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
.\.venv\Scripts\Activate.ps1
```

## 3. Install Dependencies
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-dev.txt
pip install -e .
```

## 4. VS Code Configuration
1. Open the project folder in VS Code (`code .`).
2. Press `Ctrl+Shift+P` -> **Python: Select Interpreter** -> choose `.\.venv\Scripts\python.exe`.
3. `pyproject.toml` configures `pytest` (`testpaths = ["tests"]`, `pythonpath = ["src"]`) and `ruff` (`line-length = 100`).

## 5. 8 GB RAM Optimizations
- **Limit Parallel Workers**: In `configs/model_config.yaml`, set `n_jobs: 2` (or `1`) for `RandomForestRiskRegressor` to avoid memory spikes from worker process duplication.
- **Close Heavy Background Apps**: Close unused browser tabs before running `scripts/train.py` or `scripts/train_uncertainty.py`.
- **Streamlit Caching**: The dashboard uses `@st.cache_data` and `@st.cache_resource` in `dashboard/services/` to avoid reloading datasets and models on every interaction.
- **Pagefile**: Ensure Windows 11 virtual memory (pagefile) is system-managed on your SSD.
