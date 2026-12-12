# Contributing to ORBITGUARD AI

Thank you for your interest in contributing to ORBITGUARD AI!

## Development Setup

1. Clone the repository and create a Python 3.11+ virtual environment:
   ```powershell
   python -m venv .venv
   Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
   .\.venv\Scripts\Activate.ps1
   ```
2. Install runtime and development dependencies:
   ```powershell
   pip install -r requirements.txt
   pip install -r requirements-dev.txt
   pip install -e .
   ```

## Code Quality & Testing

- **Run unit tests**:
  ```powershell
  pytest -v
  ```
- **Linting & formatting** (via `ruff`, configured in `pyproject.toml` with `line-length = 100`, `target-version = "py311"`):
  ```powershell
  ruff check src tests dashboard scripts
  ```
- **Type checking** (via `mypy`):
  ```powershell
  mypy src
  ```

## Core Engineering Principles

1. **No Data Fabrication**: Never invent or silently impute missing orbital parameters.
2. **No Target Leakage**: `risk` ($\log_{10} P_c$) must never be used as an input feature. Always split train/validation/test by `event_id`.
3. **CPU-First & Memory-Conscious**: Keep algorithms compatible with CPU-only environments and 8 GB RAM (avoid unbounded in-memory copies).
4. **Advisory-Only Decision Support**: Maneuver recommendations must remain strictly advisory with explicit uncertainty and OOD warnings.

## Pull Request Process

1. Create a feature branch from `main`.
2. Add or update unit tests in `tests/` for any new functionality.
3. Update relevant documentation in `docs/` if you change public APIs, configs, or CLI scripts.
4. Ensure `pytest -v` passes before submitting your pull request.
