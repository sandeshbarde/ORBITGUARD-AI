"""Service layer integrating with src/orbitguard modules."""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.core.config import get_project_root, settings
from app.core.security import safe_relative_name, sanitize_text
from app.database.sqlite import get_connection, log_prediction, log_scenario_comparison
from app.services.model_manager import model_manager

logger = logging.getLogger(__name__)

try:
    from orbitguard.config import load_all_configs
except Exception:  # pragma: no cover
    load_all_configs = None


class OrbitGuardService:
    """Facade over src/orbitguard data, model, uncertainty, OOD, and physics modules."""

    def __init__(self) -> None:
        self.root: Path = get_project_root()
        self._dataset_cache_lock = threading.RLock()
        self._dataset_cache: tuple[str, int, int, pd.DataFrame] | None = None

    def _dataset_path(self) -> Path | None:
        candidates = [
            self.root / settings.default_dataset_rel,
            self.root / "data" / "processed" / "test_data.csv",
            self.root / "data" / "raw" / "test_data.csv",
        ]
        for candidate in candidates:
            if candidate.exists() and candidate.is_file():
                return candidate
        return None

    def _models_dir(self) -> Path:
        return self.root / "models"

    def _available_model_files(self) -> list[Path]:
        models_dir = self._models_dir()
        if not models_dir.exists():
            return []
        exts = {".pkl", ".joblib", ".pt", ".pth", ".json"}
        return sorted(
            p for p in models_dir.iterdir()
            if p.is_file() and p.suffix.lower() in exts
        )

    def _load_dataframe(self) -> pd.DataFrame | None:
        path = self._dataset_path()
        if path is None:
            with self._dataset_cache_lock:
                self._dataset_cache = None
            return None
        try:
            stat = path.stat()
        except OSError:
            logger.exception("Could not stat the configured dataset at %s.", path)
            return None

        signature = (str(path.resolve()), stat.st_mtime_ns, stat.st_size)
        with self._dataset_cache_lock:
            cached = self._dataset_cache
            if cached is not None and cached[:3] == signature:
                return cached[3]
            try:
                dataframe = pd.read_csv(path)
            except Exception:
                logger.exception("Could not read the configured dataset at %s.", path)
                return None
            self._dataset_cache = (*signature, dataframe)
            return dataframe

    @staticmethod
    def _clean_record(record: dict[str, Any]) -> dict[str, Any]:
        cleaned: dict[str, Any] = {}
        for k, v in record.items():
            if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                cleaned[k] = None
            elif hasattr(v, "item"):
                cleaned[k] = v.item()
            else:
                cleaned[k] = v
        return cleaned

    def health(self) -> dict[str, Any]:
        db_ok = False
        try:
            with get_connection() as conn:
                conn.execute("SELECT 1")
            db_ok = True
        except Exception:
            db_ok = False

        dataset_ok = self._dataset_path() is not None
        models_ok = len(self._available_model_files()) > 0
        return {
            "status": "ok" if db_ok else "degraded",
            "service": settings.app_name,
            "version": settings.app_version,
            "dataset_available": dataset_ok,
            "models_available": models_ok,
            "database_ok": db_ok,
        }

    def dataset_summary(self) -> dict[str, Any]:
        path = self._dataset_path()
        if path is None:
            return {
                "status": "unavailable",
                "message": "No dataset file found in configured workspace locations.",
            }
        df = self._load_dataframe()
        if df is None:
            return {
                "status": "unavailable",
                "dataset_name": safe_relative_name(path),
                "message": "Dataset file could not be parsed.",
            }
        unique_events = int(df["event_id"].nunique()) if "event_id" in df.columns else 0
        missing_summary = {str(col): int(df[col].isna().sum()) for col in df.columns}
        risk_distribution: list[dict[str, Any]] = []
        trend_series: list[dict[str, Any]] = []
        mean_log_risk = None
        high_risk_count = 0
        if "risk" in df.columns:
            risk = pd.to_numeric(df["risk"], errors="coerce").replace([np.inf, -np.inf], np.nan)
            valid_risk = risk.dropna()
            if not valid_risk.empty:
                counts, edges = np.histogram(valid_risk.to_numpy(), bins=10)
                risk_distribution = [
                    {
                        "bin": f"{edges[i]:.2f} to {edges[i + 1]:.2f}",
                        "count": int(counts[i]),
                    }
                    for i in range(len(counts))
                ]
                mean_log_risk = float(valid_risk.mean())
                high_risk_count = int((valid_risk > -6).sum())
                if "mission_id" in df.columns:
                    mission_risk = pd.DataFrame(
                        {"mission_id": df["mission_id"], "risk": risk}
                    ).dropna(subset=["mission_id", "risk"])
                    mission_stats = (
                        mission_risk.groupby("mission_id")["risk"]
                        .agg(mean_risk="mean", count="count")
                        .sort_values("count", ascending=False)
                        .head(10)
                    )
                    trend_series = [
                        {
                            "label": str(mission_id),
                            "mean_risk": float(row["mean_risk"]),
                            "count": int(row["count"]),
                        }
                        for mission_id, row in mission_stats.iterrows()
                    ]
        min_miss_distance = None
        if "miss_distance" in df.columns:
            miss_distances = pd.to_numeric(df["miss_distance"], errors="coerce")
            if miss_distances.notna().any():
                min_miss_distance = float(miss_distances.min())
        return {
            "status": "ok",
            "available": True,
            "dataset_name": safe_relative_name(path),
            "row_count": int(len(df)),
            "column_count": int(len(df.columns)),
            "unique_events": unique_events,
            "total_rows": int(len(df)),
            "total_events": unique_events,
            "feature_count": int(len(df.columns)),
            "high_risk_count": high_risk_count,
            "mean_log_risk": mean_log_risk,
            "min_miss_distance_m": min_miss_distance,
            "columns": [str(c) for c in df.columns],
            "missing_summary": missing_summary,
            "risk_distribution": risk_distribution,
            "trend_series": trend_series,
        }

    def dataset_validation(self) -> dict[str, Any]:
        df = self._load_dataframe()
        if df is None:
            return {
                "status": "unavailable",
                "valid": False,
                "message": "Dataset is unavailable for validation.",
            }
        issues: list[str] = []
        warnings: list[str] = []
        if df.empty:
            issues.append("Dataset contains zero rows.")
        if "event_id" not in df.columns:
            issues.append("Missing required column: event_id.")
        if "time_to_tca" not in df.columns:
            warnings.append("Column time_to_tca not present.")
        null_cols = [str(c) for c in df.columns if df[c].isna().all()]
        if null_cols:
            warnings.append(f"All-null columns detected: {', '.join(null_cols[:10])}")
        checks = [
            {
                "name": "Dataset contains rows",
                "status": "pass" if not df.empty else "fail",
                "detail": f"{len(df):,} rows checked.",
            },
            {
                "name": "Required event_id column",
                "status": "pass" if "event_id" in df.columns else "fail",
                "detail": "event_id is present." if "event_id" in df.columns else issues[0],
            },
        ]
        checks.extend(
            {"name": "Dataset warning", "status": "warn", "detail": warning}
            for warning in warnings
        )
        schema_columns = [
            {
                "name": str(column),
                "dtype": str(df[column].dtype),
                "non_null_pct": (
                    float(100 * (1 - df[column].isna().mean())) if len(df) else 0.0
                ),
            }
            for column in df.columns
        ]
        missingness_top = sorted(
            (
                {"column": item["name"], "missing_pct": 100 - item["non_null_pct"]}
                for item in schema_columns
                if item["non_null_pct"] < 100
            ),
            key=lambda item: item["missing_pct"],
            reverse=True,
        )[:10]
        return {
            "status": "ok",
            "available": True,
            "valid": len(issues) == 0,
            "passed": len(issues) == 0,
            "issues": issues,
            "warnings": warnings,
            "checked_rows": int(len(df)),
            "checks": checks,
            "missingness_top": missingness_top,
            "schema_columns": schema_columns,
        }

    def list_events(
        self,
        page: int = 1,
        page_size: int = 20,
        search: str | None = None,
        sort_by: str | None = None,
        sort_order: str = "asc",
        mission_id: str | None = None,
        min_risk: float | None = None,
        max_risk: float | None = None,
    ) -> dict[str, Any]:
        df = self._load_dataframe()
        if df is None:
            return {
                "status": "unavailable",
                "page": page,
                "page_size": page_size,
                "total": 0,
                "total_pages": 0,
                "items": [],
                "message": "Dataset is unavailable.",
            }

        filtered = df.copy()
        if "event_id" in filtered.columns:
            if "time_to_tca" in filtered.columns:
                filtered["_tca_distance"] = pd.to_numeric(
                    filtered["time_to_tca"], errors="coerce"
                ).abs()
                filtered = filtered.sort_values(
                    "_tca_distance", ascending=True, na_position="last"
                )
                filtered = filtered.drop(columns=["_tca_distance"])
            filtered = filtered.drop_duplicates(subset="event_id", keep="first")

        if search:
            s = search.strip().lower()
            mask = filtered.astype(str).apply(lambda col: col.str.lower().str.contains(s, na=False)).any(axis=1)
            filtered = filtered[mask]
        if mission_id is not None and "mission_id" in filtered.columns:
            filtered = filtered[filtered["mission_id"].astype(str) == str(mission_id)]
        if min_risk is not None and "risk" in filtered.columns:
            filtered = filtered[pd.to_numeric(filtered["risk"], errors="coerce") >= min_risk]
        if max_risk is not None and "risk" in filtered.columns:
            filtered = filtered[pd.to_numeric(filtered["risk"], errors="coerce") <= max_risk]

        if sort_by and sort_by in filtered.columns:
            ascending = sort_order.lower() != "desc"
            filtered = filtered.sort_values(by=sort_by, ascending=ascending, na_position="last")

        total = int(len(filtered))
        total_pages = max(1, math.ceil(total / page_size)) if total > 0 else 0
        start = (page - 1) * page_size
        end = start + page_size
        page_df = filtered.iloc[start:end]
        items = [self._clean_record(row) for row in page_df.to_dict(orient="records")]

        return {
            "status": "ok",
            "page": page,
            "page_size": page_size,
            "total": total,
            "total_pages": total_pages,
            "items": items,
        }

    def get_event(self, event_id: str) -> dict[str, Any]:
        df = self._load_dataframe()
        if df is None:
            return {
                "status": "unavailable",
                "event_id": event_id,
                "message": "Dataset is unavailable.",
            }
        if "event_id" not in df.columns:
            return {
                "status": "unavailable",
                "event_id": event_id,
                "message": "Dataset does not contain event_id column.",
            }
        matches = df[df["event_id"].astype(str) == str(event_id)]
        if matches.empty:
            return {
                "status": "not_found",
                "event_id": event_id,
                "record_count": 0,
                "records": [],
                "message": f"Event '{event_id}' not found.",
            }
        records = [self._clean_record(r) for r in matches.to_dict(orient="records")]
        return {
            "status": "ok",
            "event_id": event_id,
            "record_count": len(records),
            "records": records,
        }

    def _resolve_feature_vector(
        self,
        event_id: str | None,
        features: dict[str, float],
        model_id: str,
    ) -> tuple[np.ndarray | None, list[str]]:
        """Resolve UI event IDs into the registered model's feature order."""
        definition = model_manager._definitions if hasattr(model_manager, "_definitions") else []
        feature_names: list[str] = []
        for item in definition:
            if item.get("id") == model_id:
                metadata_path = item["artifact"].parent / "metadata.json"
                if metadata_path.is_file():
                    try:
                        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                        names = metadata.get("feature_names")
                        if isinstance(names, list):
                            feature_names = [str(name) for name in names]
                    except (json.JSONDecodeError, OSError):
                        pass
                break

        resolved = dict(features)
        if event_id is not None and (not resolved or len(resolved) != len(feature_names)):
            df = self._load_dataframe()
            if df is not None and "event_id" in df.columns:
                matches = df[df["event_id"].astype(str) == str(event_id)]
                if not matches.empty:
                    record = matches.iloc[0]
                    for name in feature_names:
                        value = record.get(name)
                        if pd.notna(value):
                            resolved[name] = float(value)

        if not feature_names:
            feature_names = list(resolved.keys())
        vector = np.array(
            [[float(resolved.get(name, 0.0)) for name in feature_names]],
            dtype=np.float32,
        )
        return vector, feature_names

    def _load_model_artifact(self, model_name: str | None = None) -> tuple[Any | None, str | None]:
        if model_name in {None, "collision-risk", "collision_risk_prediction"}:
            registered_model = model_manager.get_loaded_model("collision-risk")
            if registered_model is not None:
                return registered_model, "collision_risk_prediction"

        files = self._available_model_files()
        if not files:
            return None, None
        target: Path | None = None
        if model_name:
            for f in files:
                if f.stem == model_name or f.name == model_name:
                    target = f
                    break
        if target is None:
            target = files[0]
        if target.suffix.lower() in {".pkl", ".joblib"}:
            try:
                import joblib
                return joblib.load(target), target.stem
            except Exception:
                return None, target.stem
        return None, target.stem

    def predict(self, event_id: str | None, features: dict[str, float], model_name: str | None) -> dict[str, Any]:
        model, resolved_name = self._load_model_artifact(model_name)
        if model is None:
            resp = {
                "status": "unavailable",
                "event_id": event_id,
                "model_name": resolved_name or model_name,
                "predicted_risk": None,
                "risk_category": None,
                "message": "No trained model artifact is available in models/.",
            }
            log_prediction(event_id, resolved_name, "unavailable", None, resp)
            return resp

        try:
            X, _ = self._resolve_feature_vector(
                event_id,
                features,
                "collision-risk",
            )
            if X is None:
                raise ValueError("Could not resolve model features.")
            tracked_model = (
                resolved_name == "collision_risk_prediction"
                and model_manager.get_loaded_model("collision-risk") is model
            )
            inference_started = time.perf_counter()
            try:
                pred = float(model.predict(X)[0])
            finally:
                if tracked_model:
                    model_manager.record_inference_duration(
                        "collision-risk",
                        (time.perf_counter() - inference_started) * 1000,
                    )
            category = "high" if pred >= -5.0 else ("medium" if pred >= -6.0 else "low")
            resp = {
                "status": "ok",
                "event_id": event_id,
                "model_name": resolved_name,
                "predicted_risk": pred,
                "risk_category": category,
            }
            log_prediction(event_id, resolved_name, "ok", pred, resp)
            return resp
        except Exception as exc:
            resp = {
                "status": "unavailable",
                "event_id": event_id,
                "model_name": resolved_name,
                "predicted_risk": None,
                "risk_category": None,
                "message": sanitize_text(f"Model inference failed: {exc}"),
            }
            log_prediction(event_id, resolved_name, "error", None, resp)
            return resp

    def uncertainty(self, event_id: str | None, features: dict[str, float], confidence_level: float) -> dict[str, Any]:
        model = model_manager.get_loaded_model("bayesian-uncertainty")
        if model is None:
            return {
                "status": "unavailable",
                "event_id": event_id,
                "confidence_level": confidence_level,
                "message": "Uncertainty estimation unavailable: no trained model artifact found.",
            }
        X, _ = self._resolve_feature_vector(event_id, features, "bayesian-uncertainty")
        if X is None:
            return {
                "status": "unavailable",
                "event_id": event_id,
                "confidence_level": confidence_level,
                "message": "Uncertainty estimation unavailable: features could not be resolved.",
            }
        try:
            unc = model.predict_with_uncertainty(X)
            mean = unc["mean"]
            epi = unc["epistemic_uncertainty"]
            ale = unc["aleatoric_uncertainty"]
            interval = unc["prediction_interval_90"]
            return {
                "status": "ok",
                "event_id": event_id,
                "mean_prediction": float(mean[0]),
                "lower_bound": float(interval["lower"][0]),
                "upper_bound": float(interval["upper"][0]),
                "aleatoric_std": float(ale[0]) if ale is not None else None,
                "epistemic_std": float(epi[0]),
                "confidence_level": confidence_level,
            }
        except Exception as exc:
            return {
                "status": "unavailable",
                "event_id": event_id,
                "confidence_level": confidence_level,
                "message": sanitize_text(f"Uncertainty inference failed: {exc}"),
            }

    def ood_detect(self, event_id: str | None, features: dict[str, float]) -> dict[str, Any]:
        detector = model_manager.get_loaded_model("ood-detection")
        if detector is None:
            return {
                "status": "unavailable",
                "event_id": event_id,
                "message": "No loaded OOD detector artifact found.",
            }
        X, _ = self._resolve_feature_vector(event_id, features, "ood-detection")
        if X is None:
            return {"status": "unavailable", "event_id": event_id, "message": "Could not resolve OOD features."}
        try:
            result = detector.detect(X)[0]
            return {
                "status": "ok",
                "event_id": event_id,
                "is_ood": bool(result["is_ood"]),
                "ood_status": result["ood_status"],
                "isolation_forest_score": float(result["anomaly_score"]),
                "ood_score": float(result["anomaly_score"]),
                "detector_type": "IsolationForest",
            }
        except Exception as exc:
            return {
                "status": "unavailable",
                "event_id": event_id,
                "detector_type": "IsolationForest",
                "message": sanitize_text(f"OOD inference failed: {exc}"),
            }

    def list_models(self) -> dict[str, Any]:
        files = self._available_model_files()
        if not files:
            return {
                "status": "unavailable",
                "models": [],
                "message": "No model artifacts found in models/.",
            }
        models = [
            {
                "name": f.stem,
                "format": f.suffix.lstrip("."),
                "size_bytes": f.stat().st_size,
            }
            for f in files
        ]
        return {"status": "ok", "models": models}

    def list_experiments(self) -> dict[str, Any]:
        exp_dir = self.root / "experiments"
        if not exp_dir.exists():
            return {"status": "unavailable", "experiments": [], "message": "Experiments directory not found."}
        results_dir = exp_dir / "results"
        experiments: list[dict[str, Any]] = []
        if results_dir.exists():
            for p in sorted(results_dir.glob("*.json")):
                try:
                    data = json.loads(p.read_text(encoding="utf-8"))
                    experiments.append({"name": p.stem, "summary": data})
                except Exception:
                    experiments.append({"name": p.stem, "summary": None})
        if not experiments:
            return {
                "status": "unavailable",
                "experiments": [],
                "message": "No experiment result artifacts found in experiments/results/.",
            }
        return {"status": "ok", "experiments": experiments}

    def get_orbit(self, event_id: str) -> dict[str, Any]:
        event_resp = self.get_event(event_id)
        if event_resp["status"] != "ok":
            return {
                "status": event_resp["status"],
                "event_id": event_id,
                "trajectory": [],
                "geometry": {},
                "message": event_resp.get("message"),
            }
        records = event_resp["records"]
        trajectory = [
            {
                "time_to_tca": r.get("time_to_tca"),
                "miss_distance": r.get("miss_distance"),
                "relative_speed": r.get("relative_speed"),
                "risk": r.get("risk"),
            }
            for r in records
        ]
        latest = records[0] if records else {}
        geometry = {
            "miss_distance": latest.get("miss_distance"),
            "relative_speed": latest.get("relative_speed"),
            "t_sigma_r": latest.get("t_sigma_r"),
            "c_sigma_r": latest.get("c_sigma_r"),
        }
        return {
            "status": "ok",
            "event_id": event_id,
            "trajectory": trajectory,
            "geometry": geometry,
        }

    def compare_scenarios(self, scenarios: list[dict[str, Any]], model_name: str | None) -> dict[str, Any]:
        results: list[dict[str, Any]] = []
        for sc in scenarios:
            pred = self.predict(event_id=None, features=sc.get("features", {}), model_name=model_name)
            results.append({"name": sc.get("name"), "prediction": pred})
        all_unavailable = all(r["prediction"]["status"] == "unavailable" for r in results)
        status = "unavailable" if all_unavailable else "ok"
        payload = {"status": status, "results": results}
        log_scenario_comparison(len(scenarios), payload)
        if all_unavailable:
            payload["message"] = "Scenario comparison unavailable: no trained model artifact found."
        return payload

    def research_metrics(self) -> dict[str, Any]:
        reports_dir = self.root / "reports"
        if not reports_dir.exists():
            return {"status": "unavailable", "metrics": {}, "message": "Reports directory not found."}
        metrics: dict[str, Any] = {}
        for json_file in sorted(reports_dir.rglob("*.json")):
            try:
                metrics[json_file.stem] = json.loads(json_file.read_text(encoding="utf-8"))
            except Exception:
                continue
        if not metrics:
            return {
                "status": "unavailable",
                "metrics": {},
                "message": "No JSON research metric reports found in reports/.",
            }
        return {"status": "ok", "metrics": metrics}


orbitguard_service = OrbitGuardService()
