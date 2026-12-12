"""Thin MLflow wrapper; tracking failures never break an experiment run."""
from __future__ import annotations

import os
from typing import Any

from src.utils.config import resolve_path
from src.utils.logging import get_logger

log = get_logger(__name__)


class Tracker:
    """Log params/metrics of each (model, origin) run to MLflow if enabled."""

    def __init__(self, experiment: str, enabled: bool = True) -> None:
        self.enabled = enabled
        if not enabled:
            return
        try:
            os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
            import mlflow

            uri = os.getenv("MLFLOW_TRACKING_URI") or f"sqlite:///{resolve_path('mlflow.db')}"
            mlflow.set_tracking_uri(uri)
            mlflow.set_experiment(experiment)
            self.mlflow = mlflow
        except Exception as exc:  # pragma: no cover - optional dependency
            log.warning("MLflow disabled: %s", exc)
            self.enabled = False

    def log_run(self, run_name: str, params: dict[str, Any], metrics: dict[str, float], tags: dict[str, str]) -> None:
        if not self.enabled:
            return
        try:
            with self.mlflow.start_run(run_name=run_name, tags=tags):
                self.mlflow.log_params({k: str(v)[:250] for k, v in params.items()})
                self.mlflow.log_metrics({k: float(v) for k, v in metrics.items() if v == v})
        except Exception as exc:  # pragma: no cover
            log.warning("MLflow logging failed: %s", exc)
