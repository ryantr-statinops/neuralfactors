"""Experiment tracking logger with MLflow backend and NullLogger fallback."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from pathlib import Path
from typing import Any


class BaseExperimentLogger(ABC):
    """Unified interface for experiment parameter, metric, and figure logging."""

    def __enter__(self) -> BaseExperimentLogger:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.end_run()

    @abstractmethod
    def start_run(self, run_name: str | None = None, nested: bool = False) -> BaseExperimentLogger:
        """Start an experiment run."""

    @abstractmethod
    def end_run(self) -> None:
        """Close the active experiment run."""

    @abstractmethod
    def log_params(self, params: Mapping[str, Any]) -> None:
        """Log flat configuration parameters."""

    @abstractmethod
    def log_metrics(self, metrics: Mapping[str, float], step: int | None = None) -> None:
        """Log scalar metrics."""

    @abstractmethod
    def log_figure(self, figure: Any, artifact_file: str) -> None:
        """Log a matplotlib Figure."""

    @abstractmethod
    def log_artifact(self, local_path: str | Path) -> None:
        """Log a local file artifact."""


class NullLogger(BaseExperimentLogger):
    """No-op logger used when tracking is disabled or MLflow is not installed."""

    def start_run(self, run_name: str | None = None, nested: bool = False) -> NullLogger:
        return self

    def end_run(self) -> None:
        return None

    def log_params(self, params: Mapping[str, Any]) -> None:
        return None

    def log_metrics(self, metrics: Mapping[str, float], step: int | None = None) -> None:
        return None

    def log_figure(self, figure: Any, artifact_file: str) -> None:
        return None

    def log_artifact(self, local_path: str | Path) -> None:
        return None


class MLflowLogger(BaseExperimentLogger):
    """Thin wrapper around the optional `mlflow` package."""

    def __init__(
        self,
        tracking_uri: str = "sqlite:///experiments/mlflow.db",
        experiment_name: str = "neuralfactor-mvp",
        artifact_location: str | None = None,
        log_system_metrics: bool = False,
    ) -> None:
        try:
            import mlflow
        except ImportError as exc:
            raise ImportError(
                "mlflow is not installed. Install optional extra 'tracking' or use NullLogger."
            ) from exc

        self._mlflow = mlflow
        self._mlflow.set_tracking_uri(tracking_uri)
        if self._mlflow.get_experiment_by_name(experiment_name) is None:
            self._mlflow.create_experiment(experiment_name, artifact_location=artifact_location)
        self._mlflow.set_experiment(experiment_name)
        self._log_system_metrics = bool(log_system_metrics)
        self._run_depth = 0

    def start_run(self, run_name: str | None = None, nested: bool = False) -> MLflowLogger:
        self._mlflow.start_run(
            run_name=run_name,
            nested=nested,
            log_system_metrics=self._log_system_metrics,
        )
        self._run_depth += 1
        return self

    def end_run(self) -> None:
        if self._run_depth > 0:
            self._mlflow.end_run()
            self._run_depth -= 1

    def log_params(self, params: Mapping[str, Any]) -> None:
        self._mlflow.log_params(dict(params))

    def log_metrics(self, metrics: Mapping[str, float], step: int | None = None) -> None:
        self._mlflow.log_metrics({k: float(v) for k, v in metrics.items()}, step=step)

    def log_figure(self, figure: Any, artifact_file: str) -> None:
        self._mlflow.log_figure(figure, artifact_file)

    def log_artifact(self, local_path: str | Path) -> None:
        self._mlflow.log_artifact(str(local_path))


def create_logger(tracking_cfg: Mapping[str, Any] | None = None) -> BaseExperimentLogger:
    """Create an `MLflowLogger` when enabled and installed, else return `NullLogger`."""
    cfg = dict(tracking_cfg or {})
    if not cfg.get("enabled", True):
        return NullLogger()

    try:
        return MLflowLogger(
            tracking_uri=str(cfg.get("tracking_uri", "sqlite:///experiments/mlflow.db")),
            experiment_name=str(cfg.get("experiment_name", "neuralfactor-mvp")),
            artifact_location=cfg.get("artifact_location"),
            log_system_metrics=bool(cfg.get("log_system_metrics", False)),
        )
    except ImportError:
        return NullLogger()


_ABLATION_METRIC_COLS = (
    "sharpe",
    "rank_ic",
    "turnover",
    "max_drawdown",
    "breakeven_cost_bps",
    "total_net_return",
)


def log_ablation_metrics(exp_logger: BaseExperimentLogger, results_table: Any) -> None:
    """Log per-variant nested runs with step=cost_bps for multi-point MLflow charts."""
    if not {"variant", "cost_bps"} <= set(results_table.columns):
        return
    for variant, group in results_table.groupby("variant", sort=False):
        with exp_logger.start_run(run_name=str(variant), nested=True):
            exp_logger.log_params({"variant": str(variant)})
            for _, row in group.sort_values("cost_bps").iterrows():
                step = int(round(float(row["cost_bps"])))
                metrics = {
                    col: float(row[col])
                    for col in _ABLATION_METRIC_COLS
                    if col in group.columns and row[col] == row[col]
                }
                if metrics:
                    exp_logger.log_metrics(metrics, step=step)
