"""Unit tests for NullLogger fallback and tracking factory."""

import pandas as pd
import pytest

from poc.tracking.mlflow_logger import NullLogger, create_logger, log_ablation_metrics


@pytest.mark.quick
def test_null_logger_context_manager_is_safe_noop(tmp_path):
    with NullLogger() as logger:
        logger.start_run("smoke")
        logger.log_params({"seed": 42})
        logger.log_metrics({"rank_ic": 0.05}, step=1)
        logger.log_figure(None, "fig.png")
        logger.log_artifact(tmp_path / "missing.txt")


@pytest.mark.quick
def test_create_logger_returns_null_logger_when_disabled():
    logger = create_logger({"enabled": False})
    assert isinstance(logger, NullLogger)


@pytest.mark.quick
def test_start_run_supports_with_statement():
    with NullLogger().start_run("ctx") as logger:
        logger.log_metrics({"rank_ic": 0.1})


@pytest.mark.quick
def test_log_ablation_metrics_formats_variant_and_cost(monkeypatch):
    logged: list[tuple[dict[str, float], int | None]] = []
    logger = NullLogger()
    monkeypatch.setattr(logger, "log_metrics", lambda m, step=None: logged.append((dict(m), step)))
    df = pd.DataFrame([{"variant": "dcn_film", "cost_bps": 10.0, "sharpe": 1.25, "rank_ic": 0.04}])
    log_ablation_metrics(logger, df)
    assert logged == [({"sharpe": 1.25, "rank_ic": 0.04}, 10)]


@pytest.mark.quick
def test_create_logger_forwards_log_system_metrics(monkeypatch, tmp_path):
    captured: dict[str, object] = {}

    class _FakeMLflowLogger(NullLogger):
        def __init__(
            self,
            tracking_uri: str,
            experiment_name: str,
            artifact_location,
            log_system_metrics: bool,
        ):
            captured["log_system_metrics"] = log_system_metrics

    monkeypatch.setattr("poc.tracking.mlflow_logger.MLflowLogger", _FakeMLflowLogger)
    create_logger(
        {
            "enabled": True,
            "tracking_uri": f"sqlite:///{tmp_path / 'mlflow.db'}",
            "experiment_name": "test-exp",
            "log_system_metrics": True,
        }
    )
    assert captured["log_system_metrics"] is True
