"""Unit tests for NullLogger fallback and tracking factory."""

import pytest

from neuralfactor.tracking.mlflow_logger import NullLogger, create_logger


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
