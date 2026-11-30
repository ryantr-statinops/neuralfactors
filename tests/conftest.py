"""Shared pytest fixtures."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


@pytest.fixture
def load_config() -> Callable[[str], dict[str, Any]]:
    """Return a helper that parses a YAML file from the ``configs/`` directory."""

    def _load(filename: str) -> dict[str, Any]:
        with (CONFIG_DIR / filename).open(encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
        assert isinstance(data, dict), f"{filename} must contain a YAML mapping"
        return data

    return _load
