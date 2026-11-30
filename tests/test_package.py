"""Smoke tests for the top-level package metadata and module layout."""

import importlib
from importlib.metadata import version

import neuralfactor

SUBMODULES = ["data", "factors", "models", "engine", "backtest"]


def test_version_matches_installed_metadata():
    assert neuralfactor.__version__ == version("neuralfactor")


def test_domain_submodules_are_importable():
    for name in SUBMODULES:
        module = importlib.import_module(f"neuralfactor.{name}")
        assert module.__name__ == f"neuralfactor.{name}"
