"""Architecture boundary, package metadata, and submodule layout checks."""

from __future__ import annotations

import ast
import importlib
from importlib.metadata import version
from pathlib import Path

import pytest

import poc

SRC_ROOT = Path(__file__).resolve().parents[2] / "src"

POC_SUBMODULES = [
    "artifacts",
    "artifacts.confidence",
    "artifacts.serialization",
    "backtest",
    "data",
    "data.adapters",
    "evaluation",
    "factors",
    "models",
    "tracking",
    "viz",
]

APPLICATION_SUBMODULES = [
    "sdk",
    "sdk.confidence",
    "sdk.engine",
    "sdk.ranking",
    "sdk.signals",
    "cli",
    "cli.main",
    "api",
    "api.app",
    "api.schemas",
]

FORBIDDEN_POC_INTERNAL_IMPORTS: dict[str, set[str]] = {
    "models": {"data", "factors", "evaluation", "backtest", "artifacts", "tracking", "viz"},
    "data": {"factors", "models", "evaluation", "backtest", "artifacts", "tracking", "viz"},
    "factors": {"models", "evaluation", "backtest", "artifacts", "tracking", "viz"},
}


def _iter_imported_modules(py_file: Path) -> list[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            modules.append(node.module)
    return modules


@pytest.mark.quick
def test_version_matches_installed_metadata():
    assert poc.__version__ == version("neuralfactor")


@pytest.mark.quick
def test_poc_and_application_submodules_are_importable():
    for name in POC_SUBMODULES:
        module = importlib.import_module(f"poc.{name}")
        assert module.__name__ == f"poc.{name}"
    for name in APPLICATION_SUBMODULES:
        module = importlib.import_module(f"application.{name}")
        assert module.__name__ == f"application.{name}"


@pytest.mark.quick
def test_poc_layer_never_imports_application_or_legacy_package():
    poc_dir = SRC_ROOT / "poc"
    violations: list[str] = []
    for py_file in sorted(poc_dir.rglob("*.py")):
        for mod in _iter_imported_modules(py_file):
            root = mod.split(".", 1)[0]
            if root in {"application", "neuralfactor"}:
                violations.append(f"{py_file.relative_to(SRC_ROOT)} imports '{mod}'")
    assert not violations, "Layer boundary violations in src/poc:\n" + "\n".join(violations)


@pytest.mark.quick
def test_poc_internal_module_dag_is_acyclic():
    poc_dir = SRC_ROOT / "poc"
    violations: list[str] = []
    for subpkg, forbidden in FORBIDDEN_POC_INTERNAL_IMPORTS.items():
        for py_file in sorted((poc_dir / subpkg).rglob("*.py")):
            for mod in _iter_imported_modules(py_file):
                parts = mod.split(".")
                if parts[0] == "poc" and len(parts) > 1 and parts[1] in forbidden:
                    violations.append(f"{py_file.relative_to(SRC_ROOT)} imports '{mod}'")
    assert not violations, "Internal PoC DAG violations:\n" + "\n".join(violations)
