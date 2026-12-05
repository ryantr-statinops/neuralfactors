"""Versioned model artifact serialization and bundle loading for AlphaEngine."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from neuralfactor.alpha.confidence import ConfidenceEstimator
from neuralfactor.models.baselines import LinearRidgeBaseline, MLPBaseline
from neuralfactor.models.net import NeuralFactorNet

WEIGHTS_FILENAME = "weights.pt"
METADATA_FILENAME = "metadata.json"


@dataclass(frozen=True)
class ArtifactBundle:
    """Self-contained inference bundle loaded from disk."""

    model: nn.Module
    model_type: str
    model_version: str
    factor_columns: list[str]
    context_columns: list[str]
    normalizer_config: dict[str, Any]
    signal_config: dict[str, Any]
    confidence_estimator: ConfidenceEstimator


def resolve_device(device: str = "auto") -> torch.device:
    """Resolve `'auto'` to CUDA if available, otherwise CPU."""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def build_model_from_metadata(model_type: str, model_kwargs: Mapping[str, Any]) -> nn.Module:
    """Instantiate a NeuralFactor model or baseline from serialized constructor kwargs."""
    kwargs = dict(model_kwargs)
    if model_type == "linear_ridge":
        return LinearRidgeBaseline(**kwargs)
    if model_type == "mlp_baseline":
        return MLPBaseline(**kwargs)
    if model_type in {"dcn_only", "dcn_film", "neuralfactor_full", "neuralfactor"}:
        return NeuralFactorNet(**kwargs)
    raise ValueError(f"Unsupported model_type '{model_type}'.")


def save_artifact_bundle(
    output_dir: str | Path,
    model: nn.Module,
    model_type: str,
    model_kwargs: Mapping[str, Any],
    factor_columns: Sequence[str],
    context_columns: Sequence[str] = (),
    model_version: str = "v0.1.0",
    normalizer_config: Mapping[str, Any] | None = None,
    signal_config: Mapping[str, Any] | None = None,
    confidence_estimator: ConfidenceEstimator | None = None,
) -> Path:
    """Persist model weights, schema metadata, normalizer, and confidence state."""
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)

    torch.save(model.state_dict(), target / WEIGHTS_FILENAME)

    est = confidence_estimator if confidence_estimator is not None else ConfidenceEstimator()
    metadata = {
        "model_type": model_type,
        "model_version": model_version,
        "model_kwargs": dict(model_kwargs),
        "factor_columns": list(factor_columns),
        "context_columns": list(context_columns),
        "normalizer": dict(
            normalizer_config or {"method": "cross_sectional_zscore", "clip_sigma": 3.0}
        ),
        "signal_config": dict(
            signal_config or {"top_quantile": 0.2, "bottom_quantile": 0.2, "min_confidence": 0.0}
        ),
        "confidence": est.to_dict(),
    }
    (target / METADATA_FILENAME).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return target


def load_artifact_bundle(artifact_dir: str | Path, device: str = "auto") -> ArtifactBundle:
    """Load a serialized `ArtifactBundle` in eval mode onto the requested device."""
    target = Path(artifact_dir)
    meta_path = target / METADATA_FILENAME
    weights_path = target / WEIGHTS_FILENAME
    if not meta_path.exists() or not weights_path.exists():
        raise FileNotFoundError(
            f"Artifact directory '{target}' must contain '{METADATA_FILENAME}' and '{WEIGHTS_FILENAME}'."
        )

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    resolved_device = resolve_device(device)
    model = build_model_from_metadata(metadata["model_type"], metadata["model_kwargs"])
    state_dict = torch.load(weights_path, map_location=resolved_device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(resolved_device)
    model.eval()

    return ArtifactBundle(
        model=model,
        model_type=str(metadata["model_type"]),
        model_version=str(metadata["model_version"]),
        factor_columns=list(metadata["factor_columns"]),
        context_columns=list(metadata.get("context_columns", [])),
        normalizer_config=dict(metadata.get("normalizer", {})),
        signal_config=dict(metadata.get("signal_config", {})),
        confidence_estimator=ConfidenceEstimator.from_dict(metadata.get("confidence", {})),
    )
