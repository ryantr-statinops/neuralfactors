"""Deterministic training runner for NeuralFactor variants A0-A4."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from poc.artifacts.serialization import build_model_from_metadata, resolve_device
from poc.data.dataset import CrossSectionalDataset
from poc.models.losses import pearson_ic_loss, soft_rank_spearman_loss
from poc.tracking.mlflow_logger import BaseExperimentLogger, NullLogger

ABLATION_VARIANTS: tuple[str, ...] = (
    "linear_ridge",
    "mlp_baseline",
    "dcn_only",
    "dcn_film",
    "neuralfactor_full",
)


@dataclass(frozen=True)
class TrainingResult:
    """Trained model, constructor kwargs, and epoch loss history."""

    model: nn.Module
    model_type: str
    model_kwargs: dict[str, Any]
    train_losses: list[float]
    val_losses: list[float]


def build_variant_model(
    variant: str,
    num_factors: int,
    context_dim: int = 3,
    model_cfg: Mapping[str, Any] | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Construct an ablation variant (`A0`-`A4`) and return `(model, model_kwargs)`."""
    cfg = dict(model_cfg or {})
    dcn_cfg = dict(cfg.get("dcn", {}))
    film_cfg = dict(cfg.get("film", {}))
    mlp_cfg = dict(cfg.get("mlp", {}))
    activation = str(cfg.get("activation", "gelu"))

    if variant == "linear_ridge":
        kwargs: dict[str, Any] = {"num_factors": num_factors}
    elif variant == "mlp_baseline":
        kwargs = {
            "num_factors": num_factors,
            "hidden_dims": list(mlp_cfg.get("hidden_dims", [128, 64])),
            "dropout": float(mlp_cfg.get("dropout", 0.2)),
            "activation": activation,
        }
    elif variant == "dcn_only":
        kwargs = {
            "num_factors": num_factors,
            "context_dim": context_dim,
            "num_cross_layers": int(dcn_cfg.get("num_cross_layers", 2)),
            "cross_rank": dcn_cfg.get("cross_rank"),
            "film_hidden_dims": list(film_cfg.get("context_hidden_dims", [32, 32])),
            "mlp_hidden_dims": [],
            "dropout": float(mlp_cfg.get("dropout", 0.2)),
            "activation": activation,
            "use_film": False,
        }
    elif variant == "dcn_film":
        kwargs = {
            "num_factors": num_factors,
            "context_dim": context_dim,
            "num_cross_layers": int(dcn_cfg.get("num_cross_layers", 2)),
            "cross_rank": dcn_cfg.get("cross_rank"),
            "film_hidden_dims": list(film_cfg.get("context_hidden_dims", [32, 32])),
            "mlp_hidden_dims": [],
            "dropout": float(mlp_cfg.get("dropout", 0.2)),
            "activation": activation,
            "use_film": True,
        }
    elif variant == "neuralfactor_full":
        kwargs = {
            "num_factors": num_factors,
            "context_dim": context_dim,
            "num_cross_layers": int(dcn_cfg.get("num_cross_layers", 2)),
            "cross_rank": dcn_cfg.get("cross_rank"),
            "film_hidden_dims": list(film_cfg.get("context_hidden_dims", [32, 32])),
            "mlp_hidden_dims": list(mlp_cfg.get("hidden_dims", [128, 64])),
            "dropout": float(mlp_cfg.get("dropout", 0.2)),
            "activation": activation,
            "use_film": True,
        }
    else:
        raise ValueError(
            f"Unknown ablation variant '{variant}'. Expected one of {ABLATION_VARIANTS}."
        )

    return build_model_from_metadata(variant, kwargs), kwargs


def _compute_loss(
    preds: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    loss_name: str,
    temperature: float,
) -> torch.Tensor:
    if loss_name == "pearson_ic":
        return pearson_ic_loss(preds, targets, mask=mask)
    if loss_name == "soft_rank_spearman":
        return soft_rank_spearman_loss(preds, targets, mask=mask, temperature=temperature)
    raise ValueError(f"Unsupported loss '{loss_name}'.")


def train_model(
    model: nn.Module,
    model_type: str,
    model_kwargs: Mapping[str, Any],
    train_dataset: CrossSectionalDataset,
    val_dataset: CrossSectionalDataset | None = None,
    loss_name: str = "soft_rank_spearman",
    temperature: float = 0.1,
    epochs: int = 30,
    batch_size: int = 1,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 10,
    seed: int = 42,
    device: str = "auto",
    logger: BaseExperimentLogger | None = None,
) -> TrainingResult:
    """Train a NeuralFactor or baseline model deterministically with early stopping."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    resolved = resolve_device(device)
    model = model.to(resolved)
    exp_logger = logger if logger is not None else NullLogger()

    if model_type == "linear_ridge" and hasattr(model, "fit_closed_form"):
        model.fit_closed_form(
            train_dataset.x.to(resolved),
            train_dataset.y.to(resolved),
            mask=train_dataset.mask.to(resolved),
        )
        with torch.no_grad():
            preds = model(train_dataset.x.to(resolved), mask=train_dataset.mask.to(resolved))
            loss_val = float(
                _compute_loss(
                    preds,
                    train_dataset.y.to(resolved),
                    train_dataset.mask.to(resolved),
                    loss_name,
                    temperature,
                ).item()
            )
        exp_logger.log_metrics({"train_loss": loss_val}, step=1)
        return TrainingResult(
            model=model,
            model_type=model_type,
            model_kwargs=dict(model_kwargs),
            train_losses=[loss_val],
            val_losses=[],
        )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loader = DataLoader(train_dataset, batch_size=max(1, batch_size), shuffle=False)
    val_loader = (
        DataLoader(val_dataset, batch_size=1, shuffle=False) if val_dataset is not None else None
    )

    train_losses: list[float] = []
    val_losses: list[float] = []
    best_val = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_losses: list[float] = []
        for batch in loader:
            x = batch["x"].to(resolved)
            y = batch["y"].to(resolved)
            mask = batch["mask"].to(resolved)
            z = batch["z"].to(resolved) if "z" in batch else None

            optimizer.zero_grad()
            preds = model(x, z=z, mask=mask)
            loss = _compute_loss(preds, y, mask, loss_name, temperature)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_losses.append(float(loss.item()))

        mean_train = float(np.mean(epoch_losses))
        train_losses.append(mean_train)
        metrics: dict[str, float] = {"train_loss": mean_train}

        if val_loader is not None:
            model.eval()
            v_losses: list[float] = []
            with torch.no_grad():
                for batch in val_loader:
                    x = batch["x"].to(resolved)
                    y = batch["y"].to(resolved)
                    mask = batch["mask"].to(resolved)
                    z = batch["z"].to(resolved) if "z" in batch else None
                    preds = model(x, z=z, mask=mask)
                    v_loss = _compute_loss(preds, y, mask, loss_name, temperature)
                    v_losses.append(float(v_loss.item()))
            mean_val = float(np.mean(v_losses))
            val_losses.append(mean_val)
            metrics["val_loss"] = mean_val

            if mean_val < best_val - 1e-6:
                best_val = mean_val
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    exp_logger.log_metrics(metrics, step=epoch)
                    break

        exp_logger.log_metrics(metrics, step=epoch)

    if best_state is not None:
        model.load_state_dict({k: v.to(resolved) for k, v in best_state.items()})

    return TrainingResult(
        model=model,
        model_type=model_type,
        model_kwargs=dict(model_kwargs),
        train_losses=train_losses,
        val_losses=val_losses,
    )
