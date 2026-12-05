"""Canonical schema definitions and validation guards for market, factor, and context data."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

PANEL_INDEX_NAMES: tuple[str, str] = ("date", "ticker")
CONTEXT_INDEX_NAME: str = "date"
RAW_MARKET_COLUMNS: tuple[str, ...] = (
    "open",
    "high",
    "low",
    "close",
    "adj_close",
    "volume",
)


class DataSchemaError(ValueError):
    """Raised when an input DataFrame violates the NeuralFactor data contract."""


def _validate_panel_index(df: pd.DataFrame) -> None:
    if not isinstance(df.index, pd.MultiIndex):
        raise DataSchemaError("Panel DataFrame must use a MultiIndex ['date', 'ticker'].")
    if tuple(df.index.names) != PANEL_INDEX_NAMES:
        raise DataSchemaError(
            f"Panel index names must be {list(PANEL_INDEX_NAMES)}, got {list(df.index.names)}."
        )
    date_level = df.index.get_level_values("date")
    if not pd.api.types.is_datetime64_any_dtype(date_level):
        raise DataSchemaError("Index level 'date' must have datetime64 dtype.")
    if getattr(date_level, "tz", None) is not None:
        raise DataSchemaError("Index level 'date' must be timezone-naive.")
    if not df.index.is_monotonic_increasing:
        raise DataSchemaError("Panel index ['date', 'ticker'] must be sorted ascending.")
    if df.index.has_duplicates:
        raise DataSchemaError("Panel index contains duplicate (date, ticker) entries.")


def _validate_required_columns(df: pd.DataFrame, columns: Sequence[str], kind: str) -> None:
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise DataSchemaError(f"Missing required {kind} columns: {missing}.")
    for col in columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise DataSchemaError(f"Column '{col}' in {kind} must be numeric.")


def validate_market_panel(
    df: pd.DataFrame,
    required_columns: Sequence[str] = RAW_MARKET_COLUMNS,
) -> pd.DataFrame:
    """Validate a raw OHLCV market panel against the data schema contract."""
    _validate_panel_index(df)
    _validate_required_columns(df, required_columns, kind="market panel")

    if "volume" in df.columns and (df["volume"].dropna() < 0).any():
        raise DataSchemaError("Column 'volume' must be non-negative.")
    if "adj_close" in df.columns and (df["adj_close"].dropna() <= 0).any():
        raise DataSchemaError("Column 'adj_close' must be strictly positive.")
    return df


def validate_factor_panel(
    df: pd.DataFrame,
    factor_columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Validate a cross-sectional asset factor panel X_{i,t}."""
    _validate_panel_index(df)
    cols = list(factor_columns) if factor_columns is not None else list(df.columns)
    if not cols:
        raise DataSchemaError("Factor panel must contain at least one factor column.")
    _validate_required_columns(df, cols, kind="factor panel")
    return df


def validate_context_frame(
    df: pd.DataFrame,
    context_columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Validate a point-in-time macro/regime context DataFrame Z_t."""
    if not isinstance(df.index, pd.DatetimeIndex):
        raise DataSchemaError("Context DataFrame must use a DatetimeIndex named 'date'.")
    if df.index.name != CONTEXT_INDEX_NAME:
        raise DataSchemaError(
            f"Context index name must be '{CONTEXT_INDEX_NAME}', got '{df.index.name}'."
        )
    if df.index.tz is not None:
        raise DataSchemaError("Context DatetimeIndex must be timezone-naive.")
    if not df.index.is_monotonic_increasing:
        raise DataSchemaError("Context DatetimeIndex must be sorted ascending.")
    if df.index.has_duplicates:
        raise DataSchemaError("Context DatetimeIndex contains duplicate dates.")

    cols = list(context_columns) if context_columns is not None else list(df.columns)
    if not cols:
        raise DataSchemaError("Context DataFrame must contain at least one context column.")
    _validate_required_columns(df, cols, kind="context frame")
    return df
