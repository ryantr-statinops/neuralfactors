"""Market panel ingestion, calendar alignment, and forward return label construction."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from poc.data.schema import (
    PANEL_INDEX_NAMES,
    RAW_MARKET_COLUMNS,
    validate_market_panel,
)


def _read_table(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported file format '{path.suffix}'. Expected .parquet or .csv.")


def load_market_panel(
    source: str | Path | pd.DataFrame,
    tickers: Sequence[str] | None = None,
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Load and align a market OHLCV panel without forward-filling missing asset histories.

    Args:
        source: Path to a `.parquet`/`.csv` file, directory of per-ticker files, or DataFrame.
        tickers: Optional subset of tickers to retain.
        start: Inclusive start date filter.
        end: Inclusive end date filter.
    """
    if isinstance(source, pd.DataFrame):
        df = source.copy()
    else:
        path = Path(source)
        if path.is_dir():
            frames: list[pd.DataFrame] = []
            target_tickers = set(tickers) if tickers is not None else None
            for file_path in sorted(path.iterdir()):
                if file_path.suffix not in {".parquet", ".csv"}:
                    continue
                ticker_name = file_path.stem
                if target_tickers is not None and ticker_name not in target_tickers:
                    continue
                part = _read_table(file_path)
                if "ticker" not in part.columns and not isinstance(part.index, pd.MultiIndex):
                    part["ticker"] = ticker_name
                frames.append(part)
            if not frames:
                raise FileNotFoundError(f"No market data files found in '{path}'.")
            df = pd.concat(frames, ignore_index=False)
        else:
            df = _read_table(path)

    if not isinstance(df.index, pd.MultiIndex):
        if "date" not in df.columns or "ticker" not in df.columns:
            raise ValueError("Market table must have MultiIndex ['date', 'ticker'] or columns.")
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
        df["ticker"] = df["ticker"].astype(str)
        df = df.set_index(["date", "ticker"])

    dates = pd.to_datetime(df.index.get_level_values(0)).tz_localize(None)
    tickers_idx = df.index.get_level_values(1).astype(str)
    df.index = pd.MultiIndex.from_arrays([dates, tickers_idx], names=list(PANEL_INDEX_NAMES))
    df = df.sort_index()

    if tickers is not None:
        df = df.loc[df.index.get_level_values("ticker").isin(list(tickers))]
    if start is not None:
        start_ts = pd.Timestamp(start).tz_localize(None)
        df = df.loc[df.index.get_level_values("date") >= start_ts]
    if end is not None:
        end_ts = pd.Timestamp(end).tz_localize(None)
        df = df.loc[df.index.get_level_values("date") <= end_ts]

    return validate_market_panel(df, required_columns=RAW_MARKET_COLUMNS)


def compute_forward_returns(
    panel: pd.DataFrame,
    horizon_days: int = 5,
    price_field: str = "adj_close",
    return_type: str = "log",
) -> pd.Series:
    """Compute forward return labels y_{i,t} strictly within each ticker's observed history."""
    if horizon_days < 1:
        raise ValueError("horizon_days must be >= 1.")
    if price_field not in panel.columns:
        raise KeyError(f"Price field '{price_field}' not found in panel.")

    validate_market_panel(panel, required_columns=(price_field,))
    prices = panel[price_field]
    future_prices = prices.groupby(level="ticker", group_keys=False).shift(-horizon_days)

    if return_type == "log":
        labels = np.log(future_prices / prices)
    elif return_type == "simple":
        labels = (future_prices / prices) - 1.0
    else:
        raise ValueError(f"Unsupported return_type '{return_type}'. Expected 'log' or 'simple'.")

    labels.name = f"fwd_return_{horizon_days}d"
    return labels


def load_yield_spread(
    source: str | Path,
    value_column: str | None = None,
) -> pd.Series:
    """Load a causal macro yield-spread series (e.g. FRED T10Y2Y) indexed by `date`.

    Supports `.parquet` and `.csv` files (including raw FRED CSVs with `.` missing markers).
    """
    path = Path(source)
    df = _read_table(path)

    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
        df = df.set_index("date")
    elif "observation_date" in df.columns:
        df["observation_date"] = pd.to_datetime(df["observation_date"]).dt.tz_localize(None)
        df = df.set_index("observation_date")
    elif isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index).tz_localize(None)
    else:
        raise ValueError("Yield spread file must contain a 'date' column or DatetimeIndex.")

    col = value_column
    if col is None:
        for candidate in ("yield_spread", "T10Y2Y", "value"):
            if candidate in df.columns:
                col = candidate
                break
        if col is None:
            if len(df.columns) != 1:
                raise ValueError(
                    f"Cannot infer yield spread column from {list(df.columns)}; pass `value_column`."
                )
            col = str(df.columns[0])

    series = pd.to_numeric(df[col], errors="coerce").dropna()
    series.index = pd.DatetimeIndex(series.index, name="date")
    series = series[~series.index.duplicated(keep="last")].sort_index()
    series.name = "yield_spread"
    return series
