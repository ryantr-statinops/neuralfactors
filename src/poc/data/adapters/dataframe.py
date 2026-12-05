"""In-memory pandas DataFrame adapter supporting flat or MultiIndex panels."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from neuralfactor.data.adapters.base import AdaptedInputs, BaseDataAdapter
from neuralfactor.data.schema import CONTEXT_INDEX_NAME, PANEL_INDEX_NAMES


class DataFrameAdapter(BaseDataAdapter):
    """Convert flat or MultiIndex pandas DataFrames into canonical `AdaptedInputs`."""

    def __init__(self, date_col: str = "date", ticker_col: str = "ticker") -> None:
        self.date_col = date_col
        self.ticker_col = ticker_col

    def _normalize_panel(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        if not isinstance(out.index, pd.MultiIndex):
            if self.date_col not in out.columns or self.ticker_col not in out.columns:
                raise ValueError(
                    f"Flat factor DataFrame must contain '{self.date_col}' and '{self.ticker_col}'."
                )
            out[self.date_col] = pd.to_datetime(out[self.date_col]).dt.tz_localize(None)
            out[self.ticker_col] = out[self.ticker_col].astype(str)
            out = out.set_index([self.date_col, self.ticker_col])

        out.index = out.index.set_names(list(PANEL_INDEX_NAMES))
        dates = pd.to_datetime(out.index.get_level_values("date")).tz_localize(None)
        tickers = out.index.get_level_values("ticker").astype(str)
        out.index = pd.MultiIndex.from_arrays([dates, tickers], names=list(PANEL_INDEX_NAMES))
        return out.sort_index()

    def _normalize_context(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        if not isinstance(out.index, pd.DatetimeIndex):
            if self.date_col not in out.columns:
                raise ValueError(f"Flat context DataFrame must contain '{self.date_col}'.")
            out[self.date_col] = pd.to_datetime(out[self.date_col]).dt.tz_localize(None)
            out = out.set_index(self.date_col)
        out.index = pd.to_datetime(out.index).tz_localize(None)
        out.index.name = CONTEXT_INDEX_NAME
        return out.sort_index()

    def adapt(
        self,
        factors: pd.DataFrame,
        context: pd.DataFrame | None = None,
        factor_columns: Sequence[str] | None = None,
        context_columns: Sequence[str] | None = None,
        as_of: str | pd.Timestamp | None = None,
    ) -> AdaptedInputs:
        panel = self._normalize_panel(factors)
        ctx = self._normalize_context(context) if context is not None else None

        # Enforce point-in-time cutoff so no observations beyond as_of can enter inference.
        if as_of is not None:
            cutoff = pd.Timestamp(as_of).tz_localize(None)
            panel = panel.loc[panel.index.get_level_values("date") <= cutoff]
            if ctx is not None:
                ctx = ctx.loc[ctx.index <= cutoff]

        return self.panel_to_tensors(
            factor_panel=panel,
            context_frame=ctx,
            factor_columns=factor_columns,
            context_columns=context_columns,
        )
