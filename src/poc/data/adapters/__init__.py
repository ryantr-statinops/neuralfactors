"""Data-agnostic input adapters for external market and factor sources."""

from neuralfactor.data.adapters.base import AdaptedInputs, BaseDataAdapter
from neuralfactor.data.adapters.dataframe import DataFrameAdapter

__all__ = ["AdaptedInputs", "BaseDataAdapter", "DataFrameAdapter"]
