"""Data-agnostic input adapters for external market and factor sources."""

from poc.data.adapters.base import AdaptedInputs, BaseDataAdapter
from poc.data.adapters.dataframe import DataFrameAdapter

__all__ = ["AdaptedInputs", "BaseDataAdapter", "DataFrameAdapter"]
