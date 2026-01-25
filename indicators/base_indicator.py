"""Base indicator class."""
from abc import ABC, abstractmethod
from typing import Union, Dict, Any
import pandas as pd
import numpy as np


class BaseIndicator(ABC):
    """
    Abstract base class for technical indicators.

    All indicators should inherit from this class and implement the calculate method.
    """

    def __init__(self, name: str = None):
        """
        Initialize indicator.

        Args:
            name: Indicator name (auto-generated if not provided)
        """
        self.name = name or self.__class__.__name__
        self._result_cache = None

    @abstractmethod
    def calculate(self, data: pd.DataFrame) -> Union[pd.Series, pd.DataFrame]:
        """
        Calculate indicator values.

        Args:
            data: Input DataFrame with OHLCV data

        Returns:
            Series or DataFrame with indicator values
        """
        pass

    def __call__(self, data: pd.DataFrame) -> Union[pd.Series, pd.DataFrame]:
        """
        Allow indicator to be called as a function.

        Args:
            data: Input DataFrame

        Returns:
            Calculated indicator values
        """
        return self.calculate(data)

    def validate_data(self, data: pd.DataFrame, required_cols: list = None) -> None:
        """
        Validate input data.

        Args:
            data: Input DataFrame
            required_cols: List of required columns

        Raises:
            ValueError: If data is invalid
        """
        if data.empty:
            raise ValueError(f"{self.name}: Input data is empty")

        if required_cols:
            missing_cols = set(required_cols) - set(data.columns)
            if missing_cols:
                raise ValueError(
                    f"{self.name}: Missing required columns: {missing_cols}"
                )

    def get_parameters(self) -> Dict[str, Any]:
        """
        Get indicator parameters.

        Returns:
            Dictionary of parameters
        """
        # Get all non-private attributes
        params = {
            k: v for k, v in self.__dict__.items()
            if not k.startswith('_') and k != 'name'
        }
        return params

    def __repr__(self) -> str:
        """String representation."""
        params = self.get_parameters()
        param_str = ", ".join(f"{k}={v}" for k, v in params.items())
        return f"{self.name}({param_str})"
