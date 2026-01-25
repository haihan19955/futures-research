"""Composite indicator for combining multiple indicators."""
import pandas as pd
from typing import List, Dict, Union

from .base_indicator import BaseIndicator


class CompositeIndicator(BaseIndicator):
    """
    Composite indicator that combines multiple indicators.

    Useful for creating complex features from multiple base indicators.
    """

    def __init__(
        self,
        indicators: List[BaseIndicator],
        name: str = "Composite",
    ):
        """
        Initialize composite indicator.

        Args:
            indicators: List of indicator instances
            name: Name for the composite indicator
        """
        super().__init__(name=name)
        self.indicators = indicators

        if not indicators:
            raise ValueError("At least one indicator required")

    def calculate(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate all indicators and combine results.

        Args:
            data: Input DataFrame

        Returns:
            DataFrame with all indicator columns
        """
        results = {}

        for indicator in self.indicators:
            result = indicator.calculate(data)

            if isinstance(result, pd.Series):
                # Single column result
                results[indicator.name] = result
            elif isinstance(result, pd.DataFrame):
                # Multi-column result - prefix with indicator name
                for col in result.columns:
                    column_name = f"{indicator.name}_{col}"
                    results[column_name] = result[col]

        return pd.DataFrame(results, index=data.index)

    def get_indicator(self, name: str) -> BaseIndicator:
        """
        Get indicator by name.

        Args:
            name: Indicator name

        Returns:
            Indicator instance

        Raises:
            KeyError: If indicator not found
        """
        for indicator in self.indicators:
            if indicator.name == name:
                return indicator

        raise KeyError(f"Indicator not found: {name}")

    def add_indicator(self, indicator: BaseIndicator) -> None:
        """
        Add an indicator to the composite.

        Args:
            indicator: Indicator to add
        """
        self.indicators.append(indicator)

    def __len__(self) -> int:
        """Return number of indicators."""
        return len(self.indicators)

    def __repr__(self) -> str:
        """String representation."""
        indicator_names = [ind.name for ind in self.indicators]
        return f"CompositeIndicator({len(self)} indicators: {indicator_names})"
