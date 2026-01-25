"""Base data loader interface."""
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Optional
import pandas as pd


class BaseDataLoader(ABC):
    """
    Abstract base class for data loaders.

    All data loaders must implement this interface to ensure consistent
    data format across different data sources.
    """

    @abstractmethod
    def load_data(
        self,
        symbol: str,
        start_date: datetime,
        end_date: datetime,
        resolution: str = "daily",
    ) -> pd.DataFrame:
        """
        Load market data for a given symbol and date range.

        Args:
            symbol: Instrument symbol
            start_date: Start date
            end_date: End date
            resolution: Data resolution ('tick', 'second', 'minute', 'hourly', 'daily')

        Returns:
            DataFrame with standardized schema:
                - index: DatetimeIndex
                - columns: ['open', 'high', 'low', 'close', 'volume']
                - optional: ['open_interest']
        """
        pass

    @abstractmethod
    def get_available_symbols(self) -> list[str]:
        """
        Get list of available symbols.

        Returns:
            List of symbol strings
        """
        pass

    @abstractmethod
    def get_symbol_metadata(self, symbol: str) -> dict:
        """
        Get metadata for a symbol.

        Args:
            symbol: Instrument symbol

        Returns:
            Dictionary containing metadata (multiplier, exchange, etc.)
        """
        pass

    def validate_data(self, df: pd.DataFrame) -> bool:
        """
        Validate that data conforms to expected schema.

        Args:
            df: DataFrame to validate

        Returns:
            True if valid

        Raises:
            ValueError: If data doesn't conform to schema
        """
        required_columns = ['open', 'high', 'low', 'close', 'volume']

        if not isinstance(df.index, pd.DatetimeIndex):
            raise ValueError("DataFrame must have DatetimeIndex")

        missing_cols = set(required_columns) - set(df.columns)
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")

        # Check for negative prices
        price_cols = ['open', 'high', 'low', 'close']
        if (df[price_cols] < 0).any().any():
            raise ValueError("Negative prices detected")

        # Check OHLC logic
        if (df['high'] < df['low']).any():
            raise ValueError("High < Low detected")

        if (df['high'] < df['close']).any() or (df['high'] < df['open']).any():
            raise ValueError("High < Close or High < Open detected")

        if (df['low'] > df['close']).any() or (df['low'] > df['open']).any():
            raise ValueError("Low > Close or Low > Open detected")

        return True

    def standardize_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Standardize column names to lowercase.

        Args:
            df: Input DataFrame

        Returns:
            DataFrame with standardized column names
        """
        df = df.copy()
        df.columns = df.columns.str.lower()
        return df
