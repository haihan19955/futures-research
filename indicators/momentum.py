"""Momentum-based technical indicators."""
import pandas as pd
import numpy as np
from typing import Union

from .base_indicator import BaseIndicator


class SimpleMovingAverage(BaseIndicator):
    """Simple Moving Average (SMA)."""

    def __init__(self, period: int = 20, column: str = "close"):
        """
        Initialize SMA.

        Args:
            period: Lookback period
            column: Column to calculate SMA on
        """
        super().__init__(name=f"SMA_{period}")
        self.period = period
        self.column = column

    def calculate(self, data: pd.DataFrame) -> pd.Series:
        """
        Calculate SMA.

        Args:
            data: Input DataFrame

        Returns:
            Series with SMA values
        """
        self.validate_data(data, [self.column])
        return data[self.column].rolling(window=self.period).mean()


class ExponentialMovingAverage(BaseIndicator):
    """Exponential Moving Average (EMA)."""

    def __init__(self, period: int = 20, column: str = "close"):
        """
        Initialize EMA.

        Args:
            period: Lookback period
            column: Column to calculate EMA on
        """
        super().__init__(name=f"EMA_{period}")
        self.period = period
        self.column = column

    def calculate(self, data: pd.DataFrame) -> pd.Series:
        """
        Calculate EMA.

        Args:
            data: Input DataFrame

        Returns:
            Series with EMA values
        """
        self.validate_data(data, [self.column])
        return data[self.column].ewm(span=self.period, adjust=False).mean()


class RSI(BaseIndicator):
    """Relative Strength Index."""

    def __init__(self, period: int = 14, column: str = "close"):
        """
        Initialize RSI.

        Args:
            period: Lookback period
            column: Column to calculate RSI on
        """
        super().__init__(name=f"RSI_{period}")
        self.period = period
        self.column = column

    def calculate(self, data: pd.DataFrame) -> pd.Series:
        """
        Calculate RSI.

        Args:
            data: Input DataFrame

        Returns:
            Series with RSI values (0-100)
        """
        self.validate_data(data, [self.column])

        # Calculate price changes
        delta = data[self.column].diff()

        # Separate gains and losses
        gains = delta.where(delta > 0, 0.0)
        losses = -delta.where(delta < 0, 0.0)

        # Calculate average gains and losses
        avg_gains = gains.ewm(span=self.period, adjust=False).mean()
        avg_losses = losses.ewm(span=self.period, adjust=False).mean()

        # Calculate RS and RSI
        rs = avg_gains / avg_losses
        rsi = 100 - (100 / (1 + rs))

        return rsi


class MACD(BaseIndicator):
    """Moving Average Convergence Divergence."""

    def __init__(
        self,
        fast_period: int = 12,
        slow_period: int = 26,
        signal_period: int = 9,
        column: str = "close",
    ):
        """
        Initialize MACD.

        Args:
            fast_period: Fast EMA period
            slow_period: Slow EMA period
            signal_period: Signal line period
            column: Column to calculate MACD on
        """
        super().__init__(name="MACD")
        self.fast_period = fast_period
        self.slow_period = slow_period
        self.signal_period = signal_period
        self.column = column

    def calculate(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate MACD.

        Args:
            data: Input DataFrame

        Returns:
            DataFrame with 'macd', 'signal', and 'histogram' columns
        """
        self.validate_data(data, [self.column])

        # Calculate EMAs
        fast_ema = data[self.column].ewm(span=self.fast_period, adjust=False).mean()
        slow_ema = data[self.column].ewm(span=self.slow_period, adjust=False).mean()

        # MACD line
        macd_line = fast_ema - slow_ema

        # Signal line
        signal_line = macd_line.ewm(span=self.signal_period, adjust=False).mean()

        # Histogram
        histogram = macd_line - signal_line

        return pd.DataFrame({
            'macd': macd_line,
            'signal': signal_line,
            'histogram': histogram,
        }, index=data.index)


class RateOfChange(BaseIndicator):
    """Rate of Change (ROC) indicator."""

    def __init__(self, period: int = 10, column: str = "close"):
        """
        Initialize ROC.

        Args:
            period: Lookback period
            column: Column to calculate ROC on
        """
        super().__init__(name=f"ROC_{period}")
        self.period = period
        self.column = column

    def calculate(self, data: pd.DataFrame) -> pd.Series:
        """
        Calculate ROC.

        Args:
            data: Input DataFrame

        Returns:
            Series with ROC values (percentage)
        """
        self.validate_data(data, [self.column])

        # ROC = ((Current - Previous) / Previous) * 100
        current = data[self.column]
        previous = data[self.column].shift(self.period)

        roc = ((current - previous) / previous) * 100

        return roc


class Momentum(BaseIndicator):
    """Momentum indicator."""

    def __init__(self, period: int = 10, column: str = "close"):
        """
        Initialize Momentum.

        Args:
            period: Lookback period
            column: Column to calculate momentum on
        """
        super().__init__(name=f"Momentum_{period}")
        self.period = period
        self.column = column

    def calculate(self, data: pd.DataFrame) -> pd.Series:
        """
        Calculate Momentum.

        Args:
            data: Input DataFrame

        Returns:
            Series with momentum values
        """
        self.validate_data(data, [self.column])

        # Momentum = Current - Previous
        momentum = data[self.column] - data[self.column].shift(self.period)

        return momentum


class StochasticOscillator(BaseIndicator):
    """Stochastic Oscillator."""

    def __init__(
        self,
        k_period: int = 14,
        d_period: int = 3,
    ):
        """
        Initialize Stochastic Oscillator.

        Args:
            k_period: %K period
            d_period: %D period (smoothing)
        """
        super().__init__(name="Stochastic")
        self.k_period = k_period
        self.d_period = d_period

    def calculate(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate Stochastic Oscillator.

        Args:
            data: Input DataFrame

        Returns:
            DataFrame with '%K' and '%D' columns
        """
        self.validate_data(data, ['high', 'low', 'close'])

        # Calculate %K
        lowest_low = data['low'].rolling(window=self.k_period).min()
        highest_high = data['high'].rolling(window=self.k_period).max()

        k = 100 * (data['close'] - lowest_low) / (highest_high - lowest_low)

        # Calculate %D (smoothed %K)
        d = k.rolling(window=self.d_period).mean()

        return pd.DataFrame({
            '%K': k,
            '%D': d,
        }, index=data.index)
