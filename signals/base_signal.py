"""Base signal class."""
from abc import ABC, abstractmethod
from typing import Dict, Any
import pandas as pd
import numpy as np

from ..utils import get_logger

logger = get_logger(__name__)


class BaseSignal(ABC):
    """
    Abstract base class for trading signals.

    Signals generate values indicating trading direction:
    - 1: Long signal
    - 0: Neutral/no position
    - -1: Short signal
    """

    def __init__(self, name: str = None):
        """
        Initialize signal.

        Args:
            name: Signal name (auto-generated if not provided)
        """
        self.name = name or self.__class__.__name__

    @abstractmethod
    def generate(self, data: pd.DataFrame) -> pd.Series:
        """
        Generate trading signals.

        Args:
            data: DataFrame with market data

        Returns:
            Series with signal values (1, 0, -1)
        """
        pass

    def __call__(self, data: pd.DataFrame) -> pd.Series:
        """
        Allow signal to be called as a function.

        Args:
            data: Input DataFrame

        Returns:
            Generated signals
        """
        return self.generate(data)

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
        Get signal parameters.

        Returns:
            Dictionary of parameters
        """
        params = {
            k: v for k, v in self.__dict__.items()
            if not k.startswith('_') and k != 'name'
        }
        return params

    def calculate_signal_statistics(
        self,
        signals: pd.Series,
        returns: pd.Series,
    ) -> Dict[str, float]:
        """
        Calculate signal performance statistics.

        Args:
            signals: Series with signal values
            returns: Series with forward returns

        Returns:
            Dictionary with statistics
        """
        # Align signals and returns
        aligned_signals, aligned_returns = signals.align(returns, join='inner')

        if len(aligned_signals) == 0:
            return {}

        # Calculate statistics for long signals
        long_mask = aligned_signals == 1
        long_returns = aligned_returns[long_mask]

        # Calculate statistics for short signals
        short_mask = aligned_signals == -1
        short_returns = aligned_returns[short_mask]

        stats = {
            'total_signals': (aligned_signals != 0).sum(),
            'long_signals': long_mask.sum(),
            'short_signals': short_mask.sum(),
            'neutral_periods': (aligned_signals == 0).sum(),
        }

        if len(long_returns) > 0:
            stats['long_win_rate'] = (long_returns > 0).sum() / len(long_returns)
            stats['long_avg_return'] = long_returns.mean()
            stats['long_sharpe'] = (
                long_returns.mean() / long_returns.std() * np.sqrt(252)
                if long_returns.std() > 0 else 0
            )
        else:
            stats['long_win_rate'] = 0
            stats['long_avg_return'] = 0
            stats['long_sharpe'] = 0

        if len(short_returns) > 0:
            stats['short_win_rate'] = (short_returns < 0).sum() / len(short_returns)
            stats['short_avg_return'] = -short_returns.mean()  # Invert for shorts
            stats['short_sharpe'] = (
                -short_returns.mean() / short_returns.std() * np.sqrt(252)
                if short_returns.std() > 0 else 0
            )
        else:
            stats['short_win_rate'] = 0
            stats['short_avg_return'] = 0
            stats['short_sharpe'] = 0

        # Overall statistics
        signal_returns = aligned_returns * aligned_signals
        if len(signal_returns) > 0:
            stats['overall_return'] = signal_returns.sum()
            stats['overall_sharpe'] = (
                signal_returns.mean() / signal_returns.std() * np.sqrt(252)
                if signal_returns.std() > 0 else 0
            )

        return stats

    def to_position(
        self,
        signals: pd.Series,
        hold_periods: int = 1,
    ) -> pd.Series:
        """
        Convert signals to position series.

        Args:
            signals: Series with signal values
            hold_periods: Number of periods to hold position

        Returns:
            Series with positions
        """
        positions = pd.Series(0, index=signals.index)

        for i in range(len(signals)):
            if signals.iloc[i] != 0:
                # Enter position
                end_idx = min(i + hold_periods, len(signals))
                positions.iloc[i:end_idx] = signals.iloc[i]

        return positions

    def __repr__(self) -> str:
        """String representation."""
        params = self.get_parameters()
        param_str = ", ".join(f"{k}={v}" for k, v in params.items())
        return f"{self.name}({param_str})"
