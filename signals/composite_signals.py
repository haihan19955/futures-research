"""Composite and combined signals."""
import pandas as pd
import numpy as np
from typing import List, Dict, Callable

from .base_signal import BaseSignal
from ..utils import get_logger

logger = get_logger(__name__)


class CompositeSignal(BaseSignal):
    """
    Composite signal combining multiple signals.

    Aggregates signals from multiple signal generators.
    """

    def __init__(
        self,
        signals: List[BaseSignal],
        method: str = 'majority',
        weights: List[float] = None,
        name: str = "Composite",
    ):
        """
        Initialize composite signal.

        Args:
            signals: List of signal generators
            method: Combination method ('majority', 'unanimous', 'weighted', 'any')
            weights: Weights for 'weighted' method
            name: Name for composite signal
        """
        super().__init__(name=name)
        self.signals = signals
        self.method = method
        self.weights = weights

        if method == 'weighted' and weights is None:
            raise ValueError("Weights required for weighted combination")

        if weights is not None and len(weights) != len(signals):
            raise ValueError("Number of weights must match number of signals")

    def generate(self, data: pd.DataFrame) -> pd.Series:
        """
        Generate composite signal.

        Args:
            data: DataFrame with market data

        Returns:
            Series with combined signals
        """
        # Generate all individual signals
        signal_results = []
        for signal_gen in self.signals:
            sig = signal_gen.generate(data)
            signal_results.append(sig)

        # Combine signals
        if self.method == 'majority':
            combined = self._majority_vote(signal_results)
        elif self.method == 'unanimous':
            combined = self._unanimous_vote(signal_results)
        elif self.method == 'weighted':
            combined = self._weighted_vote(signal_results, self.weights)
        elif self.method == 'any':
            combined = self._any_signal(signal_results)
        else:
            raise ValueError(f"Unknown method: {self.method}")

        return combined

    def _majority_vote(self, signals: List[pd.Series]) -> pd.Series:
        """Majority vote combination."""
        signal_df = pd.DataFrame(signals).T

        # Count votes for each direction
        long_votes = (signal_df == 1).sum(axis=1)
        short_votes = (signal_df == -1).sum(axis=1)

        result = pd.Series(0, index=signal_df.index)
        result[long_votes > short_votes] = 1
        result[short_votes > long_votes] = -1

        return result

    def _unanimous_vote(self, signals: List[pd.Series]) -> pd.Series:
        """Unanimous vote - all signals must agree."""
        signal_df = pd.DataFrame(signals).T

        result = pd.Series(0, index=signal_df.index)

        # Long only if all agree
        all_long = (signal_df == 1).all(axis=1)
        result[all_long] = 1

        # Short only if all agree
        all_short = (signal_df == -1).all(axis=1)
        result[all_short] = -1

        return result

    def _weighted_vote(
        self,
        signals: List[pd.Series],
        weights: List[float],
    ) -> pd.Series:
        """Weighted vote combination."""
        signal_df = pd.DataFrame(signals).T

        # Calculate weighted sum
        weighted_sum = (signal_df * weights).sum(axis=1)

        result = pd.Series(0, index=signal_df.index)
        result[weighted_sum > 0] = 1
        result[weighted_sum < 0] = -1

        return result

    def _any_signal(self, signals: List[pd.Series]) -> pd.Series:
        """Any signal - trade if any signal is active."""
        signal_df = pd.DataFrame(signals).T

        result = pd.Series(0, index=signal_df.index)

        # Long if any signal is long
        any_long = (signal_df == 1).any(axis=1)
        result[any_long] = 1

        # Short if any signal is short (and no longs)
        any_short = (signal_df == -1).any(axis=1) & ~any_long
        result[any_short] = -1

        return result

    def get_individual_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Get all individual signals as DataFrame.

        Args:
            data: DataFrame with market data

        Returns:
            DataFrame with all signals
        """
        signals_dict = {}
        for signal_gen in self.signals:
            signals_dict[signal_gen.name] = signal_gen.generate(data)

        return pd.DataFrame(signals_dict)


class SignalCombiner(BaseSignal):
    """
    Advanced signal combiner with custom logic.

    Allows custom combination functions.
    """

    def __init__(
        self,
        signals: List[BaseSignal],
        combine_func: Callable[[pd.DataFrame], pd.Series],
        name: str = "Combiner",
    ):
        """
        Initialize signal combiner.

        Args:
            signals: List of signal generators
            combine_func: Function to combine signals (takes DataFrame, returns Series)
            name: Name for combiner
        """
        super().__init__(name=name)
        self.signals = signals
        self.combine_func = combine_func

    def generate(self, data: pd.DataFrame) -> pd.Series:
        """
        Generate combined signal using custom function.

        Args:
            data: DataFrame with market data

        Returns:
            Series with combined signals
        """
        # Generate all signals
        signal_results = {}
        for signal_gen in self.signals:
            signal_results[signal_gen.name] = signal_gen.generate(data)

        signal_df = pd.DataFrame(signal_results)

        # Apply custom combination function
        combined = self.combine_func(signal_df)

        return combined


class RegimeAwareSignal(BaseSignal):
    """
    Regime-aware signal switching.

    Uses different signals in different market regimes.
    """

    def __init__(
        self,
        regime_detector: Callable[[pd.DataFrame], pd.Series],
        signal_map: Dict[str, BaseSignal],
        default_signal: BaseSignal = None,
        name: str = "RegimeAware",
    ):
        """
        Initialize regime-aware signal.

        Args:
            regime_detector: Function that detects regime from data
            signal_map: Dictionary mapping regime names to signals
            default_signal: Default signal if regime not in map
            name: Name for signal
        """
        super().__init__(name=name)
        self.regime_detector = regime_detector
        self.signal_map = signal_map
        self.default_signal = default_signal

    def generate(self, data: pd.DataFrame) -> pd.Series:
        """
        Generate regime-aware signals.

        Args:
            data: DataFrame with market data

        Returns:
            Series with signals
        """
        # Detect regimes
        regimes = self.regime_detector(data)

        # Initialize result
        result = pd.Series(0, index=data.index)

        # Generate signals for each regime
        for regime_name, signal_gen in self.signal_map.items():
            regime_mask = regimes == regime_name
            if regime_mask.any():
                regime_signals = signal_gen.generate(data[regime_mask])
                result.loc[regime_mask] = regime_signals

        # Handle unmapped regimes with default signal
        if self.default_signal is not None:
            unmapped_mask = ~regimes.isin(self.signal_map.keys())
            if unmapped_mask.any():
                default_signals = self.default_signal.generate(data[unmapped_mask])
                result.loc[unmapped_mask] = default_signals

        return result


class FilteredSignal(BaseSignal):
    """
    Signal with filters applied.

    Only generates signals when filter conditions are met.
    """

    def __init__(
        self,
        base_signal: BaseSignal,
        filters: List[Callable[[pd.DataFrame], pd.Series]],
        name: str = None,
    ):
        """
        Initialize filtered signal.

        Args:
            base_signal: Base signal generator
            filters: List of filter functions (return True to allow signal)
            name: Name for signal
        """
        super().__init__(name=name or f"Filtered_{base_signal.name}")
        self.base_signal = base_signal
        self.filters = filters

    def generate(self, data: pd.DataFrame) -> pd.Series:
        """
        Generate filtered signals.

        Args:
            data: DataFrame with market data

        Returns:
            Series with filtered signals
        """
        # Generate base signals
        base_signals = self.base_signal.generate(data)

        # Apply all filters
        filter_mask = pd.Series(True, index=data.index)
        for filter_func in self.filters:
            filter_result = filter_func(data)
            filter_mask &= filter_result

        # Apply filter
        filtered_signals = base_signals.copy()
        filtered_signals[~filter_mask] = 0

        return filtered_signals
