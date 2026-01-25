"""Multi-strategy ensemble implementation."""
import pandas as pd
import numpy as np
from typing import List, Dict

from .base_strategy import BaseStrategy
from ..utils import get_logger

logger = get_logger(__name__)


class MultiStrategy(BaseStrategy):
    """
    Multi-strategy ensemble.

    Combines multiple strategies with allocation weights.
    """

    def __init__(
        self,
        strategies: List[BaseStrategy],
        weights: List[float] = None,
        rebalance_method: str = 'fixed',  # 'fixed', 'equal_risk', 'performance'
        name: str = "MultiStrategy",
    ):
        """
        Initialize multi-strategy.

        Args:
            strategies: List of strategy instances
            weights: Allocation weights (must sum to 1)
            rebalance_method: How to allocate across strategies
            name: Strategy name
        """
        super().__init__(name=name)
        self.strategies = strategies
        self.rebalance_method = rebalance_method

        if weights is None:
            # Equal weight by default
            self.weights = [1.0 / len(strategies)] * len(strategies)
        else:
            if len(weights) != len(strategies):
                raise ValueError("Number of weights must match number of strategies")
            if not np.isclose(sum(weights), 1.0):
                raise ValueError("Weights must sum to 1")
            self.weights = weights

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        """
        Generate combined signals from multiple strategies.

        Args:
            data: DataFrame with market data

        Returns:
            Series with weighted position targets
        """
        # Generate signals from all strategies
        strategy_signals = []
        for strategy in self.strategies:
            signals = strategy.generate_signals(data)
            strategy_signals.append(signals)

        signal_df = pd.DataFrame(
            {f"strategy_{i}": sig for i, sig in enumerate(strategy_signals)}
        )

        # Combine with weights
        if self.rebalance_method == 'fixed':
            combined = self._fixed_weight_combination(signal_df)
        elif self.rebalance_method == 'equal_risk':
            combined = self._equal_risk_combination(data, signal_df)
        elif self.rebalance_method == 'performance':
            combined = self._performance_based_combination(data, signal_df)
        else:
            raise ValueError(f"Unknown rebalance method: {self.rebalance_method}")

        return combined

    def _fixed_weight_combination(self, signal_df: pd.DataFrame) -> pd.Series:
        """Fixed weight combination."""
        weighted_sum = (signal_df * self.weights).sum(axis=1)
        return weighted_sum

    def _equal_risk_combination(
        self,
        data: pd.DataFrame,
        signal_df: pd.DataFrame,
    ) -> pd.Series:
        """
        Equal risk contribution combination.

        Adjusts weights based on strategy volatility.
        """
        from ..utils import calculate_returns

        returns = calculate_returns(data['close'], method='simple')

        # Calculate strategy returns
        strategy_vols = []
        for col in signal_df.columns:
            strategy_returns = signal_df[col].shift(1) * returns
            vol = strategy_returns.std()
            strategy_vols.append(vol if vol > 0 else 1e-10)

        # Inverse volatility weights
        inv_vols = [1.0 / v for v in strategy_vols]
        weights = np.array(inv_vols) / sum(inv_vols)

        # Apply weights
        weighted_sum = (signal_df * weights).sum(axis=1)
        return weighted_sum

    def _performance_based_combination(
        self,
        data: pd.DataFrame,
        signal_df: pd.DataFrame,
        lookback: int = 60,
    ) -> pd.Series:
        """
        Performance-based dynamic allocation.

        Allocates more to better performing strategies.
        """
        from ..utils import calculate_returns

        returns = calculate_returns(data['close'], method='simple')

        # Calculate rolling Sharpe for each strategy
        combined = pd.Series(0.0, index=data.index)

        for i in range(lookback, len(data)):
            # Calculate recent performance
            recent_returns = returns.iloc[i - lookback:i]
            strategy_sharpes = []

            for col in signal_df.columns:
                strategy_signals = signal_df[col].iloc[i - lookback:i]
                strategy_returns = strategy_signals.shift(1) * recent_returns

                if strategy_returns.std() > 0:
                    sharpe = strategy_returns.mean() / strategy_returns.std()
                else:
                    sharpe = 0

                strategy_sharpes.append(max(sharpe, 0))  # Only positive Sharpes

            # Normalize to weights
            total_sharpe = sum(strategy_sharpes)
            if total_sharpe > 0:
                weights = np.array(strategy_sharpes) / total_sharpe
            else:
                weights = np.ones(len(self.strategies)) / len(self.strategies)

            # Apply weights for this period
            combined.iloc[i] = (signal_df.iloc[i] * weights).sum()

        return combined

    def get_strategy_contributions(
        self,
        data: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Calculate contribution of each strategy to total return.

        Args:
            data: DataFrame with market data

        Returns:
            DataFrame with strategy contributions
        """
        from ..utils import calculate_returns

        returns = calculate_returns(data['close'], method='simple')

        contributions = {}
        for i, strategy in enumerate(self.strategies):
            signals = strategy.generate_signals(data)
            strategy_returns = signals.shift(1) * returns * self.weights[i]
            contributions[strategy.name] = strategy_returns

        return pd.DataFrame(contributions)

    def get_correlation_matrix(
        self,
        data: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Calculate correlation matrix of strategy returns.

        Args:
            data: DataFrame with market data

        Returns:
            Correlation matrix
        """
        from ..utils import calculate_returns

        returns = calculate_returns(data['close'], method='simple')

        strategy_returns = {}
        for strategy in self.strategies:
            signals = strategy.generate_signals(data)
            strat_returns = signals.shift(1) * returns
            strategy_returns[strategy.name] = strat_returns

        return pd.DataFrame(strategy_returns).corr()
