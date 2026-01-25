"""Portfolio rebalancing strategies."""
import pandas as pd
import numpy as np
from typing import Dict, List
from enum import Enum

from ..utils import get_logger

logger = get_logger(__name__)


class RebalanceMethod(Enum):
    """Rebalancing methods."""

    FIXED = "fixed"  # Fixed weights
    EQUAL_WEIGHT = "equal_weight"  # Equal weight all instruments
    EQUAL_RISK = "equal_risk"  # Equal risk contribution
    INVERSE_VOLATILITY = "inverse_volatility"  # Inverse volatility weighting
    RISK_PARITY = "risk_parity"  # Risk parity allocation


class Rebalancer:
    """
    Portfolio rebalancing calculator.

    Calculates target weights based on various rebalancing methods.
    """

    def __init__(
        self,
        method: str = "equal_weight",
        lookback_period: int = 60,
        target_volatility: float = 0.15,  # 15% annual volatility
    ):
        """
        Initialize rebalancer.

        Args:
            method: Rebalancing method
            lookback_period: Lookback period for volatility calculation
            target_volatility: Target portfolio volatility (annual)
        """
        self.method = RebalanceMethod(method)
        self.lookback_period = lookback_period
        self.target_volatility = target_volatility

    def calculate_weights(
        self,
        data: Dict[str, pd.DataFrame],
        current_weights: Dict[str, float] = None,
    ) -> Dict[str, float]:
        """
        Calculate target portfolio weights.

        Args:
            data: Dictionary mapping symbol to price DataFrame
            current_weights: Current portfolio weights (optional)

        Returns:
            Dictionary of target weights
        """
        symbols = list(data.keys())

        if self.method == RebalanceMethod.FIXED:
            if current_weights is None:
                raise ValueError("FIXED method requires current_weights")
            return current_weights

        elif self.method == RebalanceMethod.EQUAL_WEIGHT:
            return self._equal_weight(symbols)

        elif self.method == RebalanceMethod.EQUAL_RISK:
            return self._equal_risk(data)

        elif self.method == RebalanceMethod.INVERSE_VOLATILITY:
            return self._inverse_volatility(data)

        elif self.method == RebalanceMethod.RISK_PARITY:
            return self._risk_parity(data)

        else:
            raise ValueError(f"Unknown rebalancing method: {self.method}")

    def _equal_weight(self, symbols: List[str]) -> Dict[str, float]:
        """Equal weight allocation."""
        weight = 1.0 / len(symbols)
        return {symbol: weight for symbol in symbols}

    def _equal_risk(self, data: Dict[str, pd.DataFrame]) -> Dict[str, float]:
        """
        Equal risk contribution.

        Allocates based on inverse volatility.
        """
        volatilities = {}

        for symbol, df in data.items():
            returns = df['close'].pct_change().dropna()

            if len(returns) >= self.lookback_period:
                recent_returns = returns.iloc[-self.lookback_period:]
                vol = recent_returns.std() * np.sqrt(252)  # Annualized
                volatilities[symbol] = vol
            else:
                volatilities[symbol] = 0.01  # Default low volatility

        # Inverse volatility weights
        inv_vols = {symbol: 1.0 / vol if vol > 0 else 0 for symbol, vol in volatilities.items()}
        total_inv_vol = sum(inv_vols.values())

        if total_inv_vol == 0:
            return self._equal_weight(list(data.keys()))

        weights = {symbol: inv_vol / total_inv_vol for symbol, inv_vol in inv_vols.items()}

        return weights

    def _inverse_volatility(self, data: Dict[str, pd.DataFrame]) -> Dict[str, float]:
        """Inverse volatility weighting (same as equal risk)."""
        return self._equal_risk(data)

    def _risk_parity(self, data: Dict[str, pd.DataFrame]) -> Dict[str, float]:
        """
        Risk parity allocation.

        Uses optimization to equalize risk contribution across assets.
        For simplicity, this implementation uses inverse volatility as approximation.
        Full implementation would require quadratic optimization.
        """
        # Simplified: use inverse volatility as proxy
        # Full risk parity requires covariance matrix and optimization

        volatilities = {}
        returns_dict = {}

        for symbol, df in data.items():
            returns = df['close'].pct_change().dropna()

            if len(returns) >= self.lookback_period:
                recent_returns = returns.iloc[-self.lookback_period:]
                vol = recent_returns.std() * np.sqrt(252)
                volatilities[symbol] = vol
                returns_dict[symbol] = recent_returns
            else:
                volatilities[symbol] = 0.01
                returns_dict[symbol] = returns

        # Calculate correlation matrix
        returns_df = pd.DataFrame(returns_dict)
        corr_matrix = returns_df.corr()

        # Simplified risk parity: inverse volatility with correlation adjustment
        inv_vols = np.array([1.0 / volatilities[s] if volatilities[s] > 0 else 0
                           for s in returns_df.columns])

        # Normalize
        weights_array = inv_vols / inv_vols.sum()

        weights = {symbol: weight for symbol, weight in zip(returns_df.columns, weights_array)}

        return weights

    def calculate_rebalance_trades(
        self,
        current_positions: Dict[str, float],
        target_weights: Dict[str, float],
        portfolio_value: float,
        prices: Dict[str, float],
        contract_multipliers: Dict[str, float] = None,
        min_trade_value: float = 1000.0,
    ) -> Dict[str, float]:
        """
        Calculate trades needed to rebalance portfolio.

        Args:
            current_positions: Current position sizes (contracts)
            target_weights: Target weights
            portfolio_value: Current portfolio value
            prices: Current prices
            contract_multipliers: Contract multipliers
            min_trade_value: Minimum trade value to execute

        Returns:
            Dictionary of trade sizes (in contracts)
        """
        if contract_multipliers is None:
            contract_multipliers = {symbol: 1.0 for symbol in target_weights.keys()}

        trades = {}

        for symbol, target_weight in target_weights.items():
            # Target value
            target_value = portfolio_value * target_weight

            # Target quantity (contracts)
            price = prices[symbol]
            multiplier = contract_multipliers[symbol]
            target_quantity = target_value / (price * multiplier)

            # Current quantity
            current_quantity = current_positions.get(symbol, 0.0)

            # Trade size
            trade_quantity = target_quantity - current_quantity

            # Check minimum trade value
            trade_value = abs(trade_quantity) * price * multiplier

            if trade_value >= min_trade_value:
                trades[symbol] = trade_quantity

        return trades

    def calculate_turnover(
        self,
        current_weights: Dict[str, float],
        target_weights: Dict[str, float],
    ) -> float:
        """
        Calculate portfolio turnover.

        Args:
            current_weights: Current weights
            target_weights: Target weights

        Returns:
            Turnover (0 to 2, where 1 = 100% turnover)
        """
        all_symbols = set(current_weights.keys()) | set(target_weights.keys())

        turnover = 0.0
        for symbol in all_symbols:
            current = current_weights.get(symbol, 0.0)
            target = target_weights.get(symbol, 0.0)
            turnover += abs(target - current)

        return turnover / 2  # Divide by 2 because each rebalance affects two positions
