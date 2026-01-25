"""Base strategy class."""
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
import pandas as pd
import numpy as np

from ..utils import get_logger, calculate_returns

logger = get_logger(__name__)


class BaseStrategy(ABC):
    """
    Abstract base class for trading strategies.

    Strategies orchestrate signals, risk management, and position sizing.
    """

    def __init__(self, name: str = None):
        """
        Initialize strategy.

        Args:
            name: Strategy name (auto-generated if not provided)
        """
        self.name = name or self.__class__.__name__
        self.positions = None
        self.equity_curve = None
        self.trades = None

    @abstractmethod
    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        """
        Generate trading signals.

        Args:
            data: DataFrame with market data

        Returns:
            Series with position targets (can be continuous or discrete)
        """
        pass

    def run(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Run strategy on data.

        Args:
            data: DataFrame with market data

        Returns:
            DataFrame with positions, returns, and equity curve
        """
        logger.info(f"Running strategy: {self.name}")

        # Generate signals
        signals = self.generate_signals(data)

        # Calculate returns
        returns = calculate_returns(data['close'], method='simple')

        # Calculate strategy returns
        strategy_returns = signals.shift(1) * returns

        # Calculate equity curve
        equity_curve = (1 + strategy_returns).cumprod()

        # Create result DataFrame
        result = pd.DataFrame({
            'close': data['close'],
            'signal': signals,
            'returns': returns,
            'strategy_returns': strategy_returns,
            'equity': equity_curve,
        }, index=data.index)

        self.positions = signals
        self.equity_curve = equity_curve
        self.trades = self._identify_trades(signals)

        return result

    def _identify_trades(self, signals: pd.Series) -> pd.DataFrame:
        """
        Identify individual trades from signals.

        Args:
            signals: Series with position signals

        Returns:
            DataFrame with trade information
        """
        # Find position changes
        position_changes = signals != signals.shift(1)
        trade_points = signals.index[position_changes]

        trades = []
        current_position = None
        entry_price = None
        entry_date = None

        for date in trade_points:
            new_position = signals[date]

            if current_position is not None and current_position != 0:
                # Close trade
                trades.append({
                    'entry_date': entry_date,
                    'exit_date': date,
                    'direction': 'long' if current_position > 0 else 'short',
                    'size': abs(current_position),
                })

            if new_position != 0:
                # Open new trade
                current_position = new_position
                entry_date = date

        return pd.DataFrame(trades)

    def calculate_performance_metrics(
        self,
        returns: pd.Series,
        risk_free_rate: float = 0.0,
    ) -> Dict[str, float]:
        """
        Calculate strategy performance metrics.

        Args:
            returns: Series with strategy returns
            risk_free_rate: Annualized risk-free rate

        Returns:
            Dictionary with performance metrics
        """
        from ..utils.math_utils import (
            calculate_sharpe_ratio,
            calculate_max_drawdown,
            calculate_sortino_ratio,
            calculate_calmar_ratio,
        )

        returns_clean = returns.dropna()

        if len(returns_clean) == 0:
            return {}

        # Calculate metrics
        total_return = (1 + returns_clean).prod() - 1
        annualized_return = (1 + total_return) ** (252 / len(returns_clean)) - 1
        annualized_vol = returns_clean.std() * np.sqrt(252)

        equity_curve = (1 + returns_clean).cumprod()

        metrics = {
            'total_return': total_return,
            'annualized_return': annualized_return,
            'annualized_volatility': annualized_vol,
            'sharpe_ratio': calculate_sharpe_ratio(returns_clean, risk_free_rate),
            'sortino_ratio': calculate_sortino_ratio(returns_clean, risk_free_rate),
            'max_drawdown': calculate_max_drawdown(equity_curve.values),
            'calmar_ratio': calculate_calmar_ratio(returns_clean),
            'win_rate': (returns_clean > 0).sum() / len(returns_clean),
            'avg_win': returns_clean[returns_clean > 0].mean() if (returns_clean > 0).any() else 0,
            'avg_loss': returns_clean[returns_clean < 0].mean() if (returns_clean < 0).any() else 0,
            'profit_factor': (
                abs(returns_clean[returns_clean > 0].sum() / returns_clean[returns_clean < 0].sum())
                if (returns_clean < 0).any() and returns_clean[returns_clean < 0].sum() != 0
                else 0
            ),
            'num_trades': len(self.trades) if self.trades is not None else 0,
        }

        return metrics

    def get_parameters(self) -> Dict[str, Any]:
        """
        Get strategy parameters.

        Returns:
            Dictionary of parameters
        """
        params = {
            k: v for k, v in self.__dict__.items()
            if not k.startswith('_') and k not in ['name', 'positions', 'equity_curve', 'trades']
        }
        return params

    def set_parameters(self, params: Dict[str, Any]) -> None:
        """
        Set strategy parameters.

        Args:
            params: Dictionary of parameters
        """
        for key, value in params.items():
            if hasattr(self, key):
                setattr(self, key, value)
            else:
                logger.warning(f"Unknown parameter: {key}")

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

    def __repr__(self) -> str:
        """String representation."""
        params = self.get_parameters()
        param_str = ", ".join(f"{k}={v}" for k, v in params.items())
        return f"{self.name}({param_str})"
