"""Momentum-based strategy implementation."""
import pandas as pd

from .base_strategy import BaseStrategy
from ..signals import MovingAverageCrossover, TrendFollowing
from ..indicators import ATR


class MomentumStrategy(BaseStrategy):
    """
    Momentum strategy using trend-following signals.

    Combines moving average crossover with ATR-based position sizing.
    """

    def __init__(
        self,
        fast_period: int = 20,
        slow_period: int = 50,
        atr_period: int = 14,
        atr_multiplier: float = 2.0,
        use_position_sizing: bool = True,
    ):
        """
        Initialize momentum strategy.

        Args:
            fast_period: Fast MA period
            slow_period: Slow MA period
            atr_period: ATR period for volatility
            atr_multiplier: ATR multiplier for position sizing
            use_position_sizing: Whether to use volatility-based sizing
        """
        super().__init__(name="MomentumStrategy")
        self.fast_period = fast_period
        self.slow_period = slow_period
        self.atr_period = atr_period
        self.atr_multiplier = atr_multiplier
        self.use_position_sizing = use_position_sizing

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        """
        Generate momentum signals.

        Args:
            data: DataFrame with OHLC data

        Returns:
            Series with position targets
        """
        self.validate_data(data, ['open', 'high', 'low', 'close'])

        # Generate MA crossover signals
        ma_signal = MovingAverageCrossover(
            fast_period=self.fast_period,
            slow_period=self.slow_period,
        ).generate(data)

        if not self.use_position_sizing:
            return ma_signal

        # Apply volatility-based position sizing
        atr = ATR(period=self.atr_period).calculate(data)

        # Position size inversely proportional to volatility
        # Normalize ATR relative to price
        atr_pct = atr / data['close']
        target_volatility = 0.02  # 2% target volatility
        position_size = target_volatility / (atr_pct * self.atr_multiplier)

        # Cap position size
        position_size = position_size.clip(upper=1.0)

        # Apply position sizing to signals
        sized_signals = ma_signal * position_size

        return sized_signals
