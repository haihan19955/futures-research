"""Mean reversion strategy implementation."""
import pandas as pd

from .base_strategy import BaseStrategy
from ..signals import RSIOversoldOverbought, BollingerBandReversion


class MeanReversionStrategy(BaseStrategy):
    """
    Mean reversion strategy combining multiple reversion signals.

    Uses RSI and Bollinger Bands to identify extreme conditions.
    """

    def __init__(
        self,
        rsi_period: int = 14,
        rsi_oversold: float = 30,
        rsi_overbought: float = 70,
        bb_period: int = 20,
        bb_std: float = 2.0,
        signal_method: str = 'any',  # 'any' or 'both'
    ):
        """
        Initialize mean reversion strategy.

        Args:
            rsi_period: RSI period
            rsi_oversold: RSI oversold threshold
            rsi_overbought: RSI overbought threshold
            bb_period: Bollinger Band period
            bb_std: BB standard deviation
            signal_method: How to combine signals ('any' or 'both')
        """
        super().__init__(name="MeanReversionStrategy")
        self.rsi_period = rsi_period
        self.rsi_oversold = rsi_oversold
        self.rsi_overbought = rsi_overbought
        self.bb_period = bb_period
        self.bb_std = bb_std
        self.signal_method = signal_method

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        """
        Generate mean reversion signals.

        Args:
            data: DataFrame with OHLC data

        Returns:
            Series with position targets
        """
        self.validate_data(data, ['open', 'high', 'low', 'close'])

        # Generate RSI signal
        rsi_signal = RSIOversoldOverbought(
            period=self.rsi_period,
            oversold=self.rsi_oversold,
            overbought=self.rsi_overbought,
        ).generate(data)

        # Generate BB signal
        bb_signal = BollingerBandReversion(
            period=self.bb_period,
            num_std=self.bb_std,
        ).generate(data)

        # Combine signals
        if self.signal_method == 'any':
            # Trade if either signal triggers
            combined = pd.Series(0, index=data.index)
            combined[(rsi_signal != 0) | (bb_signal != 0)] = (
                rsi_signal + bb_signal
            ).clip(-1, 1)
        elif self.signal_method == 'both':
            # Trade only if both signals agree
            combined = pd.Series(0, index=data.index)
            agree_long = (rsi_signal == 1) & (bb_signal == 1)
            agree_short = (rsi_signal == -1) & (bb_signal == -1)
            combined[agree_long] = 1
            combined[agree_short] = -1
        else:
            raise ValueError(f"Unknown signal_method: {self.signal_method}")

        return combined
