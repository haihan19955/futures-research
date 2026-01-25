"""Mean reversion signal generators."""
import pandas as pd
import numpy as np

from .base_signal import BaseSignal
from ..indicators import BollingerBands, RSI
from ..utils import zscore


class BollingerBandReversion(BaseSignal):
    """
    Bollinger Band mean reversion signal.

    Goes long when price touches lower band, short when touches upper band.
    """

    def __init__(
        self,
        period: int = 20,
        num_std: float = 2.0,
        exit_middle: bool = True,
    ):
        """
        Initialize Bollinger Band reversion signal.

        Args:
            period: BB period
            num_std: Number of standard deviations
            exit_middle: Whether to exit at middle band
        """
        super().__init__(name=f"BB_Reversion_{period}")
        self.period = period
        self.num_std = num_std
        self.exit_middle = exit_middle

    def generate(self, data: pd.DataFrame) -> pd.Series:
        """
        Generate BB reversion signals.

        Args:
            data: DataFrame with close prices

        Returns:
            Series with signals
        """
        self.validate_data(data, ['close'])

        # Calculate Bollinger Bands
        bb = BollingerBands(period=self.period, num_std=self.num_std).calculate(data)

        signals = pd.Series(0, index=data.index)
        position = pd.Series(0, index=data.index)

        for i in range(self.period, len(data)):
            current_price = data['close'].iloc[i]
            upper = bb['upper'].iloc[i]
            lower = bb['lower'].iloc[i]
            middle = bb['middle'].iloc[i]

            # Entry signals
            if current_price <= lower:
                position.iloc[i] = 1  # Buy at lower band
            elif current_price >= upper:
                position.iloc[i] = -1  # Sell at upper band
            else:
                # Hold or exit
                if self.exit_middle and abs(current_price - middle) < (upper - middle) * 0.1:
                    position.iloc[i] = 0  # Exit near middle
                else:
                    position.iloc[i] = position.iloc[i - 1]  # Hold

            signals.iloc[i] = position.iloc[i]

        return signals


class RSIOversoldOverbought(BaseSignal):
    """
    RSI oversold/overbought mean reversion signal.

    Goes long on oversold, short on overbought.
    """

    def __init__(
        self,
        period: int = 14,
        oversold: float = 30,
        overbought: float = 70,
        exit_neutral: float = 50,
    ):
        """
        Initialize RSI reversion signal.

        Args:
            period: RSI period
            oversold: Oversold threshold
            overbought: Overbought threshold
            exit_neutral: Exit threshold (neutral level)
        """
        super().__init__(name=f"RSI_Reversion_{period}")
        self.period = period
        self.oversold = oversold
        self.overbought = overbought
        self.exit_neutral = exit_neutral

    def generate(self, data: pd.DataFrame) -> pd.Series:
        """
        Generate RSI reversion signals.

        Args:
            data: DataFrame with close prices

        Returns:
            Series with signals
        """
        self.validate_data(data, ['close'])

        # Calculate RSI
        rsi = RSI(period=self.period).calculate(data)

        signals = pd.Series(0, index=data.index)
        position = pd.Series(0, index=data.index)

        for i in range(self.period + 1, len(data)):
            current_rsi = rsi.iloc[i]

            # Entry signals
            if current_rsi <= self.oversold:
                position.iloc[i] = 1  # Buy on oversold
            elif current_rsi >= self.overbought:
                position.iloc[i] = -1  # Sell on overbought
            else:
                # Exit logic
                if position.iloc[i - 1] == 1 and current_rsi >= self.exit_neutral:
                    position.iloc[i] = 0  # Exit long
                elif position.iloc[i - 1] == -1 and current_rsi <= self.exit_neutral:
                    position.iloc[i] = 0  # Exit short
                else:
                    position.iloc[i] = position.iloc[i - 1]  # Hold

            signals.iloc[i] = position.iloc[i]

        return signals


class ZScoreReversion(BaseSignal):
    """
    Z-score mean reversion signal.

    Uses z-score of prices to identify extremes.
    """

    def __init__(
        self,
        lookback: int = 20,
        entry_threshold: float = 2.0,
        exit_threshold: float = 0.5,
    ):
        """
        Initialize z-score reversion signal.

        Args:
            lookback: Lookback period for z-score calculation
            entry_threshold: Z-score threshold for entry
            exit_threshold: Z-score threshold for exit
        """
        super().__init__(name=f"ZScore_{lookback}")
        self.lookback = lookback
        self.entry_threshold = entry_threshold
        self.exit_threshold = exit_threshold

    def generate(self, data: pd.DataFrame) -> pd.Series:
        """
        Generate z-score reversion signals.

        Args:
            data: DataFrame with close prices

        Returns:
            Series with signals
        """
        self.validate_data(data, ['close'])

        # Calculate rolling z-score
        z = zscore(data['close'], window=self.lookback)

        signals = pd.Series(0, index=data.index)
        position = pd.Series(0, index=data.index)

        for i in range(self.lookback, len(data)):
            current_z = z.iloc[i]

            # Entry signals
            if current_z <= -self.entry_threshold:
                position.iloc[i] = 1  # Buy when extremely low
            elif current_z >= self.entry_threshold:
                position.iloc[i] = -1  # Sell when extremely high
            else:
                # Exit logic
                if position.iloc[i - 1] == 1 and current_z >= -self.exit_threshold:
                    position.iloc[i] = 0  # Exit long
                elif position.iloc[i - 1] == -1 and current_z <= self.exit_threshold:
                    position.iloc[i] = 0  # Exit short
                else:
                    position.iloc[i] = position.iloc[i - 1]  # Hold

            signals.iloc[i] = position.iloc[i]

        return signals


class PairsReversion(BaseSignal):
    """
    Pairs trading mean reversion signal.

    Trades spread between two correlated instruments.
    """

    def __init__(
        self,
        lookback: int = 20,
        entry_threshold: float = 2.0,
        exit_threshold: float = 0.5,
    ):
        """
        Initialize pairs reversion signal.

        Args:
            lookback: Lookback period
            entry_threshold: Entry threshold in std devs
            exit_threshold: Exit threshold in std devs
        """
        super().__init__(name=f"Pairs_{lookback}")
        self.lookback = lookback
        self.entry_threshold = entry_threshold
        self.exit_threshold = exit_threshold

    def generate(self, data: pd.DataFrame) -> pd.Series:
        """
        Generate pairs trading signals.

        Note: Expects data to have 'spread' column calculated externally.

        Args:
            data: DataFrame with spread data

        Returns:
            Series with signals
        """
        if 'spread' not in data.columns:
            raise ValueError("Data must contain 'spread' column for pairs trading")

        # Calculate z-score of spread
        z = zscore(data['spread'], window=self.lookback)

        signals = pd.Series(0, index=data.index)
        position = pd.Series(0, index=data.index)

        for i in range(self.lookback, len(data)):
            current_z = z.iloc[i]

            # Entry: spread is extreme
            if current_z <= -self.entry_threshold:
                position.iloc[i] = 1  # Long spread (buy asset 1, sell asset 2)
            elif current_z >= self.entry_threshold:
                position.iloc[i] = -1  # Short spread

            # Exit: spread reverts
            else:
                if position.iloc[i - 1] == 1 and current_z >= -self.exit_threshold:
                    position.iloc[i] = 0
                elif position.iloc[i - 1] == -1 and current_z <= self.exit_threshold:
                    position.iloc[i] = 0
                else:
                    position.iloc[i] = position.iloc[i - 1]

            signals.iloc[i] = position.iloc[i]

        return signals


class StatisticalArbitrage(BaseSignal):
    """
    Statistical arbitrage signal.

    Mean reversion based on statistical properties.
    """

    def __init__(
        self,
        lookback: int = 20,
        entry_pct: float = 0.02,
        exit_pct: float = 0.005,
    ):
        """
        Initialize statistical arbitrage signal.

        Args:
            lookback: Lookback period
            entry_pct: Entry threshold as percentage from mean
            exit_pct: Exit threshold as percentage from mean
        """
        super().__init__(name=f"StatArb_{lookback}")
        self.lookback = lookback
        self.entry_pct = entry_pct
        self.exit_pct = exit_pct

    def generate(self, data: pd.DataFrame) -> pd.Series:
        """
        Generate stat arb signals.

        Args:
            data: DataFrame with close prices

        Returns:
            Series with signals
        """
        self.validate_data(data, ['close'])

        # Calculate rolling mean
        rolling_mean = data['close'].rolling(window=self.lookback).mean()

        # Calculate deviation from mean
        deviation = (data['close'] - rolling_mean) / rolling_mean

        signals = pd.Series(0, index=data.index)
        position = pd.Series(0, index=data.index)

        for i in range(self.lookback, len(data)):
            current_dev = deviation.iloc[i]

            # Entry: price deviates significantly from mean
            if current_dev <= -self.entry_pct:
                position.iloc[i] = 1  # Buy when below mean
            elif current_dev >= self.entry_pct:
                position.iloc[i] = -1  # Sell when above mean

            # Exit: price reverts to mean
            else:
                if position.iloc[i - 1] == 1 and current_dev >= -self.exit_pct:
                    position.iloc[i] = 0
                elif position.iloc[i - 1] == -1 and current_dev <= self.exit_pct:
                    position.iloc[i] = 0
                else:
                    position.iloc[i] = position.iloc[i - 1]

            signals.iloc[i] = position.iloc[i]

        return signals
