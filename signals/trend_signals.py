"""Trend-following signal generators."""
import pandas as pd
import numpy as np

from .base_signal import BaseSignal
from ..indicators import SimpleMovingAverage, ATR, ExponentialMovingAverage


class MovingAverageCrossover(BaseSignal):
    """
    Moving average crossover signal.

    Generates long signal when fast MA crosses above slow MA,
    short signal when fast MA crosses below slow MA.
    """

    def __init__(
        self,
        fast_period: int = 20,
        slow_period: int = 50,
        ma_type: str = 'sma',
    ):
        """
        Initialize MA crossover signal.

        Args:
            fast_period: Fast moving average period
            slow_period: Slow moving average period
            ma_type: Type of MA ('sma' or 'ema')
        """
        super().__init__(name=f"MA_Cross_{fast_period}_{slow_period}")
        self.fast_period = fast_period
        self.slow_period = slow_period
        self.ma_type = ma_type

    def generate(self, data: pd.DataFrame) -> pd.Series:
        """
        Generate crossover signals.

        Args:
            data: DataFrame with close prices

        Returns:
            Series with signals
        """
        self.validate_data(data, ['close'])

        # Calculate moving averages
        if self.ma_type == 'sma':
            fast_ma = SimpleMovingAverage(period=self.fast_period).calculate(data)
            slow_ma = SimpleMovingAverage(period=self.slow_period).calculate(data)
        else:
            fast_ma = ExponentialMovingAverage(period=self.fast_period).calculate(data)
            slow_ma = ExponentialMovingAverage(period=self.slow_period).calculate(data)

        # Generate signals
        signals = pd.Series(0, index=data.index)

        # Bullish crossover
        bullish_cross = (fast_ma > slow_ma) & (fast_ma.shift(1) <= slow_ma.shift(1))
        signals[bullish_cross] = 1

        # Bearish crossover
        bearish_cross = (fast_ma < slow_ma) & (fast_ma.shift(1) >= slow_ma.shift(1))
        signals[bearish_cross] = -1

        # Forward fill to hold position until next signal
        signals = signals.replace(0, np.nan).fillna(method='ffill').fillna(0)

        return signals


class TrendFollowing(BaseSignal):
    """
    Trend following signal using price channel breakouts.

    Goes long on new highs, short on new lows.
    """

    def __init__(
        self,
        lookback: int = 20,
        atr_multiplier: float = 2.0,
        use_atr_filter: bool = True,
    ):
        """
        Initialize trend following signal.

        Args:
            lookback: Lookback period for highs/lows
            atr_multiplier: ATR multiplier for filtering
            use_atr_filter: Whether to use ATR filter
        """
        super().__init__(name=f"TrendFollow_{lookback}")
        self.lookback = lookback
        self.atr_multiplier = atr_multiplier
        self.use_atr_filter = use_atr_filter

    def generate(self, data: pd.DataFrame) -> pd.Series:
        """
        Generate trend following signals.

        Args:
            data: DataFrame with OHLC data

        Returns:
            Series with signals
        """
        self.validate_data(data, ['high', 'low', 'close'])

        # Calculate highs and lows
        rolling_high = data['high'].rolling(window=self.lookback).max()
        rolling_low = data['low'].rolling(window=self.lookback).min()

        signals = pd.Series(0, index=data.index)

        # Breakout signals
        long_signal = data['close'] > rolling_high.shift(1)
        short_signal = data['close'] < rolling_low.shift(1)

        # Apply ATR filter if enabled
        if self.use_atr_filter:
            atr = ATR(period=self.lookback).calculate(data)
            move_up = data['close'] - rolling_high.shift(1)
            move_down = rolling_low.shift(1) - data['close']

            long_signal = long_signal & (move_up > atr * self.atr_multiplier)
            short_signal = short_signal & (move_down > atr * self.atr_multiplier)

        signals[long_signal] = 1
        signals[short_signal] = -1

        # Hold position until opposite signal
        signals = signals.replace(0, np.nan).fillna(method='ffill').fillna(0)

        return signals


class BreakoutSignal(BaseSignal):
    """
    Breakout signal from consolidation ranges.

    Identifies consolidation periods and generates signals on breakouts.
    """

    def __init__(
        self,
        lookback: int = 20,
        consolidation_threshold: float = 0.02,
        breakout_threshold: float = 0.01,
    ):
        """
        Initialize breakout signal.

        Args:
            lookback: Lookback period
            consolidation_threshold: Threshold for identifying consolidation
            breakout_threshold: Threshold for breakout
        """
        super().__init__(name=f"Breakout_{lookback}")
        self.lookback = lookback
        self.consolidation_threshold = consolidation_threshold
        self.breakout_threshold = breakout_threshold

    def generate(self, data: pd.DataFrame) -> pd.Series:
        """
        Generate breakout signals.

        Args:
            data: DataFrame with OHLC data

        Returns:
            Series with signals
        """
        self.validate_data(data, ['high', 'low', 'close'])

        # Calculate range
        rolling_high = data['high'].rolling(window=self.lookback).max()
        rolling_low = data['low'].rolling(window=self.lookback).min()
        rolling_range = (rolling_high - rolling_low) / rolling_low

        # Identify consolidation periods
        in_consolidation = rolling_range < self.consolidation_threshold

        signals = pd.Series(0, index=data.index)

        # Breakout from consolidation
        for i in range(self.lookback, len(data)):
            if in_consolidation.iloc[i - 1]:  # Was in consolidation
                # Check for upward breakout
                if data['close'].iloc[i] > rolling_high.iloc[i - 1] * (1 + self.breakout_threshold):
                    signals.iloc[i] = 1

                # Check for downward breakout
                elif data['close'].iloc[i] < rolling_low.iloc[i - 1] * (1 - self.breakout_threshold):
                    signals.iloc[i] = -1

        # Hold position
        signals = signals.replace(0, np.nan).fillna(method='ffill').fillna(0)

        return signals


class ADXTrend(BaseSignal):
    """
    ADX-based trend signal.

    Uses ADX to identify strong trends and DI for direction.
    """

    def __init__(
        self,
        period: int = 14,
        adx_threshold: float = 25,
    ):
        """
        Initialize ADX trend signal.

        Args:
            period: ADX calculation period
            adx_threshold: Minimum ADX for trend confirmation
        """
        super().__init__(name=f"ADX_{period}")
        self.period = period
        self.adx_threshold = adx_threshold

    def generate(self, data: pd.DataFrame) -> pd.Series:
        """
        Generate ADX trend signals.

        Args:
            data: DataFrame with OHLC data

        Returns:
            Series with signals
        """
        self.validate_data(data, ['high', 'low', 'close'])

        # Calculate directional movement
        high_diff = data['high'].diff()
        low_diff = -data['low'].diff()

        plus_dm = pd.Series(0.0, index=data.index)
        minus_dm = pd.Series(0.0, index=data.index)

        plus_dm[(high_diff > low_diff) & (high_diff > 0)] = high_diff
        minus_dm[(low_diff > high_diff) & (low_diff > 0)] = low_diff

        # Calculate ATR
        atr = ATR(period=self.period).calculate(data)

        # Calculate directional indicators
        plus_di = 100 * plus_dm.rolling(window=self.period).mean() / atr
        minus_di = 100 * minus_dm.rolling(window=self.period).mean() / atr

        # Calculate ADX
        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di)
        adx = dx.rolling(window=self.period).mean()

        # Generate signals
        signals = pd.Series(0, index=data.index)

        # Strong uptrend
        strong_uptrend = (adx > self.adx_threshold) & (plus_di > minus_di)
        signals[strong_uptrend] = 1

        # Strong downtrend
        strong_downtrend = (adx > self.adx_threshold) & (minus_di > plus_di)
        signals[strong_downtrend] = -1

        return signals


class DonchianChannel(BaseSignal):
    """
    Donchian Channel breakout signal.

    Classic turtle trading approach.
    """

    def __init__(
        self,
        entry_period: int = 20,
        exit_period: int = 10,
    ):
        """
        Initialize Donchian Channel signal.

        Args:
            entry_period: Period for entry signals
            exit_period: Period for exit signals
        """
        super().__init__(name=f"Donchian_{entry_period}_{exit_period}")
        self.entry_period = entry_period
        self.exit_period = exit_period

    def generate(self, data: pd.DataFrame) -> pd.Series:
        """
        Generate Donchian signals.

        Args:
            data: DataFrame with OHLC data

        Returns:
            Series with signals
        """
        self.validate_data(data, ['high', 'low', 'close'])

        # Entry channels
        entry_high = data['high'].rolling(window=self.entry_period).max()
        entry_low = data['low'].rolling(window=self.entry_period).min()

        # Exit channels
        exit_high = data['high'].rolling(window=self.exit_period).max()
        exit_low = data['low'].rolling(window=self.exit_period).min()

        signals = pd.Series(0, index=data.index)
        position = pd.Series(0, index=data.index)

        for i in range(self.entry_period, len(data)):
            # Entry signals
            if data['close'].iloc[i] > entry_high.iloc[i - 1]:
                position.iloc[i] = 1
            elif data['close'].iloc[i] < entry_low.iloc[i - 1]:
                position.iloc[i] = -1
            else:
                position.iloc[i] = position.iloc[i - 1]

            # Exit signals
            if position.iloc[i] == 1 and data['close'].iloc[i] < exit_low.iloc[i - 1]:
                position.iloc[i] = 0
            elif position.iloc[i] == -1 and data['close'].iloc[i] > exit_high.iloc[i - 1]:
                position.iloc[i] = 0

            signals.iloc[i] = position.iloc[i]

        return signals
