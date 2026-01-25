"""Volatility-based technical indicators."""
import pandas as pd
import numpy as np

from .base_indicator import BaseIndicator


class ATR(BaseIndicator):
    """Average True Range."""

    def __init__(self, period: int = 14):
        """
        Initialize ATR.

        Args:
            period: Lookback period
        """
        super().__init__(name=f"ATR_{period}")
        self.period = period

    def calculate(self, data: pd.DataFrame) -> pd.Series:
        """
        Calculate ATR.

        Args:
            data: Input DataFrame with OHLC data

        Returns:
            Series with ATR values
        """
        self.validate_data(data, ['high', 'low', 'close'])

        # Calculate True Range
        high_low = data['high'] - data['low']
        high_close = abs(data['high'] - data['close'].shift())
        low_close = abs(data['low'] - data['close'].shift())

        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)

        # Calculate ATR (EMA of True Range)
        atr = true_range.ewm(span=self.period, adjust=False).mean()

        return atr


class BollingerBands(BaseIndicator):
    """Bollinger Bands."""

    def __init__(
        self,
        period: int = 20,
        num_std: float = 2.0,
        column: str = "close",
    ):
        """
        Initialize Bollinger Bands.

        Args:
            period: Moving average period
            num_std: Number of standard deviations
            column: Column to calculate bands on
        """
        super().__init__(name=f"BB_{period}")
        self.period = period
        self.num_std = num_std
        self.column = column

    def calculate(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate Bollinger Bands.

        Args:
            data: Input DataFrame

        Returns:
            DataFrame with 'middle', 'upper', and 'lower' bands
        """
        self.validate_data(data, [self.column])

        # Middle band (SMA)
        middle = data[self.column].rolling(window=self.period).mean()

        # Standard deviation
        std = data[self.column].rolling(window=self.period).std()

        # Upper and lower bands
        upper = middle + (std * self.num_std)
        lower = middle - (std * self.num_std)

        return pd.DataFrame({
            'middle': middle,
            'upper': upper,
            'lower': lower,
        }, index=data.index)


class StandardDeviation(BaseIndicator):
    """Rolling Standard Deviation."""

    def __init__(self, period: int = 20, column: str = "close"):
        """
        Initialize Standard Deviation.

        Args:
            period: Lookback period
            column: Column to calculate std on
        """
        super().__init__(name=f"StdDev_{period}")
        self.period = period
        self.column = column

    def calculate(self, data: pd.DataFrame) -> pd.Series:
        """
        Calculate rolling standard deviation.

        Args:
            data: Input DataFrame

        Returns:
            Series with standard deviation values
        """
        self.validate_data(data, [self.column])
        return data[self.column].rolling(window=self.period).std()


class ParkinsonVolatility(BaseIndicator):
    """
    Parkinson volatility estimator.

    Uses high-low range to estimate volatility.
    More efficient than close-to-close volatility.
    """

    def __init__(self, period: int = 20, annualization_factor: int = 252):
        """
        Initialize Parkinson volatility.

        Args:
            period: Lookback period
            annualization_factor: Factor to annualize (252 for daily data)
        """
        super().__init__(name=f"ParkinsonVol_{period}")
        self.period = period
        self.annualization_factor = annualization_factor

    def calculate(self, data: pd.DataFrame) -> pd.Series:
        """
        Calculate Parkinson volatility.

        Args:
            data: Input DataFrame with high and low

        Returns:
            Series with annualized volatility
        """
        self.validate_data(data, ['high', 'low'])

        # Calculate log of high/low ratio
        hl_ratio = np.log(data['high'] / data['low'])

        # Parkinson volatility = sqrt(1/(4*ln(2)) * mean(log(H/L)^2))
        variance = (hl_ratio ** 2).rolling(window=self.period).mean()
        volatility = np.sqrt(variance / (4 * np.log(2)))

        # Annualize
        annualized_vol = volatility * np.sqrt(self.annualization_factor)

        return annualized_vol


class GarmanKlassVolatility(BaseIndicator):
    """
    Garman-Klass volatility estimator.

    Uses OHLC data for more accurate volatility estimation.
    """

    def __init__(self, period: int = 20, annualization_factor: int = 252):
        """
        Initialize Garman-Klass volatility.

        Args:
            period: Lookback period
            annualization_factor: Factor to annualize
        """
        super().__init__(name=f"GKVol_{period}")
        self.period = period
        self.annualization_factor = annualization_factor

    def calculate(self, data: pd.DataFrame) -> pd.Series:
        """
        Calculate Garman-Klass volatility.

        Args:
            data: Input DataFrame with OHLC data

        Returns:
            Series with annualized volatility
        """
        self.validate_data(data, ['open', 'high', 'low', 'close'])

        # Log ratios
        log_hl = np.log(data['high'] / data['low'])
        log_co = np.log(data['close'] / data['open'])

        # Garman-Klass formula
        variance = (
            0.5 * (log_hl ** 2)
            - (2 * np.log(2) - 1) * (log_co ** 2)
        )

        # Rolling average and annualize
        avg_variance = variance.rolling(window=self.period).mean()
        volatility = np.sqrt(avg_variance * self.annualization_factor)

        return volatility


class KeltnerChannels(BaseIndicator):
    """Keltner Channels."""

    def __init__(
        self,
        ema_period: int = 20,
        atr_period: int = 10,
        atr_multiplier: float = 2.0,
    ):
        """
        Initialize Keltner Channels.

        Args:
            ema_period: EMA period for middle band
            atr_period: ATR period for channel width
            atr_multiplier: ATR multiplier for bands
        """
        super().__init__(name=f"KC_{ema_period}")
        self.ema_period = ema_period
        self.atr_period = atr_period
        self.atr_multiplier = atr_multiplier

    def calculate(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate Keltner Channels.

        Args:
            data: Input DataFrame with OHLC data

        Returns:
            DataFrame with 'middle', 'upper', and 'lower' channels
        """
        self.validate_data(data, ['high', 'low', 'close'])

        # Middle line (EMA of typical price)
        typical_price = (data['high'] + data['low'] + data['close']) / 3
        middle = typical_price.ewm(span=self.ema_period, adjust=False).mean()

        # Calculate ATR
        atr_indicator = ATR(period=self.atr_period)
        atr = atr_indicator.calculate(data)

        # Upper and lower channels
        upper = middle + (atr * self.atr_multiplier)
        lower = middle - (atr * self.atr_multiplier)

        return pd.DataFrame({
            'middle': middle,
            'upper': upper,
            'lower': lower,
        }, index=data.index)
