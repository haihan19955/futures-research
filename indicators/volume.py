"""Volume-based technical indicators."""
import pandas as pd
import numpy as np

from .base_indicator import BaseIndicator


class VolumeMA(BaseIndicator):
    """Volume Moving Average."""

    def __init__(self, period: int = 20):
        """
        Initialize Volume MA.

        Args:
            period: Lookback period
        """
        super().__init__(name=f"VolumeMA_{period}")
        self.period = period

    def calculate(self, data: pd.DataFrame) -> pd.Series:
        """
        Calculate volume moving average.

        Args:
            data: Input DataFrame with volume

        Returns:
            Series with volume MA
        """
        self.validate_data(data, ['volume'])
        return data['volume'].rolling(window=self.period).mean()


class VWAP(BaseIndicator):
    """
    Volume Weighted Average Price.

    Note: This is typically calculated intraday. For daily data,
    this calculates cumulative VWAP from start of data.
    """

    def __init__(self, reset_period: str = None):
        """
        Initialize VWAP.

        Args:
            reset_period: Period to reset VWAP ('D' for daily, 'W' for weekly, etc.)
                         None for cumulative from start
        """
        super().__init__(name="VWAP")
        self.reset_period = reset_period

    def calculate(self, data: pd.DataFrame) -> pd.Series:
        """
        Calculate VWAP.

        Args:
            data: Input DataFrame with OHLC and volume

        Returns:
            Series with VWAP values
        """
        self.validate_data(data, ['high', 'low', 'close', 'volume'])

        # Typical price
        typical_price = (data['high'] + data['low'] + data['close']) / 3

        # Calculate VWAP
        if self.reset_period:
            # Group by period and calculate VWAP within each period
            grouped = data.groupby(pd.Grouper(freq=self.reset_period))

            vwap_list = []
            for _, group in grouped:
                tpv = (typical_price.loc[group.index] * group['volume']).cumsum()
                vol_sum = group['volume'].cumsum()
                group_vwap = tpv / vol_sum
                vwap_list.append(group_vwap)

            vwap = pd.concat(vwap_list)
        else:
            # Cumulative VWAP
            tpv_cumsum = (typical_price * data['volume']).cumsum()
            volume_cumsum = data['volume'].cumsum()
            vwap = tpv_cumsum / volume_cumsum

        return vwap


class OnBalanceVolume(BaseIndicator):
    """On-Balance Volume (OBV)."""

    def __init__(self):
        """Initialize OBV."""
        super().__init__(name="OBV")

    def calculate(self, data: pd.DataFrame) -> pd.Series:
        """
        Calculate OBV.

        Args:
            data: Input DataFrame with close and volume

        Returns:
            Series with OBV values
        """
        self.validate_data(data, ['close', 'volume'])

        # Calculate price direction
        price_change = data['close'].diff()

        # OBV calculation
        obv = (np.sign(price_change) * data['volume']).fillna(0).cumsum()

        return obv


class AccumulationDistribution(BaseIndicator):
    """Accumulation/Distribution Line."""

    def __init__(self):
        """Initialize A/D."""
        super().__init__(name="AD")

    def calculate(self, data: pd.DataFrame) -> pd.Series:
        """
        Calculate Accumulation/Distribution.

        Args:
            data: Input DataFrame with OHLC and volume

        Returns:
            Series with A/D values
        """
        self.validate_data(data, ['high', 'low', 'close', 'volume'])

        # Money Flow Multiplier
        mfm = (
            (data['close'] - data['low']) - (data['high'] - data['close'])
        ) / (data['high'] - data['low'])

        # Handle division by zero
        mfm = mfm.fillna(0)

        # Money Flow Volume
        mfv = mfm * data['volume']

        # Accumulation/Distribution Line
        ad_line = mfv.cumsum()

        return ad_line


class ChaikinMoneyFlow(BaseIndicator):
    """Chaikin Money Flow."""

    def __init__(self, period: int = 20):
        """
        Initialize CMF.

        Args:
            period: Lookback period
        """
        super().__init__(name=f"CMF_{period}")
        self.period = period

    def calculate(self, data: pd.DataFrame) -> pd.Series:
        """
        Calculate Chaikin Money Flow.

        Args:
            data: Input DataFrame with OHLC and volume

        Returns:
            Series with CMF values
        """
        self.validate_data(data, ['high', 'low', 'close', 'volume'])

        # Money Flow Multiplier
        mfm = (
            (data['close'] - data['low']) - (data['high'] - data['close'])
        ) / (data['high'] - data['low'])
        mfm = mfm.fillna(0)

        # Money Flow Volume
        mfv = mfm * data['volume']

        # CMF = sum(MFV, period) / sum(volume, period)
        mfv_sum = mfv.rolling(window=self.period).sum()
        volume_sum = data['volume'].rolling(window=self.period).sum()

        cmf = mfv_sum / volume_sum

        return cmf


class VolumeRateOfChange(BaseIndicator):
    """Volume Rate of Change."""

    def __init__(self, period: int = 14):
        """
        Initialize Volume ROC.

        Args:
            period: Lookback period
        """
        super().__init__(name=f"VolumeROC_{period}")
        self.period = period

    def calculate(self, data: pd.DataFrame) -> pd.Series:
        """
        Calculate Volume ROC.

        Args:
            data: Input DataFrame with volume

        Returns:
            Series with Volume ROC percentage
        """
        self.validate_data(data, ['volume'])

        current_vol = data['volume']
        previous_vol = data['volume'].shift(self.period)

        volume_roc = ((current_vol - previous_vol) / previous_vol) * 100

        return volume_roc


class ForceIndex(BaseIndicator):
    """Force Index."""

    def __init__(self, period: int = 13):
        """
        Initialize Force Index.

        Args:
            period: EMA smoothing period
        """
        super().__init__(name=f"ForceIndex_{period}")
        self.period = period

    def calculate(self, data: pd.DataFrame) -> pd.Series:
        """
        Calculate Force Index.

        Args:
            data: Input DataFrame with close and volume

        Returns:
            Series with Force Index values
        """
        self.validate_data(data, ['close', 'volume'])

        # Raw Force Index = (Close - Previous Close) * Volume
        price_change = data['close'].diff()
        raw_force_index = price_change * data['volume']

        # Smooth with EMA
        force_index = raw_force_index.ewm(span=self.period, adjust=False).mean()

        return force_index
