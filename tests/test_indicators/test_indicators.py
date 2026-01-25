"""Tests for technical indicators."""
import pytest
import pandas as pd
import numpy as np

from indicators import (
    SimpleMovingAverage,
    ExponentialMovingAverage,
    RSI,
    MACD,
    ATR,
    BollingerBands,
    VWAP,
    OnBalanceVolume,
    CompositeIndicator,
)


class TestMomentumIndicators:
    """Tests for momentum indicators."""

    def test_sma(self, sample_ohlcv_data):
        """Test Simple Moving Average."""
        sma = SimpleMovingAverage(period=20)
        result = sma.calculate(sample_ohlcv_data)

        assert isinstance(result, pd.Series)
        assert len(result) == len(sample_ohlcv_data)
        assert result.isna().sum() == 19  # First 19 values are NaN

        # Check that SMA is average of last 20 values
        idx = 30
        expected = sample_ohlcv_data['close'].iloc[idx-19:idx+1].mean()
        assert abs(result.iloc[idx] - expected) < 1e-10

    def test_ema(self, sample_ohlcv_data):
        """Test Exponential Moving Average."""
        ema = ExponentialMovingAverage(period=20)
        result = ema.calculate(sample_ohlcv_data)

        assert isinstance(result, pd.Series)
        assert len(result) == len(sample_ohlcv_data)

        # EMA should be less volatile than price
        ema_std = result.std()
        price_std = sample_ohlcv_data['close'].std()
        assert ema_std < price_std

    def test_rsi(self, sample_ohlcv_data):
        """Test Relative Strength Index."""
        rsi = RSI(period=14)
        result = rsi.calculate(sample_ohlcv_data)

        assert isinstance(result, pd.Series)
        assert len(result) == len(sample_ohlcv_data)

        # RSI should be between 0 and 100
        assert result.min() >= 0
        assert result.max() <= 100

    def test_macd(self, sample_ohlcv_data):
        """Test MACD."""
        macd = MACD(fast_period=12, slow_period=26, signal_period=9)
        result = macd.calculate(sample_ohlcv_data)

        assert isinstance(result, pd.DataFrame)
        assert 'macd' in result.columns
        assert 'signal' in result.columns
        assert 'histogram' in result.columns

        # Histogram should be MACD - Signal
        assert np.allclose(
            result['histogram'],
            result['macd'] - result['signal'],
            equal_nan=True
        )


class TestVolatilityIndicators:
    """Tests for volatility indicators."""

    def test_atr(self, sample_ohlcv_data):
        """Test Average True Range."""
        atr = ATR(period=14)
        result = atr.calculate(sample_ohlcv_data)

        assert isinstance(result, pd.Series)
        assert len(result) == len(sample_ohlcv_data)

        # ATR should always be positive
        assert (result.dropna() > 0).all()

    def test_bollinger_bands(self, sample_ohlcv_data):
        """Test Bollinger Bands."""
        bb = BollingerBands(period=20, num_std=2.0)
        result = bb.calculate(sample_ohlcv_data)

        assert isinstance(result, pd.DataFrame)
        assert 'middle' in result.columns
        assert 'upper' in result.columns
        assert 'lower' in result.columns

        # Upper should be above middle, middle above lower
        valid_rows = result.dropna()
        assert (valid_rows['upper'] >= valid_rows['middle']).all()
        assert (valid_rows['middle'] >= valid_rows['lower']).all()


class TestVolumeIndicators:
    """Tests for volume indicators."""

    def test_vwap(self, sample_ohlcv_data):
        """Test VWAP."""
        vwap = VWAP()
        result = vwap.calculate(sample_ohlcv_data)

        assert isinstance(result, pd.Series)
        assert len(result) == len(sample_ohlcv_data)

        # VWAP should be within reasonable range of prices
        assert result.min() >= sample_ohlcv_data['low'].min() * 0.9
        assert result.max() <= sample_ohlcv_data['high'].max() * 1.1

    def test_obv(self, sample_ohlcv_data):
        """Test On-Balance Volume."""
        obv = OnBalanceVolume()
        result = obv.calculate(sample_ohlcv_data)

        assert isinstance(result, pd.Series)
        assert len(result) == len(sample_ohlcv_data)

        # OBV should be cumulative
        assert result.iloc[0] == 0 or pd.isna(result.iloc[0])


class TestCompositeIndicator:
    """Tests for composite indicator."""

    def test_composite_single_indicator(self, sample_ohlcv_data):
        """Test composite with single indicator."""
        sma20 = SimpleMovingAverage(period=20)
        composite = CompositeIndicator([sma20])

        result = composite.calculate(sample_ohlcv_data)

        assert isinstance(result, pd.DataFrame)
        assert 'SMA_20' in result.columns

    def test_composite_multiple_indicators(self, sample_ohlcv_data):
        """Test composite with multiple indicators."""
        indicators = [
            SimpleMovingAverage(period=20),
            RSI(period=14),
            ATR(period=14),
        ]

        composite = CompositeIndicator(indicators)
        result = composite.calculate(sample_ohlcv_data)

        assert isinstance(result, pd.DataFrame)
        assert 'SMA_20' in result.columns
        assert 'RSI_14' in result.columns
        assert 'ATR_14' in result.columns

    def test_composite_multi_column_indicator(self, sample_ohlcv_data):
        """Test composite with multi-column indicator."""
        indicators = [
            BollingerBands(period=20),
            MACD(),
        ]

        composite = CompositeIndicator(indicators)
        result = composite.calculate(sample_ohlcv_data)

        assert isinstance(result, pd.DataFrame)
        # BB returns multiple columns
        assert 'BB_20_middle' in result.columns
        assert 'BB_20_upper' in result.columns
        assert 'BB_20_lower' in result.columns
        # MACD returns multiple columns
        assert 'MACD_macd' in result.columns
        assert 'MACD_signal' in result.columns

    def test_composite_add_indicator(self, sample_ohlcv_data):
        """Test adding indicator to composite."""
        composite = CompositeIndicator([SimpleMovingAverage(period=20)])

        composite.add_indicator(RSI(period=14))

        result = composite.calculate(sample_ohlcv_data)

        assert len(composite) == 2
        assert 'SMA_20' in result.columns
        assert 'RSI_14' in result.columns

    def test_composite_get_indicator(self):
        """Test getting indicator from composite."""
        sma = SimpleMovingAverage(period=20)
        rsi = RSI(period=14)
        composite = CompositeIndicator([sma, rsi])

        retrieved = composite.get_indicator('SMA_20')
        assert retrieved is sma

        with pytest.raises(KeyError):
            composite.get_indicator('NONEXISTENT')


class TestIndicatorValidation:
    """Tests for indicator input validation."""

    def test_empty_data(self):
        """Test indicators handle empty data gracefully."""
        empty_df = pd.DataFrame()

        sma = SimpleMovingAverage(period=20)

        with pytest.raises(ValueError, match="empty"):
            sma.calculate(empty_df)

    def test_missing_columns(self, sample_ohlcv_data):
        """Test indicators validate required columns."""
        df = sample_ohlcv_data[['open', 'high']].copy()  # Missing 'low', 'close'

        atr = ATR(period=14)

        with pytest.raises(ValueError, match="Missing required columns"):
            atr.calculate(df)
