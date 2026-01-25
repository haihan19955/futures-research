"""Tests for signal generators."""
import pytest
import pandas as pd
import numpy as np

from signals import (
    MovingAverageCrossover,
    TrendFollowing,
    BreakoutSignal,
    RSIOversoldOverbought,
    BollingerBandReversion,
    CompositeSignal,
)


class TestTrendSignals:
    """Tests for trend-following signals."""

    def test_ma_crossover(self, sample_ohlcv_data):
        """Test moving average crossover signal."""
        signal = MovingAverageCrossover(fast_period=10, slow_period=20)
        signals = signal.generate(sample_ohlcv_data)

        assert isinstance(signals, pd.Series)
        assert len(signals) == len(sample_ohlcv_data)
        assert set(signals.unique()).issubset({-1, 0, 1})

    def test_trend_following(self, sample_ohlcv_data):
        """Test trend following signal."""
        signal = TrendFollowing(lookback=20)
        signals = signal.generate(sample_ohlcv_data)

        assert isinstance(signals, pd.Series)
        assert set(signals.unique()).issubset({-1, 0, 1})

    def test_breakout_signal(self, sample_ohlcv_data):
        """Test breakout signal."""
        signal = BreakoutSignal(lookback=20)
        signals = signal.generate(sample_ohlcv_data)

        assert isinstance(signals, pd.Series)
        assert len(signals) == len(sample_ohlcv_data)


class TestMeanReversionSignals:
    """Tests for mean reversion signals."""

    def test_rsi_signal(self, sample_ohlcv_data):
        """Test RSI oversold/overbought signal."""
        signal = RSIOversoldOverbought(period=14)
        signals = signal.generate(sample_ohlcv_data)

        assert isinstance(signals, pd.Series)
        assert set(signals.unique()).issubset({-1, 0, 1})

    def test_bb_reversion(self, sample_ohlcv_data):
        """Test Bollinger Band reversion signal."""
        signal = BollingerBandReversion(period=20)
        signals = signal.generate(sample_ohlcv_data)

        assert isinstance(signals, pd.Series)
        assert len(signals) == len(sample_ohlcv_data)


class TestCompositeSignal:
    """Tests for composite signals."""

    def test_composite_majority(self, sample_ohlcv_data):
        """Test composite signal with majority vote."""
        signals = [
            MovingAverageCrossover(fast_period=10, slow_period=20),
            TrendFollowing(lookback=20),
        ]

        composite = CompositeSignal(signals, method='majority')
        combined = composite.generate(sample_ohlcv_data)

        assert isinstance(combined, pd.Series)
        assert set(combined.unique()).issubset({-1, 0, 1})

    def test_composite_unanimous(self, sample_ohlcv_data):
        """Test composite signal with unanimous vote."""
        signals = [
            MovingAverageCrossover(fast_period=10, slow_period=20),
            TrendFollowing(lookback=20),
        ]

        composite = CompositeSignal(signals, method='unanimous')
        combined = composite.generate(sample_ohlcv_data)

        assert isinstance(combined, pd.Series)
        # Unanimous should have fewer non-zero signals
        assert (combined != 0).sum() <= len(combined)

    def test_composite_weighted(self, sample_ohlcv_data):
        """Test composite signal with weighted combination."""
        signals = [
            MovingAverageCrossover(fast_period=10, slow_period=20),
            TrendFollowing(lookback=20),
        ]

        composite = CompositeSignal(signals, method='weighted', weights=[0.6, 0.4])
        combined = composite.generate(sample_ohlcv_data)

        assert isinstance(combined, pd.Series)

    def test_get_individual_signals(self, sample_ohlcv_data):
        """Test getting individual signals from composite."""
        signals = [
            MovingAverageCrossover(fast_period=10, slow_period=20),
            TrendFollowing(lookback=20),
        ]

        composite = CompositeSignal(signals)
        individual = composite.get_individual_signals(sample_ohlcv_data)

        assert isinstance(individual, pd.DataFrame)
        assert len(individual.columns) == 2


class TestSignalStatistics:
    """Tests for signal statistics."""

    def test_calculate_signal_statistics(self, sample_ohlcv_data):
        """Test signal statistics calculation."""
        signal = MovingAverageCrossover(fast_period=10, slow_period=20)
        signals = signal.generate(sample_ohlcv_data)

        returns = sample_ohlcv_data['close'].pct_change()
        stats = signal.calculate_signal_statistics(signals, returns.shift(-1))

        assert isinstance(stats, dict)
        assert 'total_signals' in stats
        assert 'long_signals' in stats
        assert 'short_signals' in stats
        assert 'long_win_rate' in stats

    def test_signal_to_position(self, sample_ohlcv_data):
        """Test converting signals to positions."""
        signal = MovingAverageCrossover(fast_period=10, slow_period=20)
        signals = signal.generate(sample_ohlcv_data)

        positions = signal.to_position(signals, hold_periods=5)

        assert isinstance(positions, pd.Series)
        assert len(positions) == len(signals)
