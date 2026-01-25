"""Tests for backtesting engine."""
import pytest
import pandas as pd
import numpy as np

from backtest import Backtester, BacktestResult
from strategies import MomentumStrategy


class TestBacktester:
    """Tests for Backtester class."""

    def test_initialization(self):
        """Test backtester initialization."""
        backtester = Backtester(
            initial_capital=100000.0,
            commission_rate=0.0001,
            slippage_rate=0.0001,
        )

        assert backtester.initial_capital == 100000.0
        assert backtester.commission_rate == 0.0001
        assert backtester.slippage_rate == 0.0001

    def test_run_backtest(self, sample_ohlcv_data):
        """Test running a backtest."""
        strategy = MomentumStrategy(fast_period=10, slow_period=20)
        backtester = Backtester(initial_capital=100000.0)

        result = backtester.run(strategy, sample_ohlcv_data, verbose=False)

        assert isinstance(result, BacktestResult)
        assert len(result.equity_curve) == len(sample_ohlcv_data)
        assert result.initial_capital == 100000.0

    def test_backtest_result_metrics(self, sample_ohlcv_data):
        """Test backtest result contains correct metrics."""
        strategy = MomentumStrategy(fast_period=10, slow_period=20)
        backtester = Backtester()

        result = backtester.run(strategy, sample_ohlcv_data, verbose=False)

        metrics = result.performance_metrics
        assert 'total_return' in metrics
        assert 'sharpe_ratio' in metrics
        assert 'max_drawdown' in metrics
        assert 'num_trades' in metrics
        assert 'win_rate' in metrics

    def test_position_tracking(self, sample_ohlcv_data):
        """Test position tracking during backtest."""
        strategy = MomentumStrategy(fast_period=10, slow_period=20)
        backtester = Backtester()

        result = backtester.run(strategy, sample_ohlcv_data, verbose=False)

        assert isinstance(result.positions, pd.DataFrame)
        assert 'position' in result.positions.columns
        assert 'cash' in result.positions.columns
        assert 'portfolio_value' in result.positions.columns

    def test_trades_tracking(self, sample_ohlcv_data):
        """Test trade tracking."""
        strategy = MomentumStrategy(fast_period=10, slow_period=20)
        backtester = Backtester()

        result = backtester.run(strategy, sample_ohlcv_data, verbose=False)

        if len(result.trades) > 0:
            assert 'price' in result.trades.columns
            assert 'size' in result.trades.columns
            assert 'commission' in result.trades.columns

    def test_commission_calculation(self, sample_ohlcv_data):
        """Test commission is properly calculated."""
        strategy = MomentumStrategy(fast_period=10, slow_period=20)
        backtester = Backtester(commission_rate=0.001)  # 10 bps

        result = backtester.run(strategy, sample_ohlcv_data, verbose=False)

        if len(result.trades) > 0:
            total_commission = result.trades['commission'].sum()
            assert total_commission > 0

    def test_fixed_position_sizing(self, sample_ohlcv_data):
        """Test fixed position sizing."""
        strategy = MomentumStrategy(fast_period=10, slow_period=20)
        backtester = Backtester(
            position_size_method='fixed',
            position_size_value=2.0,
        )

        result = backtester.run(strategy, sample_ohlcv_data, verbose=False)

        # Check max position is around 2 contracts
        max_position = result.positions['position'].abs().max()
        assert max_position <= 2.5  # Allow some tolerance

    def test_percent_position_sizing(self, sample_ohlcv_data):
        """Test percentage-based position sizing."""
        strategy = MomentumStrategy(fast_period=10, slow_period=20)
        backtester = Backtester(
            position_size_method='percent',
            position_size_value=0.1,  # 10% of capital
        )

        result = backtester.run(strategy, sample_ohlcv_data, verbose=False)

        assert result is not None
        assert len(result.positions) > 0

    def test_contract_multiplier(self, sample_ohlcv_data):
        """Test contract multiplier handling."""
        strategy = MomentumStrategy(fast_period=10, slow_period=20)
        backtester = Backtester()

        # ES contract multiplier = 50
        result = backtester.run(
            strategy,
            sample_ohlcv_data,
            contract_multiplier=50.0,
            verbose=False,
        )

        assert result is not None

    def test_summary_string(self, sample_ohlcv_data):
        """Test backtest result summary generation."""
        strategy = MomentumStrategy(fast_period=10, slow_period=20)
        backtester = Backtester()

        result = backtester.run(strategy, sample_ohlcv_data, verbose=False)
        summary = result.summary()

        assert isinstance(summary, str)
        assert 'BACKTEST SUMMARY' in summary
        assert 'Total Return' in summary
        assert 'Sharpe Ratio' in summary

    def test_drawdown_calculation(self, sample_ohlcv_data):
        """Test drawdown calculation."""
        strategy = MomentumStrategy(fast_period=10, slow_period=20)
        backtester = Backtester()

        result = backtester.run(strategy, sample_ohlcv_data, verbose=False)

        assert result.drawdown_series is not None
        assert len(result.drawdown_series) == len(sample_ohlcv_data)
        assert result.drawdown_series.max() <= 0  # Drawdown is negative

    def test_returns_calculation(self, sample_ohlcv_data):
        """Test returns calculation."""
        strategy = MomentumStrategy(fast_period=10, slow_period=20)
        backtester = Backtester()

        result = backtester.run(strategy, sample_ohlcv_data, verbose=False)

        assert result.daily_returns is not None
        assert len(result.daily_returns) == len(sample_ohlcv_data)
