"""Tests for strategy implementations."""
import pytest
import pandas as pd
import numpy as np

from strategies import (
    MomentumStrategy,
    MeanReversionStrategy,
    MultiStrategy,
    ParameterOptimizer,
    WalkForwardOptimizer,
)


class TestMomentumStrategy:
    """Tests for momentum strategy."""

    def test_generate_signals(self, sample_ohlcv_data):
        """Test momentum strategy signal generation."""
        strategy = MomentumStrategy(fast_period=10, slow_period=20)
        signals = strategy.generate_signals(sample_ohlcv_data)

        assert isinstance(signals, pd.Series)
        assert len(signals) == len(sample_ohlcv_data)

    def test_run_strategy(self, sample_ohlcv_data):
        """Test running momentum strategy."""
        strategy = MomentumStrategy(fast_period=10, slow_period=20)
        result = strategy.run(sample_ohlcv_data)

        assert isinstance(result, pd.DataFrame)
        assert 'signal' in result.columns
        assert 'returns' in result.columns
        assert 'strategy_returns' in result.columns
        assert 'equity' in result.columns

    def test_performance_metrics(self, sample_ohlcv_data):
        """Test performance metrics calculation."""
        strategy = MomentumStrategy(fast_period=10, slow_period=20)
        result = strategy.run(sample_ohlcv_data)

        metrics = strategy.calculate_performance_metrics(result['strategy_returns'])

        assert isinstance(metrics, dict)
        assert 'sharpe_ratio' in metrics
        assert 'max_drawdown' in metrics
        assert 'total_return' in metrics
        assert 'win_rate' in metrics

    def test_with_position_sizing(self, sample_ohlcv_data):
        """Test strategy with position sizing."""
        strategy = MomentumStrategy(use_position_sizing=True)
        result = strategy.run(sample_ohlcv_data)

        assert result is not None


class TestMeanReversionStrategy:
    """Tests for mean reversion strategy."""

    def test_generate_signals(self, sample_ohlcv_data):
        """Test mean reversion signal generation."""
        strategy = MeanReversionStrategy()
        signals = strategy.generate_signals(sample_ohlcv_data)

        assert isinstance(signals, pd.Series)
        assert set(signals.unique()).issubset({-1, 0, 1})

    def test_signal_methods(self, sample_ohlcv_data):
        """Test different signal combination methods."""
        # Test 'any' method
        strategy_any = MeanReversionStrategy(signal_method='any')
        signals_any = strategy_any.generate_signals(sample_ohlcv_data)
        assert signals_any is not None

        # Test 'both' method
        strategy_both = MeanReversionStrategy(signal_method='both')
        signals_both = strategy_both.generate_signals(sample_ohlcv_data)
        assert signals_both is not None

        # 'both' should have fewer signals than 'any'
        assert (signals_both != 0).sum() <= (signals_any != 0).sum()


class TestMultiStrategy:
    """Tests for multi-strategy ensemble."""

    def test_fixed_weight_combination(self, sample_ohlcv_data):
        """Test fixed weight combination."""
        strategies = [
            MomentumStrategy(fast_period=10, slow_period=20),
            MeanReversionStrategy(),
        ]

        multi = MultiStrategy(strategies, rebalance_method='fixed')
        result = multi.run(sample_ohlcv_data)

        assert isinstance(result, pd.DataFrame)

    def test_equal_risk_combination(self, sample_ohlcv_data):
        """Test equal risk combination."""
        strategies = [
            MomentumStrategy(fast_period=10, slow_period=20),
            MeanReversionStrategy(),
        ]

        multi = MultiStrategy(strategies, rebalance_method='equal_risk')
        result = multi.run(sample_ohlcv_data)

        assert isinstance(result, pd.DataFrame)

    def test_strategy_contributions(self, sample_ohlcv_data):
        """Test getting strategy contributions."""
        strategies = [
            MomentumStrategy(fast_period=10, slow_period=20),
            MeanReversionStrategy(),
        ]

        multi = MultiStrategy(strategies)
        contributions = multi.get_strategy_contributions(sample_ohlcv_data)

        assert isinstance(contributions, pd.DataFrame)
        assert len(contributions.columns) == 2

    def test_correlation_matrix(self, sample_ohlcv_data):
        """Test strategy correlation matrix."""
        strategies = [
            MomentumStrategy(fast_period=10, slow_period=20),
            MeanReversionStrategy(),
        ]

        multi = MultiStrategy(strategies)
        corr_matrix = multi.get_correlation_matrix(sample_ohlcv_data)

        assert isinstance(corr_matrix, pd.DataFrame)
        assert corr_matrix.shape == (2, 2)


class TestParameterOptimizer:
    """Tests for parameter optimizer."""

    def test_optimization(self, sample_ohlcv_data):
        """Test parameter optimization."""
        param_grid = {
            'fast_period': [10, 15, 20],
            'slow_period': [30, 40, 50],
        }

        optimizer = ParameterOptimizer(
            strategy_class=MomentumStrategy,
            param_grid=param_grid,
            metric='sharpe_ratio',
        )

        result = optimizer.optimize(sample_ohlcv_data, verbose=False)

        assert 'best_parameters' in result
        assert 'best_metrics' in result
        assert 'all_results' in result

        assert isinstance(result['best_parameters'], dict)
        assert 'fast_period' in result['best_parameters']
        assert 'slow_period' in result['best_parameters']

    def test_get_results_dataframe(self, sample_ohlcv_data):
        """Test getting results as DataFrame."""
        param_grid = {
            'fast_period': [10, 20],
            'slow_period': [30, 40],
        }

        optimizer = ParameterOptimizer(
            strategy_class=MomentumStrategy,
            param_grid=param_grid,
        )

        optimizer.optimize(sample_ohlcv_data, verbose=False)
        df = optimizer.get_results_dataframe()

        assert isinstance(df, pd.DataFrame)
        assert len(df) == 4  # 2 x 2 combinations
        assert 'fast_period' in df.columns
        assert 'slow_period' in df.columns


class TestWalkForwardOptimizer:
    """Tests for walk-forward optimizer."""

    def test_walk_forward(self, sample_ohlcv_data):
        """Test walk-forward optimization."""
        # Use shorter periods for testing
        param_grid = {
            'fast_period': [10, 15],
            'slow_period': [30, 40],
        }

        optimizer = WalkForwardOptimizer(
            strategy_class=MomentumStrategy,
            param_grid=param_grid,
            train_period=40,
            test_period=20,
            anchored=False,
        )

        result = optimizer.run(sample_ohlcv_data, verbose=False)

        assert 'walk_forward_results' in result
        assert 'oos_returns' in result
        assert 'overall_oos_metrics' in result

        assert len(result['walk_forward_results']) > 0

    def test_parameter_stability(self, sample_ohlcv_data):
        """Test parameter stability analysis."""
        param_grid = {
            'fast_period': [10, 15],
            'slow_period': [30, 40],
        }

        optimizer = WalkForwardOptimizer(
            strategy_class=MomentumStrategy,
            param_grid=param_grid,
            train_period=40,
            test_period=20,
        )

        optimizer.run(sample_ohlcv_data, verbose=False)
        stability_df = optimizer.get_parameter_stability()

        assert isinstance(stability_df, pd.DataFrame)
        assert 'fast_period' in stability_df.columns
        assert 'slow_period' in stability_df.columns

    def test_performance_comparison(self, sample_ohlcv_data):
        """Test IS vs OOS performance comparison."""
        param_grid = {
            'fast_period': [10, 15],
            'slow_period': [30, 40],
        }

        optimizer = WalkForwardOptimizer(
            strategy_class=MomentumStrategy,
            param_grid=param_grid,
            train_period=40,
            test_period=20,
        )

        optimizer.run(sample_ohlcv_data, verbose=False)
        comparison_df = optimizer.get_performance_comparison()

        assert isinstance(comparison_df, pd.DataFrame)
        assert 'is_sharpe' in comparison_df.columns
        assert 'oos_sharpe' in comparison_df.columns

    def test_anchored_walk_forward(self, sample_ohlcv_data):
        """Test anchored walk-forward (expanding window)."""
        param_grid = {
            'fast_period': [10, 15],
            'slow_period': [30, 40],
        }

        optimizer = WalkForwardOptimizer(
            strategy_class=MomentumStrategy,
            param_grid=param_grid,
            train_period=40,
            test_period=20,
            anchored=True,  # Expanding window
        )

        result = optimizer.run(sample_ohlcv_data, verbose=False)

        assert len(result['walk_forward_results']) > 0
