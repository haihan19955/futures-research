"""
Example 06: Strategy Optimization

Demonstrates strategy backtesting, parameter optimization, and walk-forward analysis.
"""
from datetime import datetime
import pandas as pd

from data.loaders.csv_loader import CSVDataLoader
from strategies import (
    MomentumStrategy,
    MeanReversionStrategy,
    MultiStrategy,
    ParameterOptimizer,
    WalkForwardOptimizer,
)
from config.settings import settings
from utils import setup_logging, get_logger

# Setup logging
setup_logging(log_level="INFO", log_dir=settings.log_dir)
logger = get_logger(__name__)


def load_sample_data():
    """Load sample data."""
    data_dir = settings.project_root / "examples" / "data"
    loader = CSVDataLoader(data_directory=str(data_dir))

    data = loader.load_data(
        symbol='ES',
        start_date=datetime(2023, 1, 1),
        end_date=datetime(2023, 12, 31),
    )

    return data


def example_momentum_strategy():
    """Example: Run momentum strategy."""
    logger.info("=" * 60)
    logger.info("Example: Momentum Strategy")
    logger.info("=" * 60)

    data = load_sample_data()

    # Create and run strategy
    strategy = MomentumStrategy(
        fast_period=20,
        slow_period=50,
        use_position_sizing=True,
    )

    result = strategy.run(data)

    # Calculate performance metrics
    metrics = strategy.calculate_performance_metrics(result['strategy_returns'])

    logger.info(f"\nPerformance Metrics:")
    logger.info(f"  Total Return: {metrics['total_return']:.2%}")
    logger.info(f"  Annualized Return: {metrics['annualized_return']:.2%}")
    logger.info(f"  Annualized Volatility: {metrics['annualized_volatility']:.2%}")
    logger.info(f"  Sharpe Ratio: {metrics['sharpe_ratio']:.2f}")
    logger.info(f"  Sortino Ratio: {metrics['sortino_ratio']:.2f}")
    logger.info(f"  Max Drawdown: {metrics['max_drawdown']:.2%}")
    logger.info(f"  Calmar Ratio: {metrics['calmar_ratio']:.2f}")
    logger.info(f"  Win Rate: {metrics['win_rate']:.1%}")
    logger.info(f"  Profit Factor: {metrics['profit_factor']:.2f}")
    logger.info(f"  Number of Trades: {metrics['num_trades']}")


def example_mean_reversion_strategy():
    """Example: Run mean reversion strategy."""
    logger.info("\n" + "=" * 60)
    logger.info("Example: Mean Reversion Strategy")
    logger.info("=" * 60)

    data = load_sample_data()

    # Create and run strategy
    strategy = MeanReversionStrategy(
        rsi_period=14,
        bb_period=20,
        signal_method='both',  # Both RSI and BB must agree
    )

    result = strategy.run(data)
    metrics = strategy.calculate_performance_metrics(result['strategy_returns'])

    logger.info(f"\nPerformance Metrics:")
    logger.info(f"  Total Return: {metrics['total_return']:.2%}")
    logger.info(f"  Sharpe Ratio: {metrics['sharpe_ratio']:.2f}")
    logger.info(f"  Max Drawdown: {metrics['max_drawdown']:.2%}")
    logger.info(f"  Win Rate: {metrics['win_rate']:.1%}")


def example_multi_strategy():
    """Example: Multi-strategy ensemble."""
    logger.info("\n" + "=" * 60)
    logger.info("Example: Multi-Strategy Ensemble")
    logger.info("=" * 60)

    data = load_sample_data()

    # Create multiple strategies
    strategies = [
        MomentumStrategy(fast_period=20, slow_period=50),
        MeanReversionStrategy(signal_method='any'),
    ]

    # Test different rebalancing methods
    for method in ['fixed', 'equal_risk']:
        logger.info(f"\n{method.upper()} Rebalancing:")

        multi = MultiStrategy(
            strategies=strategies,
            rebalance_method=method,
            name=f"Multi_{method}"
        )

        result = multi.run(data)
        metrics = multi.calculate_performance_metrics(result['strategy_returns'])

        logger.info(f"  Total Return: {metrics['total_return']:.2%}")
        logger.info(f"  Sharpe Ratio: {metrics['sharpe_ratio']:.2f}")
        logger.info(f"  Max Drawdown: {metrics['max_drawdown']:.2%}")

    # Show correlation between strategies
    multi = MultiStrategy(strategies=strategies)
    corr_matrix = multi.get_correlation_matrix(data)

    logger.info(f"\nStrategy Correlation Matrix:")
    logger.info(f"\n{corr_matrix.to_string()}")


def example_parameter_optimization():
    """Example: Parameter optimization."""
    logger.info("\n" + "=" * 60)
    logger.info("Example: Parameter Optimization")
    logger.info("=" * 60)

    data = load_sample_data()

    # Define parameter grid
    param_grid = {
        'fast_period': [10, 15, 20, 25],
        'slow_period': [30, 40, 50, 60],
    }

    logger.info(f"\nOptimizing parameters...")
    logger.info(f"  Parameter combinations: {len(param_grid['fast_period']) * len(param_grid['slow_period'])}")

    # Run optimization
    optimizer = ParameterOptimizer(
        strategy_class=MomentumStrategy,
        param_grid=param_grid,
        metric='sharpe_ratio',
    )

    result = optimizer.optimize(data, verbose=False)

    logger.info(f"\nOptimization Results:")
    logger.info(f"  Best Parameters: {result['best_parameters']}")
    logger.info(f"  Best Sharpe: {result['best_metrics']['sharpe_ratio']:.2f}")
    logger.info(f"  Best Return: {result['best_metrics']['total_return']:.2%}")
    logger.info(f"  Max Drawdown: {result['best_metrics']['max_drawdown']:.2%}")

    # Show top 5 parameter combinations
    results_df = optimizer.get_results_dataframe()
    top_5 = results_df.nlargest(5, 'sharpe_ratio')[
        ['fast_period', 'slow_period', 'sharpe_ratio', 'total_return', 'max_drawdown']
    ]

    logger.info(f"\nTop 5 Parameter Combinations:")
    logger.info(f"\n{top_5.to_string()}")


def example_walk_forward_optimization():
    """Example: Walk-forward optimization."""
    logger.info("\n" + "=" * 60)
    logger.info("Example: Walk-Forward Optimization")
    logger.info("=" * 60)

    data = load_sample_data()

    # Define parameter grid (smaller for walk-forward)
    param_grid = {
        'fast_period': [15, 20, 25],
        'slow_period': [40, 50, 60],
    }

    logger.info(f"\nRunning walk-forward optimization...")
    logger.info(f"  Train period: 60 days")
    logger.info(f"  Test period: 20 days")

    # Run walk-forward optimization
    optimizer = WalkForwardOptimizer(
        strategy_class=MomentumStrategy,
        param_grid=param_grid,
        train_period=60,
        test_period=20,
        anchored=False,
        metric='sharpe_ratio',
    )

    result = optimizer.run(data, verbose=False)

    logger.info(f"\nWalk-Forward Results:")
    logger.info(f"  Number of iterations: {len(result['walk_forward_results'])}")
    logger.info(f"\nOverall Out-of-Sample Performance:")
    logger.info(f"  OOS Return: {result['overall_oos_metrics']['total_return']:.2%}")
    logger.info(f"  OOS Sharpe: {result['overall_oos_metrics']['sharpe_ratio']:.2f}")
    logger.info(f"  OOS Max DD: {result['overall_oos_metrics']['max_drawdown']:.2%}")

    # Compare IS vs OOS performance
    comparison = optimizer.get_performance_comparison()

    logger.info(f"\nIn-Sample vs Out-of-Sample Comparison:")
    logger.info(f"  Avg IS Sharpe: {comparison['is_sharpe'].mean():.2f}")
    logger.info(f"  Avg OOS Sharpe: {comparison['oos_sharpe'].mean():.2f}")
    logger.info(f"  Degradation: {(1 - comparison['oos_sharpe'].mean() / comparison['is_sharpe'].mean()):.1%}")

    # Parameter stability
    param_stability = optimizer.get_parameter_stability()

    logger.info(f"\nParameter Stability:")
    logger.info(f"  Fast period - Mean: {param_stability['fast_period'].mean():.1f}, "
                f"Std: {param_stability['fast_period'].std():.1f}")
    logger.info(f"  Slow period - Mean: {param_stability['slow_period'].mean():.1f}, "
                f"Std: {param_stability['slow_period'].std():.1f}")


def example_compare_strategies():
    """Example: Compare multiple strategies."""
    logger.info("\n" + "=" * 60)
    logger.info("Example: Strategy Comparison")
    logger.info("=" * 60)

    data = load_sample_data()

    strategies = {
        'Momentum': MomentumStrategy(fast_period=20, slow_period=50),
        'Mean Reversion': MeanReversionStrategy(signal_method='both'),
        'Multi-Strategy': MultiStrategy([
            MomentumStrategy(fast_period=20, slow_period=50),
            MeanReversionStrategy(signal_method='any'),
        ]),
    }

    results = {}

    for name, strategy in strategies.items():
        result = strategy.run(data)
        metrics = strategy.calculate_performance_metrics(result['strategy_returns'])
        results[name] = metrics

    # Create comparison table
    comparison_df = pd.DataFrame(results).T

    logger.info(f"\nStrategy Comparison:")
    logger.info(f"\n{comparison_df[['total_return', 'sharpe_ratio', 'max_drawdown', 'win_rate']].to_string()}")

    # Identify best strategy
    best_sharpe = comparison_df['sharpe_ratio'].idxmax()
    best_return = comparison_df['total_return'].idxmax()

    logger.info(f"\nBest by Sharpe Ratio: {best_sharpe}")
    logger.info(f"Best by Total Return: {best_return}")


if __name__ == "__main__":
    logger.info("Futures Research Platform - Strategy Optimization Examples")
    logger.info("=" * 60)

    # Run examples
    example_momentum_strategy()
    example_mean_reversion_strategy()
    example_multi_strategy()
    example_parameter_optimization()
    example_walk_forward_optimization()
    example_compare_strategies()

    logger.info("\n" + "=" * 60)
    logger.info("Examples completed successfully!")
    logger.info("=" * 60)
