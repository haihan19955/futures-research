"""Parameter optimization and walk-forward analysis."""
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Callable, Tuple
from itertools import product
from datetime import datetime, timedelta

from .base_strategy import BaseStrategy
from ..utils import get_logger

logger = get_logger(__name__)


class ParameterOptimizer:
    """
    Optimize strategy parameters using grid search or other methods.
    """

    def __init__(
        self,
        strategy_class: type,
        param_grid: Dict[str, List[Any]],
        metric: str = 'sharpe_ratio',
        n_jobs: int = 1,
    ):
        """
        Initialize parameter optimizer.

        Args:
            strategy_class: Strategy class to optimize
            param_grid: Dictionary of {param_name: [values_to_try]}
            metric: Metric to optimize ('sharpe_ratio', 'total_return', 'calmar_ratio')
            n_jobs: Number of parallel jobs (not implemented yet)
        """
        self.strategy_class = strategy_class
        self.param_grid = param_grid
        self.metric = metric
        self.n_jobs = n_jobs
        self.results = []

    def optimize(
        self,
        data: pd.DataFrame,
        verbose: bool = True,
    ) -> Dict[str, Any]:
        """
        Run parameter optimization.

        Args:
            data: DataFrame with market data
            verbose: Whether to print progress

        Returns:
            Dictionary with best parameters and results
        """
        logger.info(f"Starting parameter optimization for {self.strategy_class.__name__}")

        # Generate all parameter combinations
        param_names = list(self.param_grid.keys())
        param_values = list(self.param_grid.values())
        combinations = list(product(*param_values))

        total_combos = len(combinations)
        logger.info(f"Testing {total_combos} parameter combinations")

        # Test each combination
        for i, combo in enumerate(combinations):
            params = dict(zip(param_names, combo))

            try:
                # Create strategy with these parameters
                strategy = self.strategy_class(**params)

                # Run strategy
                result = strategy.run(data)

                # Calculate performance
                metrics = strategy.calculate_performance_metrics(result['strategy_returns'])

                # Store results
                self.results.append({
                    'parameters': params,
                    'metrics': metrics,
                    'metric_value': metrics.get(self.metric, -np.inf),
                })

                if verbose and (i + 1) % 10 == 0:
                    logger.info(f"Progress: {i + 1}/{total_combos}")

            except Exception as e:
                logger.warning(f"Error with params {params}: {e}")
                continue

        # Find best parameters
        if not self.results:
            raise ValueError("No valid results obtained")

        best_result = max(self.results, key=lambda x: x['metric_value'])

        logger.info(f"Best {self.metric}: {best_result['metric_value']:.4f}")
        logger.info(f"Best parameters: {best_result['parameters']}")

        return {
            'best_parameters': best_result['parameters'],
            'best_metrics': best_result['metrics'],
            'all_results': self.results,
        }

    def get_results_dataframe(self) -> pd.DataFrame:
        """
        Get optimization results as DataFrame.

        Returns:
            DataFrame with parameters and metrics
        """
        if not self.results:
            return pd.DataFrame()

        rows = []
        for result in self.results:
            row = result['parameters'].copy()
            row.update(result['metrics'])
            rows.append(row)

        return pd.DataFrame(rows)

    def plot_heatmap(
        self,
        param1: str,
        param2: str,
    ) -> None:
        """
        Plot 2D heatmap of results.

        Args:
            param1: First parameter name
            param2: Second parameter name
        """
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns

            df = self.get_results_dataframe()

            # Pivot for heatmap
            pivot = df.pivot_table(
                values=self.metric,
                index=param1,
                columns=param2,
                aggfunc='mean'
            )

            plt.figure(figsize=(10, 8))
            sns.heatmap(pivot, annot=True, fmt='.3f', cmap='RdYlGn')
            plt.title(f'{self.metric} by {param1} and {param2}')
            plt.tight_layout()
            plt.show()

        except ImportError:
            logger.warning("matplotlib/seaborn not available for plotting")


class WalkForwardOptimizer:
    """
    Walk-forward optimization for strategy validation.

    Simulates real-time parameter optimization and out-of-sample testing.
    """

    def __init__(
        self,
        strategy_class: type,
        param_grid: Dict[str, List[Any]],
        train_period: int = 252,  # Trading days
        test_period: int = 63,
        anchored: bool = False,
        metric: str = 'sharpe_ratio',
    ):
        """
        Initialize walk-forward optimizer.

        Args:
            strategy_class: Strategy class to optimize
            param_grid: Parameter grid for optimization
            train_period: Training period length (days)
            test_period: Test period length (days)
            anchored: Whether to use anchored walk-forward (expanding window)
            metric: Metric to optimize
        """
        self.strategy_class = strategy_class
        self.param_grid = param_grid
        self.train_period = train_period
        self.test_period = test_period
        self.anchored = anchored
        self.metric = metric
        self.walk_forward_results = []

    def run(
        self,
        data: pd.DataFrame,
        verbose: bool = True,
    ) -> Dict[str, Any]:
        """
        Run walk-forward optimization.

        Args:
            data: DataFrame with market data
            verbose: Whether to print progress

        Returns:
            Dictionary with walk-forward results
        """
        logger.info("Starting walk-forward optimization")
        logger.info(f"Train period: {self.train_period}, Test period: {self.test_period}")
        logger.info(f"Anchored: {self.anchored}")

        # Initialize
        start_idx = self.train_period
        oos_results = []

        while start_idx + self.test_period <= len(data):
            # Define train and test windows
            if self.anchored:
                train_start = 0
            else:
                train_start = start_idx - self.train_period

            train_end = start_idx
            test_start = start_idx
            test_end = start_idx + self.test_period

            train_data = data.iloc[train_start:train_end]
            test_data = data.iloc[test_start:test_end]

            if verbose:
                logger.info(f"\nWalk-forward iteration:")
                logger.info(f"  Train: {train_data.index[0]} to {train_data.index[-1]}")
                logger.info(f"  Test:  {test_data.index[0]} to {test_data.index[-1]}")

            # Optimize on training data
            optimizer = ParameterOptimizer(
                strategy_class=self.strategy_class,
                param_grid=self.param_grid,
                metric=self.metric,
            )

            try:
                opt_result = optimizer.optimize(train_data, verbose=False)
                best_params = opt_result['best_parameters']

                # Test on out-of-sample data
                strategy = self.strategy_class(**best_params)
                test_result = strategy.run(test_data)
                test_metrics = strategy.calculate_performance_metrics(
                    test_result['strategy_returns']
                )

                # Store results
                self.walk_forward_results.append({
                    'train_start': train_data.index[0],
                    'train_end': train_data.index[-1],
                    'test_start': test_data.index[0],
                    'test_end': test_data.index[-1],
                    'best_params': best_params,
                    'train_metrics': opt_result['best_metrics'],
                    'test_metrics': test_metrics,
                })

                oos_results.append(test_result['strategy_returns'])

                if verbose:
                    logger.info(f"  OOS {self.metric}: {test_metrics.get(self.metric, 0):.4f}")

            except Exception as e:
                logger.error(f"Error in walk-forward iteration: {e}")
                continue

            # Move to next window
            start_idx += self.test_period

        # Combine all OOS results
        combined_oos = pd.concat(oos_results)

        # Calculate overall OOS performance
        strategy_temp = self.strategy_class()
        overall_metrics = strategy_temp.calculate_performance_metrics(combined_oos)

        logger.info(f"\n{'='*60}")
        logger.info("Walk-Forward Summary")
        logger.info(f"{'='*60}")
        logger.info(f"Number of iterations: {len(self.walk_forward_results)}")
        logger.info(f"Overall OOS {self.metric}: {overall_metrics.get(self.metric, 0):.4f}")
        logger.info(f"Overall OOS Sharpe: {overall_metrics.get('sharpe_ratio', 0):.4f}")
        logger.info(f"Overall OOS Total Return: {overall_metrics.get('total_return', 0):.2%}")

        return {
            'walk_forward_results': self.walk_forward_results,
            'oos_returns': combined_oos,
            'overall_oos_metrics': overall_metrics,
        }

    def get_parameter_stability(self) -> pd.DataFrame:
        """
        Analyze parameter stability across walk-forward iterations.

        Returns:
            DataFrame with parameter values over time
        """
        if not self.walk_forward_results:
            return pd.DataFrame()

        rows = []
        for result in self.walk_forward_results:
            row = {
                'test_start': result['test_start'],
                **result['best_params'],
            }
            rows.append(row)

        return pd.DataFrame(rows)

    def get_performance_comparison(self) -> pd.DataFrame:
        """
        Compare in-sample vs out-of-sample performance.

        Returns:
            DataFrame with IS/OOS metrics comparison
        """
        if not self.walk_forward_results:
            return pd.DataFrame()

        rows = []
        for result in self.walk_forward_results:
            rows.append({
                'test_period': result['test_start'],
                'is_sharpe': result['train_metrics'].get('sharpe_ratio', 0),
                'oos_sharpe': result['test_metrics'].get('sharpe_ratio', 0),
                'is_return': result['train_metrics'].get('total_return', 0),
                'oos_return': result['test_metrics'].get('total_return', 0),
            })

        return pd.DataFrame(rows)

    def plot_walk_forward_results(self) -> None:
        """Plot walk-forward results."""
        try:
            import matplotlib.pyplot as plt

            df = self.get_performance_comparison()

            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

            # Sharpe ratios
            ax1.plot(df['test_period'], df['is_sharpe'], label='In-Sample', marker='o')
            ax1.plot(df['test_period'], df['oos_sharpe'], label='Out-of-Sample', marker='s')
            ax1.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
            ax1.set_ylabel('Sharpe Ratio')
            ax1.set_title('Walk-Forward Sharpe Ratio')
            ax1.legend()
            ax1.grid(True, alpha=0.3)

            # Returns
            ax2.plot(df['test_period'], df['is_return'], label='In-Sample', marker='o')
            ax2.plot(df['test_period'], df['oos_return'], label='Out-of-Sample', marker='s')
            ax2.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
            ax2.set_ylabel('Return')
            ax2.set_xlabel('Test Period Start')
            ax2.set_title('Walk-Forward Returns')
            ax2.legend()
            ax2.grid(True, alpha=0.3)

            plt.tight_layout()
            plt.show()

        except ImportError:
            logger.warning("matplotlib not available for plotting")
