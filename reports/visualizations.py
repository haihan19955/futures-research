"""Performance visualization tools."""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from typing import Optional, Dict, List
from pathlib import Path

from ..utils import get_logger

logger = get_logger(__name__)


class PerformanceVisualizer:
    """
    Creates performance visualizations for backtest results.

    Generates charts for:
    - Equity curves
    - Drawdown plots
    - Returns distribution
    - Monthly returns heatmap
    - Rolling metrics
    """

    def __init__(
        self,
        figsize: tuple = (12, 8),
        style: str = 'seaborn-v0_8-darkgrid',
    ):
        """
        Initialize visualizer.

        Args:
            figsize: Default figure size
            style: Matplotlib style
        """
        self.figsize = figsize

        # Try to set style, fall back if not available
        try:
            plt.style.use(style)
        except:
            try:
                plt.style.use('seaborn-darkgrid')
            except:
                pass  # Use default style

    def plot_equity_curve(
        self,
        equity: pd.Series,
        benchmark: Optional[pd.Series] = None,
        title: str = "Equity Curve",
        save_path: Optional[Path] = None,
    ) -> plt.Figure:
        """
        Plot equity curve over time.

        Args:
            equity: Equity curve series
            benchmark: Optional benchmark series
            title: Plot title
            save_path: Path to save figure

        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=self.figsize)

        ax.plot(equity.index, equity.values, label='Strategy', linewidth=2)

        if benchmark is not None:
            ax.plot(benchmark.index, benchmark.values,
                   label='Benchmark', linewidth=1.5, alpha=0.7)

        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel('Portfolio Value ($)', fontsize=12)
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)

        # Format dates
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        plt.xticks(rotation=45)

        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved equity curve to {save_path}")

        return fig

    def plot_drawdown(
        self,
        drawdown: pd.Series,
        title: str = "Drawdown",
        save_path: Optional[Path] = None,
    ) -> plt.Figure:
        """
        Plot drawdown over time.

        Args:
            drawdown: Drawdown series (negative values)
            title: Plot title
            save_path: Path to save figure

        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=self.figsize)

        ax.fill_between(drawdown.index, 0, drawdown.values * 100,
                       color='red', alpha=0.3, label='Drawdown')
        ax.plot(drawdown.index, drawdown.values * 100,
               color='red', linewidth=1.5)

        max_dd = drawdown.min() * 100
        ax.axhline(max_dd, color='darkred', linestyle='--',
                  label=f'Max DD: {max_dd:.2f}%')

        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel('Drawdown (%)', fontsize=12)
        ax.legend(loc='lower right')
        ax.grid(True, alpha=0.3)

        # Format dates
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        plt.xticks(rotation=45)

        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved drawdown plot to {save_path}")

        return fig

    def plot_returns_distribution(
        self,
        returns: pd.Series,
        title: str = "Returns Distribution",
        save_path: Optional[Path] = None,
    ) -> plt.Figure:
        """
        Plot returns distribution histogram.

        Args:
            returns: Returns series
            title: Plot title
            save_path: Path to save figure

        Returns:
            Matplotlib figure
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Histogram
        axes[0].hist(returns.dropna() * 100, bins=50,
                    edgecolor='black', alpha=0.7)
        axes[0].axvline(returns.mean() * 100, color='red',
                       linestyle='--', label=f'Mean: {returns.mean()*100:.3f}%')
        axes[0].set_title('Returns Histogram', fontsize=12, fontweight='bold')
        axes[0].set_xlabel('Daily Return (%)', fontsize=10)
        axes[0].set_ylabel('Frequency', fontsize=10)
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Q-Q plot
        from scipy import stats
        stats.probplot(returns.dropna(), dist="norm", plot=axes[1])
        axes[1].set_title('Q-Q Plot', fontsize=12, fontweight='bold')
        axes[1].grid(True, alpha=0.3)

        fig.suptitle(title, fontsize=14, fontweight='bold')
        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved returns distribution to {save_path}")

        return fig

    def plot_monthly_returns(
        self,
        returns: pd.Series,
        title: str = "Monthly Returns Heatmap",
        save_path: Optional[Path] = None,
    ) -> plt.Figure:
        """
        Plot monthly returns as heatmap.

        Args:
            returns: Daily returns series
            title: Plot title
            save_path: Path to save figure

        Returns:
            Matplotlib figure
        """
        # Calculate monthly returns
        monthly_returns = (1 + returns).resample('M').prod() - 1

        # Create pivot table
        monthly_returns_pct = monthly_returns * 100
        pivot = pd.DataFrame({
            'Year': monthly_returns_pct.index.year,
            'Month': monthly_returns_pct.index.month,
            'Return': monthly_returns_pct.values
        }).pivot(index='Month', columns='Year', values='Return')

        # Plot heatmap
        fig, ax = plt.subplots(figsize=(12, 8))

        im = ax.imshow(pivot.values, cmap='RdYlGn', aspect='auto',
                      vmin=-10, vmax=10)

        # Set ticks
        ax.set_xticks(np.arange(len(pivot.columns)))
        ax.set_yticks(np.arange(len(pivot.index)))
        ax.set_xticklabels(pivot.columns)
        ax.set_yticklabels(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                          'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])

        # Add text annotations
        for i in range(len(pivot.index)):
            for j in range(len(pivot.columns)):
                val = pivot.iloc[i, j]
                if not pd.isna(val):
                    text = ax.text(j, i, f'{val:.1f}%',
                                 ha="center", va="center",
                                 color="black" if abs(val) < 5 else "white",
                                 fontsize=9)

        ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
        ax.set_xlabel('Year', fontsize=12)
        ax.set_ylabel('Month', fontsize=12)

        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Return (%)', rotation=270, labelpad=15)

        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved monthly returns heatmap to {save_path}")

        return fig

    def plot_rolling_metrics(
        self,
        returns: pd.Series,
        window: int = 60,
        title: str = "Rolling Performance Metrics",
        save_path: Optional[Path] = None,
    ) -> plt.Figure:
        """
        Plot rolling performance metrics.

        Args:
            returns: Returns series
            window: Rolling window size
            title: Plot title
            save_path: Path to save figure

        Returns:
            Matplotlib figure
        """
        fig, axes = plt.subplots(3, 1, figsize=(12, 10))

        # Rolling return
        rolling_return = returns.rolling(window=window).mean() * 252 * 100
        axes[0].plot(rolling_return.index, rolling_return.values, linewidth=1.5)
        axes[0].axhline(0, color='black', linestyle='--', alpha=0.3)
        axes[0].set_title(f'Rolling {window}-Day Annualized Return',
                         fontsize=11, fontweight='bold')
        axes[0].set_ylabel('Return (%)', fontsize=10)
        axes[0].grid(True, alpha=0.3)

        # Rolling volatility
        rolling_vol = returns.rolling(window=window).std() * np.sqrt(252) * 100
        axes[1].plot(rolling_vol.index, rolling_vol.values,
                    linewidth=1.5, color='orange')
        axes[1].set_title(f'Rolling {window}-Day Volatility',
                         fontsize=11, fontweight='bold')
        axes[1].set_ylabel('Volatility (%)', fontsize=10)
        axes[1].grid(True, alpha=0.3)

        # Rolling Sharpe
        rolling_sharpe = (rolling_return / rolling_vol.replace(0, np.nan))
        axes[2].plot(rolling_sharpe.index, rolling_sharpe.values,
                    linewidth=1.5, color='green')
        axes[2].axhline(0, color='black', linestyle='--', alpha=0.3)
        axes[2].set_title(f'Rolling {window}-Day Sharpe Ratio',
                         fontsize=11, fontweight='bold')
        axes[2].set_xlabel('Date', fontsize=10)
        axes[2].set_ylabel('Sharpe Ratio', fontsize=10)
        axes[2].grid(True, alpha=0.3)

        # Format dates for all subplots
        for ax in axes:
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)

        fig.suptitle(title, fontsize=14, fontweight='bold')
        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved rolling metrics to {save_path}")

        return fig

    def plot_trade_analysis(
        self,
        trades: pd.DataFrame,
        title: str = "Trade Analysis",
        save_path: Optional[Path] = None,
    ) -> plt.Figure:
        """
        Plot trade analysis charts.

        Args:
            trades: Trades DataFrame
            title: Plot title
            save_path: Path to save figure

        Returns:
            Matplotlib figure
        """
        if len(trades) == 0:
            logger.warning("No trades to plot")
            return None

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # Trade P&L
        if 'realized_pnl' in trades.columns:
            pnl = trades['realized_pnl']
            axes[0, 0].bar(range(len(pnl)), pnl.values,
                          color=['green' if x > 0 else 'red' for x in pnl.values],
                          alpha=0.6)
            axes[0, 0].axhline(0, color='black', linestyle='-', linewidth=0.5)
            axes[0, 0].set_title('Trade P&L', fontsize=11, fontweight='bold')
            axes[0, 0].set_xlabel('Trade Number', fontsize=10)
            axes[0, 0].set_ylabel('P&L ($)', fontsize=10)
            axes[0, 0].grid(True, alpha=0.3)

        # Cumulative P&L
        if 'realized_pnl' in trades.columns:
            cumulative_pnl = trades['realized_pnl'].cumsum()
            axes[0, 1].plot(range(len(cumulative_pnl)), cumulative_pnl.values,
                          linewidth=2, color='blue')
            axes[0, 1].fill_between(range(len(cumulative_pnl)), 0, cumulative_pnl.values,
                                   alpha=0.3)
            axes[0, 1].set_title('Cumulative P&L', fontsize=11, fontweight='bold')
            axes[0, 1].set_xlabel('Trade Number', fontsize=10)
            axes[0, 1].set_ylabel('Cumulative P&L ($)', fontsize=10)
            axes[0, 1].grid(True, alpha=0.3)

        # Trade size distribution
        if 'quantity' in trades.columns:
            axes[1, 0].hist(trades['quantity'].abs(), bins=20,
                          edgecolor='black', alpha=0.7)
            axes[1, 0].set_title('Trade Size Distribution',
                               fontsize=11, fontweight='bold')
            axes[1, 0].set_xlabel('Position Size (Contracts)', fontsize=10)
            axes[1, 0].set_ylabel('Frequency', fontsize=10)
            axes[1, 0].grid(True, alpha=0.3)

        # Holding period
        if 'holding_period' in trades.columns:
            axes[1, 1].hist(trades['holding_period'].dropna(), bins=20,
                          edgecolor='black', alpha=0.7, color='purple')
            axes[1, 1].set_title('Holding Period Distribution',
                               fontsize=11, fontweight='bold')
            axes[1, 1].set_xlabel('Days', fontsize=10)
            axes[1, 1].set_ylabel('Frequency', fontsize=10)
            axes[1, 1].grid(True, alpha=0.3)

        fig.suptitle(title, fontsize=14, fontweight='bold')
        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved trade analysis to {save_path}")

        return fig

    def create_performance_dashboard(
        self,
        equity: pd.Series,
        drawdown: pd.Series,
        returns: pd.Series,
        trades: Optional[pd.DataFrame] = None,
        save_path: Optional[Path] = None,
    ) -> plt.Figure:
        """
        Create comprehensive performance dashboard.

        Args:
            equity: Equity curve
            drawdown: Drawdown series
            returns: Returns series
            trades: Trades DataFrame (optional)
            save_path: Path to save figure

        Returns:
            Matplotlib figure
        """
        fig = plt.figure(figsize=(16, 12))
        gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)

        # Equity curve
        ax1 = fig.add_subplot(gs[0, :])
        ax1.plot(equity.index, equity.values, linewidth=2, color='blue')
        ax1.set_title('Equity Curve', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Portfolio Value ($)', fontsize=10)
        ax1.grid(True, alpha=0.3)
        ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))

        # Drawdown
        ax2 = fig.add_subplot(gs[1, :])
        ax2.fill_between(drawdown.index, 0, drawdown.values * 100,
                        color='red', alpha=0.3)
        ax2.plot(drawdown.index, drawdown.values * 100,
                color='red', linewidth=1.5)
        ax2.set_title('Drawdown', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Drawdown (%)', fontsize=10)
        ax2.grid(True, alpha=0.3)
        ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))

        # Returns distribution
        ax3 = fig.add_subplot(gs[2, 0])
        ax3.hist(returns.dropna() * 100, bins=40, edgecolor='black', alpha=0.7)
        ax3.axvline(returns.mean() * 100, color='red', linestyle='--',
                   label=f'Mean: {returns.mean()*100:.3f}%')
        ax3.set_title('Returns Distribution', fontsize=12, fontweight='bold')
        ax3.set_xlabel('Daily Return (%)', fontsize=10)
        ax3.set_ylabel('Frequency', fontsize=10)
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        # Monthly returns
        ax4 = fig.add_subplot(gs[2, 1])
        monthly_returns = (1 + returns).resample('M').prod() - 1
        colors = ['green' if x > 0 else 'red' for x in monthly_returns.values]
        ax4.bar(range(len(monthly_returns)), monthly_returns.values * 100,
               color=colors, alpha=0.6)
        ax4.axhline(0, color='black', linestyle='-', linewidth=0.5)
        ax4.set_title('Monthly Returns', fontsize=12, fontweight='bold')
        ax4.set_xlabel('Month', fontsize=10)
        ax4.set_ylabel('Return (%)', fontsize=10)
        ax4.grid(True, alpha=0.3)

        plt.suptitle('Performance Dashboard', fontsize=16, fontweight='bold', y=0.995)

        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved performance dashboard to {save_path}")

        return fig
