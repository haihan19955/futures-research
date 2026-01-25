"""Backtesting engine implementation."""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from datetime import datetime

from ..strategies.base_strategy import BaseStrategy
from ..utils import get_logger

logger = get_logger(__name__)


@dataclass
class BacktestResult:
    """Results from a backtest run."""

    equity_curve: pd.Series
    positions: pd.DataFrame
    trades: pd.DataFrame
    performance_metrics: Dict[str, Any]
    daily_returns: pd.Series
    drawdown_series: pd.Series

    # Portfolio level data
    portfolio_value: pd.Series = field(default=None)
    cash_series: pd.Series = field(default=None)

    # Additional metadata
    start_date: datetime = field(default=None)
    end_date: datetime = field(default=None)
    initial_capital: float = field(default=100000.0)

    def summary(self) -> str:
        """Generate summary string of backtest results."""
        metrics = self.performance_metrics

        summary_lines = [
            "=" * 60,
            "BACKTEST SUMMARY",
            "=" * 60,
            f"Period: {self.start_date} to {self.end_date}",
            f"Initial Capital: ${self.initial_capital:,.2f}",
            f"Final Value: ${self.equity_curve.iloc[-1]:,.2f}",
            "",
            "Performance Metrics:",
            f"  Total Return: {metrics['total_return']:.2%}",
            f"  Annualized Return: {metrics['annualized_return']:.2%}",
            f"  Annualized Volatility: {metrics['annualized_volatility']:.2%}",
            f"  Sharpe Ratio: {metrics['sharpe_ratio']:.2f}",
            f"  Sortino Ratio: {metrics['sortino_ratio']:.2f}",
            f"  Max Drawdown: {metrics['max_drawdown']:.2%}",
            f"  Calmar Ratio: {metrics['calmar_ratio']:.2f}",
            "",
            "Trading Statistics:",
            f"  Number of Trades: {metrics['num_trades']}",
            f"  Win Rate: {metrics['win_rate']:.1%}",
            f"  Profit Factor: {metrics['profit_factor']:.2f}",
            f"  Average Win: {metrics.get('avg_win', 0):.2%}",
            f"  Average Loss: {metrics.get('avg_loss', 0):.2%}",
            "=" * 60,
        ]

        return "\n".join(summary_lines)


class Backtester:
    """
    Backtesting engine for strategy evaluation.

    Supports:
    - Single and multi-instrument backtesting
    - Transaction costs and slippage
    - Position sizing and risk management
    - Detailed trade analysis
    """

    def __init__(
        self,
        initial_capital: float = 100000.0,
        commission_rate: float = 0.0001,  # 1 basis point
        slippage_rate: float = 0.0001,    # 1 basis point
        position_size_method: str = 'fixed',  # 'fixed', 'percent', 'volatility'
        position_size_value: float = 1.0,
        max_leverage: float = 1.0,
        margin_requirement: float = 0.1,  # 10% margin for futures
    ):
        """
        Initialize backtester.

        Args:
            initial_capital: Starting capital
            commission_rate: Commission as fraction of trade value
            slippage_rate: Slippage as fraction of price
            position_size_method: How to size positions
            position_size_value: Value for position sizing
            max_leverage: Maximum allowed leverage
            margin_requirement: Margin requirement for futures (0.1 = 10%)
        """
        self.initial_capital = initial_capital
        self.commission_rate = commission_rate
        self.slippage_rate = slippage_rate
        self.position_size_method = position_size_method
        self.position_size_value = position_size_value
        self.max_leverage = max_leverage
        self.margin_requirement = margin_requirement

    def run(
        self,
        strategy: BaseStrategy,
        data: pd.DataFrame,
        contract_multiplier: float = 1.0,
        verbose: bool = True,
    ) -> BacktestResult:
        """
        Run backtest on strategy.

        Args:
            strategy: Strategy instance to backtest
            data: Market data DataFrame
            contract_multiplier: Futures contract multiplier
            verbose: Print progress messages

        Returns:
            BacktestResult with detailed results
        """
        if verbose:
            logger.info(f"Running backtest for {strategy.name}")
            logger.info(f"  Data: {len(data)} bars from {data.index[0]} to {data.index[-1]}")
            logger.info(f"  Initial capital: ${self.initial_capital:,.2f}")

        # Generate strategy signals
        signals = strategy.generate_signals(data)

        # Initialize tracking arrays
        positions = pd.Series(0.0, index=data.index)
        cash = pd.Series(self.initial_capital, index=data.index)
        portfolio_value = pd.Series(self.initial_capital, index=data.index)

        trades_list = []
        current_position = 0.0
        current_cash = self.initial_capital

        # Simulate trading day by day
        for i in range(1, len(data)):
            date = data.index[i]
            price = data['close'].iloc[i]
            signal = signals.iloc[i]

            # Calculate target position
            target_position = self._calculate_position_size(
                signal=signal,
                price=price,
                cash=current_cash,
                current_position=current_position,
                contract_multiplier=contract_multiplier,
            )

            # Execute trade if position changes
            if target_position != current_position:
                trade_size = target_position - current_position

                # Calculate costs
                trade_value = abs(trade_size) * price * contract_multiplier
                commission = trade_value * self.commission_rate
                slippage = trade_value * self.slippage_rate
                total_cost = commission + slippage

                # Update cash (negative for long, positive for short)
                # For futures, we only need margin
                margin_required = abs(trade_value) * self.margin_requirement

                # Check if we have enough cash for margin
                if current_cash >= margin_required:
                    # Execute trade
                    current_cash -= total_cost

                    # Record trade
                    if trade_size != 0:
                        trades_list.append({
                            'date': date,
                            'price': price,
                            'size': trade_size,
                            'value': trade_value,
                            'commission': commission,
                            'slippage': slippage,
                            'position_after': target_position,
                        })

                    current_position = target_position
                else:
                    if verbose:
                        logger.warning(f"Insufficient margin at {date}: need ${margin_required:,.2f}, have ${current_cash:,.2f}")

            # Mark-to-market
            position_value = current_position * price * contract_multiplier
            current_portfolio_value = current_cash + position_value

            # Store state
            positions.iloc[i] = current_position
            cash.iloc[i] = current_cash
            portfolio_value.iloc[i] = current_portfolio_value

            # Update P&L from position changes
            if i > 0:
                price_change = data['close'].iloc[i] - data['close'].iloc[i-1]
                pnl = positions.iloc[i-1] * price_change * contract_multiplier
                current_cash += pnl

        # Create positions DataFrame
        positions_df = pd.DataFrame({
            'position': positions,
            'price': data['close'],
            'position_value': positions * data['close'] * contract_multiplier,
            'cash': cash,
            'portfolio_value': portfolio_value,
        })

        # Create trades DataFrame
        trades_df = pd.DataFrame(trades_list)
        if len(trades_df) > 0:
            trades_df = trades_df.set_index('date')

        # Calculate returns
        returns = portfolio_value.pct_change().fillna(0)

        # Calculate drawdown
        cumulative_max = portfolio_value.expanding().max()
        drawdown = (portfolio_value - cumulative_max) / cumulative_max

        # Calculate performance metrics
        metrics = self._calculate_metrics(
            returns=returns,
            trades=trades_df,
            portfolio_value=portfolio_value,
        )

        if verbose:
            logger.info(f"Backtest complete:")
            logger.info(f"  Total Return: {metrics['total_return']:.2%}")
            logger.info(f"  Sharpe Ratio: {metrics['sharpe_ratio']:.2f}")
            logger.info(f"  Max Drawdown: {metrics['max_drawdown']:.2%}")
            logger.info(f"  Number of Trades: {metrics['num_trades']}")

        return BacktestResult(
            equity_curve=portfolio_value,
            positions=positions_df,
            trades=trades_df,
            performance_metrics=metrics,
            daily_returns=returns,
            drawdown_series=drawdown,
            portfolio_value=portfolio_value,
            cash_series=cash,
            start_date=data.index[0],
            end_date=data.index[-1],
            initial_capital=self.initial_capital,
        )

    def _calculate_position_size(
        self,
        signal: float,
        price: float,
        cash: float,
        current_position: float,
        contract_multiplier: float,
    ) -> float:
        """Calculate position size based on signal and sizing method."""
        if signal == 0:
            return 0.0

        if self.position_size_method == 'fixed':
            # Fixed number of contracts
            target = signal * self.position_size_value

        elif self.position_size_method == 'percent':
            # Percentage of portfolio value
            portfolio_value = cash + (current_position * price * contract_multiplier)
            target_value = portfolio_value * self.position_size_value
            target = np.sign(signal) * (target_value / (price * contract_multiplier))

        elif self.position_size_method == 'volatility':
            # Volatility-based sizing (to be implemented with risk manager)
            target = signal * self.position_size_value

        else:
            raise ValueError(f"Unknown position_size_method: {self.position_size_method}")

        return target

    def _calculate_metrics(
        self,
        returns: pd.Series,
        trades: pd.DataFrame,
        portfolio_value: pd.Series,
    ) -> Dict[str, Any]:
        """Calculate comprehensive performance metrics."""
        # Total return
        total_return = (portfolio_value.iloc[-1] - portfolio_value.iloc[0]) / portfolio_value.iloc[0]

        # Annualized metrics
        years = len(returns) / 252  # Assuming daily data
        annualized_return = (1 + total_return) ** (1 / years) - 1
        annualized_volatility = returns.std() * np.sqrt(252)

        # Risk-adjusted metrics
        risk_free_rate = 0.02  # 2% annual risk-free rate
        sharpe_ratio = (annualized_return - risk_free_rate) / annualized_volatility if annualized_volatility > 0 else 0

        # Sortino ratio (downside deviation)
        downside_returns = returns[returns < 0]
        downside_deviation = downside_returns.std() * np.sqrt(252)
        sortino_ratio = (annualized_return - risk_free_rate) / downside_deviation if downside_deviation > 0 else 0

        # Drawdown metrics
        cumulative_max = portfolio_value.expanding().max()
        drawdown = (portfolio_value - cumulative_max) / cumulative_max
        max_drawdown = drawdown.min()

        # Calmar ratio
        calmar_ratio = annualized_return / abs(max_drawdown) if max_drawdown != 0 else 0

        # Trade analysis
        num_trades = len(trades)

        if num_trades > 0:
            # Calculate trade P&L
            trade_pnl = []
            for i in range(len(trades)):
                if i < len(trades) - 1:
                    # Find exit price (next trade or end)
                    entry_price = trades.iloc[i]['price']
                    entry_size = trades.iloc[i]['size']
                    exit_price = trades.iloc[i + 1]['price']

                    pnl = entry_size * (exit_price - entry_price)
                    trade_pnl.append(pnl)

            if len(trade_pnl) > 0:
                wins = [p for p in trade_pnl if p > 0]
                losses = [p for p in trade_pnl if p < 0]

                win_rate = len(wins) / len(trade_pnl) if len(trade_pnl) > 0 else 0
                avg_win = np.mean(wins) if wins else 0
                avg_loss = np.mean(losses) if losses else 0
                profit_factor = abs(sum(wins) / sum(losses)) if losses and sum(losses) != 0 else 0
            else:
                win_rate = 0
                avg_win = 0
                avg_loss = 0
                profit_factor = 0
        else:
            win_rate = 0
            avg_win = 0
            avg_loss = 0
            profit_factor = 0

        return {
            'total_return': total_return,
            'annualized_return': annualized_return,
            'annualized_volatility': annualized_volatility,
            'sharpe_ratio': sharpe_ratio,
            'sortino_ratio': sortino_ratio,
            'max_drawdown': max_drawdown,
            'calmar_ratio': calmar_ratio,
            'num_trades': num_trades,
            'win_rate': win_rate,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'profit_factor': profit_factor,
        }
