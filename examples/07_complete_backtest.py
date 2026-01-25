"""
Example 07: Complete Backtesting Pipeline

Demonstrates the full backtesting pipeline integrating:
- Strategy execution
- Portfolio management
- Risk management
- Order execution
- Performance reporting
"""
from datetime import datetime
import pandas as pd
import numpy as np

from data.loaders.csv_loader import CSVDataLoader
from strategies import MomentumStrategy, MeanReversionStrategy
from backtest import Backtester
from portfolio import Portfolio, Rebalancer
from risk import RiskManager, PositionSizer
from execution import Executor, SlippageModel
from config.settings import settings
from utils import setup_logging, get_logger

# Setup logging
setup_logging(log_level="INFO", log_dir=settings.log_dir)
logger = get_logger(__name__)


def load_sample_data():
    """Load sample data for backtesting."""
    data_dir = settings.project_root / "examples" / "data"
    loader = CSVDataLoader(data_directory=str(data_dir))

    data = loader.load_data(
        symbol='ES',
        start_date=datetime(2023, 1, 1),
        end_date=datetime(2023, 12, 31),
    )

    return data


def example_basic_backtest():
    """Example: Basic backtest with strategy."""
    logger.info("=" * 60)
    logger.info("Example: Basic Backtest")
    logger.info("=" * 60)

    data = load_sample_data()

    # Create strategy
    strategy = MomentumStrategy(fast_period=20, slow_period=50)

    # Create backtester
    backtester = Backtester(
        initial_capital=100000.0,
        commission_rate=0.0002,  # 2 basis points
        slippage_rate=0.0001,    # 1 basis point
        position_size_method='fixed',
        position_size_value=2.0,
    )

    # Run backtest
    result = backtester.run(
        strategy=strategy,
        data=data,
        contract_multiplier=50.0,  # ES multiplier
        verbose=True,
    )

    # Print summary
    logger.info("\n" + result.summary())

    # Detailed analysis
    logger.info("\nTrade Analysis:")
    if len(result.trades) > 0:
        logger.info(f"  Total Trades: {len(result.trades)}")
        logger.info(f"  Total Commission: ${result.trades['commission'].sum():,.2f}")
        logger.info(f"  Total Slippage: ${result.trades['slippage'].sum():,.2f}")

    return result


def example_portfolio_backtest():
    """Example: Multi-instrument portfolio backtest."""
    logger.info("\n" + "=" * 60)
    logger.info("Example: Portfolio Backtest")
    logger.info("=" * 60)

    # For demo, use same data for multiple instruments
    # In practice, load different instruments
    data = load_sample_data()

    # Create portfolio
    portfolio = Portfolio(
        initial_capital=200000.0,
        name="Multi-Strategy Portfolio"
    )

    # Create strategies for different instruments
    momentum_strategy = MomentumStrategy(fast_period=20, slow_period=50)
    mean_rev_strategy = MeanReversionStrategy(signal_method='both')

    # Simulate portfolio trading
    logger.info("\nSimulating portfolio trading...")

    # Track portfolio over time
    for i in range(50, len(data), 5):  # Rebalance every 5 days
        current_date = data.index[i]
        current_data = data.iloc[:i]

        # Generate signals
        mom_signal = momentum_strategy.generate_signals(current_data).iloc[-1]
        mr_signal = mean_rev_strategy.generate_signals(current_data).iloc[-1]

        # Current prices
        es_price = data['close'].iloc[i]
        nq_price = es_price * 3.2  # Approximate NQ/ES ratio

        # Update portfolio positions
        portfolio.update_prices({
            'ES': es_price,
            'NQ': nq_price,
        })

        # Execute based on signals
        if abs(mom_signal) > 0.5:
            portfolio.add_position(
                symbol='ES',
                quantity=mom_signal * 2,
                price=es_price,
                date=current_date,
                contract_multiplier=50.0,
            )

        if abs(mr_signal) > 0.5:
            portfolio.add_position(
                symbol='NQ',
                quantity=mr_signal * 1,
                price=nq_price,
                date=current_date,
                contract_multiplier=20.0,
            )

        # Record snapshot
        portfolio.record_snapshot(current_date)

    # Portfolio summary
    logger.info("\n" + portfolio.get_summary())

    # Performance history
    history = portfolio.get_history_df()
    if len(history) > 0:
        total_return = (history['total_value'].iloc[-1] - portfolio.initial_capital) / portfolio.initial_capital
        logger.info(f"\nPortfolio Performance:")
        logger.info(f"  Total Return: {total_return:.2%}")
        logger.info(f"  Final Value: ${history['total_value'].iloc[-1]:,.2f}")


def example_risk_managed_backtest():
    """Example: Backtest with risk management."""
    logger.info("\n" + "=" * 60)
    logger.info("Example: Risk-Managed Backtest")
    logger.info("=" * 60)

    data = load_sample_data()

    # Create strategy
    strategy = MomentumStrategy(fast_period=20, slow_period=50)

    # Create risk manager
    risk_manager = RiskManager(
        max_position_size=5.0,
        max_portfolio_leverage=1.5,
        max_drawdown=0.15,  # 15% max drawdown
        drawdown_scaling=True,
        volatility_scaling=True,
    )

    # Create position sizer
    position_sizer = PositionSizer(
        method='volatility_target',
        target_volatility=0.15,
        lookback_period=20,
    )

    logger.info("\nRunning risk-managed backtest...")

    # Initialize
    capital = 100000.0
    position = 0.0
    cash = capital
    portfolio_values = []

    # Simulate trading with risk management
    signals = strategy.generate_signals(data)

    for i in range(50, len(data)):
        current_price = data['close'].iloc[i]
        signal = signals.iloc[i]

        # Update portfolio value
        portfolio_value = cash + position * current_price * 50.0

        # Update drawdown
        current_dd = risk_manager.update_drawdown(portfolio_value)

        # Check if should halt trading
        should_halt, reason = risk_manager.should_halt_trading()
        if should_halt:
            logger.warning(f"Trading halted: {reason}")
            break

        # Calculate position size with risk management
        if signal != 0:
            # Calculate base position size
            proposed_size = position_sizer.calculate_size(
                signal=signal,
                capital=portfolio_value,
                price=current_price,
                data=data.iloc[:i],
                contract_multiplier=50.0,
            )

            # Calculate volatility for scaling
            returns = data['close'].pct_change().dropna()
            recent_vol = returns.iloc[i-20:i].std() * np.sqrt(252)

            # Adjust for risk
            adjusted_size = risk_manager.adjust_position_for_risk(
                proposed_size=proposed_size,
                current_volatility=recent_vol,
                target_volatility=0.15,
            )

            # Check position limits
            is_valid, final_size = risk_manager.check_position_limit(
                symbol='ES',
                proposed_size=adjusted_size,
                current_positions={'ES': position},
            )

            # Execute trade if position changes
            if abs(final_size - position) > 0.1:
                trade_size = final_size - position
                trade_cost = abs(trade_size) * current_price * 50.0

                # Update cash and position
                cash -= trade_cost * 0.0003  # Costs
                position = final_size

        # Mark to market
        portfolio_value = cash + position * current_price * 50.0
        portfolio_values.append({
            'date': data.index[i],
            'portfolio_value': portfolio_value,
            'position': position,
            'drawdown': current_dd,
        })

    # Calculate performance
    pf_df = pd.DataFrame(portfolio_values).set_index('date')

    final_value = pf_df['portfolio_value'].iloc[-1]
    total_return = (final_value - capital) / capital
    max_dd = pf_df['drawdown'].min()

    logger.info(f"\nRisk-Managed Performance:")
    logger.info(f"  Initial Capital: ${capital:,.2f}")
    logger.info(f"  Final Value: ${final_value:,.2f}")
    logger.info(f"  Total Return: {total_return:.2%}")
    logger.info(f"  Max Drawdown: {max_dd:.2%}")
    logger.info(f"  Drawdown Limit: {risk_manager.max_drawdown:.2%}")


def example_execution_costs():
    """Example: Analyze execution costs."""
    logger.info("\n" + "=" * 60)
    logger.info("Example: Execution Cost Analysis")
    logger.info("=" * 60)

    data = load_sample_data()

    # Create slippage model
    slippage_model = SlippageModel(
        fixed_slippage=0.0001,
        spread_slippage=True,
        spread_bps=1.0,
    )

    # Create executor
    executor = Executor(
        commission_rate=0.0002,
        commission_per_contract=2.0,
        slippage_model=slippage_model,
    )

    logger.info("\nSimulating trade execution...")

    # Simulate some trades
    strategy = MomentumStrategy(fast_period=20, slow_period=50)
    signals = strategy.generate_signals(data)

    current_position = 0.0

    for i in range(50, len(data), 10):  # Trade every 10 days
        signal = signals.iloc[i]
        target_position = signal * 5.0  # Up to 5 contracts

        if abs(target_position - current_position) > 0.1:
            fill = executor.execute_target_position(
                symbol='ES',
                target_quantity=target_position,
                current_quantity=current_position,
                current_price=data['close'].iloc[i],
                timestamp=data.index[i],
                contract_multiplier=50.0,
            )

            if fill:
                current_position = target_position

    # Analyze costs
    costs = executor.get_total_costs()

    logger.info(f"\nExecution Cost Summary:")
    logger.info(f"  Number of Fills: {costs['num_fills']}")
    logger.info(f"  Total Commission: ${costs['total_commission']:,.2f}")
    logger.info(f"  Total Slippage: ${costs['total_slippage']:,.2f}")
    logger.info(f"  Total Costs: ${costs['total_costs']:,.2f}")

    if costs['num_fills'] > 0:
        avg_cost_per_trade = costs['total_costs'] / costs['num_fills']
        logger.info(f"  Avg Cost per Trade: ${avg_cost_per_trade:,.2f}")

    # Get fills DataFrame
    fills_df = executor.get_fills_df()
    if len(fills_df) > 0:
        logger.info(f"\nSample Fills:")
        logger.info(fills_df.head().to_string())


def example_rebalancing():
    """Example: Portfolio rebalancing strategies."""
    logger.info("\n" + "=" * 60)
    logger.info("Example: Portfolio Rebalancing")
    logger.info("=" * 60)

    data = load_sample_data()

    # Test different rebalancing methods
    methods = ['equal_weight', 'inverse_volatility', 'risk_parity']

    for method in methods:
        logger.info(f"\n{method.upper()} Rebalancing:")

        rebalancer = Rebalancer(method=method, lookback_period=40)

        # Create sample multi-instrument data
        data_dict = {
            'ES': data,
            'NQ': data.copy(),  # In practice, use actual NQ data
        }

        # Calculate target weights
        weights = rebalancer.calculate_weights(data_dict)

        logger.info(f"  Target Weights:")
        for symbol, weight in weights.items():
            logger.info(f"    {symbol}: {weight:.2%}")

        # Calculate rebalance trades
        current_positions = {'ES': 5.0, 'NQ': 3.0}
        current_prices = {'ES': 4500.0, 'NQ': 15000.0}
        contract_multipliers = {'ES': 50.0, 'NQ': 20.0}

        portfolio_value = 250000.0

        trades = rebalancer.calculate_rebalance_trades(
            current_positions=current_positions,
            target_weights=weights,
            portfolio_value=portfolio_value,
            prices=current_prices,
            contract_multipliers=contract_multipliers,
        )

        logger.info(f"  Rebalance Trades:")
        for symbol, quantity in trades.items():
            logger.info(f"    {symbol}: {quantity:+.2f} contracts")


if __name__ == "__main__":
    logger.info("Futures Research Platform - Complete Backtest Examples")
    logger.info("=" * 60)

    # Run examples
    example_basic_backtest()
    example_portfolio_backtest()
    example_risk_managed_backtest()
    example_execution_costs()
    example_rebalancing()

    logger.info("\n" + "=" * 60)
    logger.info("All examples completed successfully!")
    logger.info("=" * 60)
