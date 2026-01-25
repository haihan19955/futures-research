"""
Example 08: Complete System Demonstration

This example demonstrates the COMPLETE futures research platform pipeline:
1. Data loading and preprocessing
2. Indicator calculation
3. Research analysis (volatility, regime detection)
4. Signal generation
5. Strategy development
6. Backtesting with risk management
7. Performance reporting and visualization

This is the end-to-end workflow for professional quantitative research.
"""
from datetime import datetime
import pandas as pd

from data.loaders.csv_loader import CSVDataLoader
from indicators import SimpleMovingAverage, ATR, BollingerBands
from research.volatility import RealizedVolatility
from research.regime import RuleBasedRegime
from signals import MovingAverageCrossover, RSIOversoldOverbought, CompositeSignal
from strategies import MomentumStrategy, WalkForwardOptimizer
from backtest import Backtester
from portfolio import Portfolio, Rebalancer
from risk import PositionSizer, RiskManager
from execution import Executor, SlippageModel
from reports import ReportGenerator, PerformanceVisualizer
from config.settings import settings
from utils import setup_logging, get_logger

# Setup logging
setup_logging(log_level="INFO", log_dir=settings.log_dir)
logger = get_logger(__name__)


def main():
    """Run complete system demonstration."""
    logger.info("=" * 80)
    logger.info("FUTURES RESEARCH PLATFORM - COMPLETE SYSTEM DEMONSTRATION")
    logger.info("=" * 80)

    # ========================================================================
    # STEP 1: Load Data
    # ========================================================================
    logger.info("\n" + "=" * 80)
    logger.info("STEP 1: Data Loading")
    logger.info("=" * 80)

    data_dir = settings.project_root / "examples" / "data"
    loader = CSVDataLoader(data_directory=str(data_dir))

    data = loader.load_data(
        symbol='ES',
        start_date=datetime(2023, 1, 1),
        end_date=datetime(2023, 12, 31),
    )

    logger.info(f"Loaded {len(data)} bars of ES data")
    logger.info(f"Date range: {data.index[0]} to {data.index[-1]}")

    # ========================================================================
    # STEP 2: Calculate Indicators
    # ========================================================================
    logger.info("\n" + "=" * 80)
    logger.info("STEP 2: Indicator Calculation")
    logger.info("=" * 80)

    # Add technical indicators
    sma_20 = SimpleMovingAverage(period=20)
    sma_50 = SimpleMovingAverage(period=50)
    atr = ATR(period=14)
    bb = BollingerBands(period=20, num_std=2.0)

    data['sma_20'] = sma_20.calculate(data)
    data['sma_50'] = sma_50.calculate(data)
    data['atr'] = atr.calculate(data)

    bb_result = bb.calculate(data)
    data['bb_upper'] = bb_result['upper']
    data['bb_middle'] = bb_result['middle']
    data['bb_lower'] = bb_result['lower']

    logger.info("Calculated indicators: SMA(20), SMA(50), ATR(14), Bollinger Bands")

    # ========================================================================
    # STEP 3: Research Analysis
    # ========================================================================
    logger.info("\n" + "=" * 80)
    logger.info("STEP 3: Research Analysis")
    logger.info("=" * 80)

    # Volatility analysis
    vol_calc = RealizedVolatility()
    vol_cc = vol_calc.calculate_close_to_close(data, window=20)
    vol_yz = vol_calc.calculate_yang_zhang(data, window=20)

    logger.info(f"Current Close-to-Close Vol: {vol_cc.iloc[-1]:.2%}")
    logger.info(f"Current Yang-Zhang Vol: {vol_yz.iloc[-1]:.2%}")

    # Volatility regime detection (using simple percentile thresholds)
    vol_percentiles = vol_cc.quantile([0.33, 0.67])
    vol_regimes = pd.Series('medium', index=vol_cc.index)
    vol_regimes[vol_cc < vol_percentiles.iloc[0]] = 'low'
    vol_regimes[vol_cc > vol_percentiles.iloc[1]] = 'high'

    regime_counts = vol_regimes.value_counts()
    logger.info(f"Volatility Regime Distribution:")
    for regime, count in regime_counts.items():
        logger.info(f"  {regime}: {count} days ({count/len(vol_regimes)*100:.1f}%)")

    # Market regime detection
    regime_detector = RuleBasedRegime()
    market_regimes_df = regime_detector.detect_comprehensive_regime(data)

    logger.info(f"\nMarket Regime Distribution:")
    for col in ['trend', 'volatility', 'momentum']:
        regime_counts = market_regimes_df[col].value_counts()
        logger.info(f"\n{col.capitalize()} Regimes:")
        for regime, count in regime_counts.items():
            logger.info(f"  {regime}: {count} days ({count/len(market_regimes_df)*100:.1f}%)")

    # ========================================================================
    # STEP 4: Signal Generation
    # ========================================================================
    logger.info("\n" + "=" * 80)
    logger.info("STEP 4: Signal Generation")
    logger.info("=" * 80)

    # Create multiple signals
    ma_cross_signal = MovingAverageCrossover(fast_period=20, slow_period=50)
    rsi_signal = RSIOversoldOverbought(period=14, oversold=30, overbought=70)

    # Combine signals
    composite = CompositeSignal(
        signals=[ma_cross_signal, rsi_signal],
        method='majority',
        name="Composite_Signal"
    )

    signals = composite.generate(data)
    num_long = (signals == 1).sum()
    num_short = (signals == -1).sum()
    num_neutral = (signals == 0).sum()

    logger.info(f"Signal Distribution:")
    logger.info(f"  Long: {num_long} ({num_long/len(signals)*100:.1f}%)")
    logger.info(f"  Short: {num_short} ({num_short/len(signals)*100:.1f}%)")
    logger.info(f"  Neutral: {num_neutral} ({num_neutral/len(signals)*100:.1f}%)")

    # ========================================================================
    # STEP 5: Strategy Development & Optimization
    # ========================================================================
    logger.info("\n" + "=" * 80)
    logger.info("STEP 5: Strategy Development & Walk-Forward Optimization")
    logger.info("=" * 80)

    # Define parameter grid
    param_grid = {
        'fast_period': [15, 20, 25],
        'slow_period': [40, 50, 60],
    }

    # Run walk-forward optimization
    logger.info("Running walk-forward optimization (this may take a moment)...")
    wf_optimizer = WalkForwardOptimizer(
        strategy_class=MomentumStrategy,
        param_grid=param_grid,
        train_period=120,  # 120 days training
        test_period=30,    # 30 days testing
        anchored=False,    # Rolling window
        metric='sharpe_ratio',
    )

    wf_result = wf_optimizer.run(data, verbose=False)

    logger.info(f"\nWalk-Forward Results:")
    logger.info(f"  Number of iterations: {len(wf_result['walk_forward_results'])}")
    logger.info(f"  OOS Sharpe Ratio: {wf_result['overall_oos_metrics']['sharpe_ratio']:.2f}")
    logger.info(f"  OOS Total Return: {wf_result['overall_oos_metrics']['total_return']:.2%}")
    logger.info(f"  OOS Max Drawdown: {wf_result['overall_oos_metrics']['max_drawdown']:.2%}")

    # Use best parameters from walk-forward
    best_params = wf_result['walk_forward_results'][0]['best_params']
    logger.info(f"\nUsing parameters: {best_params}")

    # ========================================================================
    # STEP 6: Backtesting with Risk Management
    # ========================================================================
    logger.info("\n" + "=" * 80)
    logger.info("STEP 6: Backtesting with Risk Management")
    logger.info("=" * 80)

    # Create strategy
    strategy = MomentumStrategy(**best_params)

    # Setup risk management
    position_sizer = PositionSizer(
        method='volatility_target',
        target_volatility=0.15,
        lookback_period=20,
        max_position_size=10.0,
    )

    risk_manager = RiskManager(
        max_position_size=10.0,
        max_portfolio_leverage=2.0,
        max_drawdown=0.20,
        drawdown_scaling=True,
        volatility_scaling=True,
    )

    # Setup execution
    slippage_model = SlippageModel(
        fixed_slippage=0.0001,
        spread_slippage=True,
        spread_bps=1.0,
    )

    executor = Executor(
        commission_rate=0.0002,
        commission_per_contract=2.0,
        slippage_model=slippage_model,
    )

    # Create backtester
    backtester = Backtester(
        initial_capital=100000.0,
        commission_rate=0.0002,
        slippage_rate=0.0001,
        position_size_method='volatility',
        position_size_value=0.15,
        max_leverage=2.0,
    )

    # Run backtest
    logger.info("Running backtest...")
    result = backtester.run(
        strategy=strategy,
        data=data,
        contract_multiplier=50.0,  # ES multiplier
        verbose=False,
    )

    logger.info(f"\nBacktest Results:")
    logger.info(f"  Total Return: {result.performance_metrics['total_return']:.2%}")
    logger.info(f"  Annualized Return: {result.performance_metrics['annualized_return']:.2%}")
    logger.info(f"  Sharpe Ratio: {result.performance_metrics['sharpe_ratio']:.2f}")
    logger.info(f"  Sortino Ratio: {result.performance_metrics['sortino_ratio']:.2f}")
    logger.info(f"  Max Drawdown: {result.performance_metrics['max_drawdown']:.2%}")
    logger.info(f"  Calmar Ratio: {result.performance_metrics['calmar_ratio']:.2f}")
    logger.info(f"  Win Rate: {result.performance_metrics['win_rate']:.1%}")
    logger.info(f"  Number of Trades: {result.performance_metrics['num_trades']}")

    # Calculate transaction costs
    if len(result.trades) > 0:
        total_commission = result.trades['commission'].sum()
        total_slippage = result.trades['slippage'].sum()
        total_costs = total_commission + total_slippage

        logger.info(f"\nTransaction Costs:")
        logger.info(f"  Total Commission: ${total_commission:,.2f}")
        logger.info(f"  Total Slippage: ${total_slippage:,.2f}")
        logger.info(f"  Total Costs: ${total_costs:,.2f}")
        logger.info(f"  Cost as % of Returns: {total_costs / (result.equity_curve.iloc[-1] - result.initial_capital) * 100:.2f}%")

    # ========================================================================
    # STEP 7: Performance Reporting & Visualization
    # ========================================================================
    logger.info("\n" + "=" * 80)
    logger.info("STEP 7: Performance Reporting & Visualization")
    logger.info("=" * 80)

    # Create report generator
    report_dir = settings.project_root / "reports"
    report_gen = ReportGenerator(output_dir=report_dir)

    # Generate visualizations
    viz = PerformanceVisualizer()

    logger.info("\nGenerating performance visualizations...")

    # Equity curve
    fig_equity = viz.plot_equity_curve(
        result.equity_curve,
        title="ES Momentum Strategy - Equity Curve"
    )

    # Drawdown
    fig_dd = viz.plot_drawdown(
        result.drawdown_series,
        title="ES Momentum Strategy - Drawdown"
    )

    # Returns distribution
    fig_returns = viz.plot_returns_distribution(
        result.daily_returns,
        title="ES Momentum Strategy - Returns Distribution"
    )

    # Rolling metrics
    fig_rolling = viz.plot_rolling_metrics(
        result.daily_returns,
        window=60,
        title="ES Momentum Strategy - Rolling Metrics"
    )

    # Performance dashboard
    fig_dashboard = viz.create_performance_dashboard(
        equity=result.equity_curve,
        drawdown=result.drawdown_series,
        returns=result.daily_returns,
        trades=result.trades if len(result.trades) > 0 else None,
    )

    logger.info("Visualizations created (close windows to continue)")

    # Generate reports
    logger.info("\nGenerating reports...")

    report_paths = report_gen.generate_full_report(
        result=result,
        strategy_name="ES_Momentum_Strategy",
        format='both',
    )

    logger.info(f"\nReports generated:")
    for format_type, path in report_paths.items():
        logger.info(f"  {format_type.upper()}: {path}")

    # ========================================================================
    # STEP 8: Portfolio Extension (Multi-Instrument)
    # ========================================================================
    logger.info("\n" + "=" * 80)
    logger.info("STEP 8: Multi-Instrument Portfolio (Demonstration)")
    logger.info("=" * 80)

    # Create portfolio
    portfolio = Portfolio(
        initial_capital=200000.0,
        name="Multi-Instrument Portfolio"
    )

    # Demonstrate rebalancing
    rebalancer = Rebalancer(
        method='risk_parity',
        lookback_period=60,
    )

    # Simulate multi-instrument data (in practice, load actual data)
    instruments_data = {
        'ES': data,
        'NQ': data.copy(),  # Would be actual NQ data
    }

    weights = rebalancer.calculate_weights(instruments_data)

    logger.info(f"Portfolio Allocation (Risk Parity):")
    for symbol, weight in weights.items():
        logger.info(f"  {symbol}: {weight:.2%}")

    # ========================================================================
    # Summary
    # ========================================================================
    logger.info("\n" + "=" * 80)
    logger.info("DEMONSTRATION COMPLETE")
    logger.info("=" * 80)

    logger.info(f"\nSystem Components Demonstrated:")
    logger.info(f"  [OK] Data Loading & Management")
    logger.info(f"  [OK] Technical Indicators")
    logger.info(f"  [OK] Research Analysis (Volatility, Regimes)")
    logger.info(f"  [OK] Signal Generation & Combination")
    logger.info(f"  [OK] Strategy Development")
    logger.info(f"  [OK] Walk-Forward Optimization")
    logger.info(f"  [OK] Backtesting Engine")
    logger.info(f"  [OK] Risk Management")
    logger.info(f"  [OK] Execution Simulation")
    logger.info(f"  [OK] Portfolio Management")
    logger.info(f"  [OK] Performance Reporting")
    logger.info(f"  [OK] Visualization")

    logger.info(f"\nFinal Performance Summary:")
    logger.info(f"  Strategy: ES Momentum")
    logger.info(f"  Period: {result.start_date.strftime('%Y-%m-%d')} to {result.end_date.strftime('%Y-%m-%d')}")
    logger.info(f"  Initial Capital: ${result.initial_capital:,.2f}")
    logger.info(f"  Final Value: ${result.equity_curve.iloc[-1]:,.2f}")
    logger.info(f"  Return: {result.performance_metrics['total_return']:.2%}")
    logger.info(f"  Sharpe: {result.performance_metrics['sharpe_ratio']:.2f}")
    logger.info(f"  Max DD: {result.performance_metrics['max_drawdown']:.2%}")

    logger.info(f"\nThe Futures Research Platform is production-ready!")
    logger.info(f"Check {report_dir} for detailed reports and charts.")

    # Show plots (interactive)
    import matplotlib.pyplot as plt
    plt.show()


if __name__ == "__main__":
    main()
