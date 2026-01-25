"""
Example 05: Signal Generation

Demonstrates signal generation using trend and mean reversion signals.
"""
from datetime import datetime
import pandas as pd

from data.loaders.csv_loader import CSVDataLoader
from signals import (
    MovingAverageCrossover,
    TrendFollowing,
    RSIOversoldOverbought,
    BollingerBandReversion,
    CompositeSignal,
)
from config.settings import settings
from utils import setup_logging, get_logger, calculate_returns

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


def example_trend_signals():
    """Example: Trend-following signals."""
    logger.info("=" * 60)
    logger.info("Example: Trend Following Signals")
    logger.info("=" * 60)

    data = load_sample_data()

    # Moving average crossover
    ma_signal = MovingAverageCrossover(fast_period=20, slow_period=50)
    ma_signals = ma_signal.generate(data)

    logger.info(f"\nMA Crossover Signals:")
    logger.info(f"  Total signals: {(ma_signals != 0).sum()}")
    logger.info(f"  Long signals: {(ma_signals == 1).sum()}")
    logger.info(f"  Short signals: {(ma_signals == -1).sum()}")

    # Show recent signals
    recent_signals = ma_signals[ma_signals != 0].tail(5)
    if len(recent_signals) > 0:
        logger.info(f"\n  Recent signals:")
        for date, signal in recent_signals.items():
            direction = "LONG" if signal > 0 else "SHORT"
            logger.info(f"    {date.date()}: {direction}")

    # Trend following
    trend_signal = TrendFollowing(lookback=20, use_atr_filter=True)
    trend_signals = trend_signal.generate(data)

    logger.info(f"\nTrend Following Signals:")
    logger.info(f"  Total signals: {(trend_signals != 0).sum()}")
    logger.info(f"  Long signals: {(trend_signals == 1).sum()}")
    logger.info(f"  Short signals: {(trend_signals == -1).sum()}")


def example_mean_reversion_signals():
    """Example: Mean reversion signals."""
    logger.info("\n" + "=" * 60)
    logger.info("Example: Mean Reversion Signals")
    logger.info("=" * 60)

    data = load_sample_data()

    # RSI signals
    rsi_signal = RSIOversoldOverbought(period=14, oversold=30, overbought=70)
    rsi_signals = rsi_signal.generate(data)

    logger.info(f"\nRSI Signals:")
    logger.info(f"  Total signals: {(rsi_signals != 0).sum()}")
    logger.info(f"  Long (oversold): {(rsi_signals == 1).sum()}")
    logger.info(f"  Short (overbought): {(rsi_signals == -1).sum()}")

    # Bollinger Band signals
    bb_signal = BollingerBandReversion(period=20, num_std=2.0)
    bb_signals = bb_signal.generate(data)

    logger.info(f"\nBollinger Band Signals:")
    logger.info(f"  Total signals: {(bb_signals != 0).sum()}")
    logger.info(f"  Long (at lower band): {(bb_signals == 1).sum()}")
    logger.info(f"  Short (at upper band): {(bb_signals == -1).sum()}")


def example_composite_signals():
    """Example: Composite signal combination."""
    logger.info("\n" + "=" * 60)
    logger.info("Example: Composite Signals")
    logger.info("=" * 60)

    data = load_sample_data()

    # Create multiple signals
    signals = [
        MovingAverageCrossover(fast_period=20, slow_period=50),
        TrendFollowing(lookback=20),
        RSIOversoldOverbought(period=14),
    ]

    # Majority vote
    composite_majority = CompositeSignal(signals, method='majority', name='Majority')
    majority_signals = composite_majority.generate(data)

    logger.info(f"\nMajority Vote Composite:")
    logger.info(f"  Total signals: {(majority_signals != 0).sum()}")
    logger.info(f"  Long signals: {(majority_signals == 1).sum()}")
    logger.info(f"  Short signals: {(majority_signals == -1).sum()}")

    # Unanimous vote
    composite_unanimous = CompositeSignal(signals, method='unanimous', name='Unanimous')
    unanimous_signals = composite_unanimous.generate(data)

    logger.info(f"\nUnanimous Vote Composite:")
    logger.info(f"  Total signals: {(unanimous_signals != 0).sum()}")
    logger.info(f"  Long signals: {(unanimous_signals == 1).sum()}")
    logger.info(f"  Short signals: {(unanimous_signals == -1).sum()}")

    logger.info(f"\n  -> Unanimous has {(unanimous_signals != 0).sum()} vs "
                f"Majority has {(majority_signals != 0).sum()} signals")

    # Get individual signals
    individual_signals = composite_majority.get_individual_signals(data)
    logger.info(f"\nIndividual Signal Correlation:")
    logger.info(f"\n{individual_signals.corr().to_string()}")


def example_signal_performance():
    """Example: Analyze signal performance."""
    logger.info("\n" + "=" * 60)
    logger.info("Example: Signal Performance Analysis")
    logger.info("=" * 60)

    data = load_sample_data()

    # Generate signal
    signal_gen = MovingAverageCrossover(fast_period=20, slow_period=50)
    signals = signal_gen.generate(data)

    # Calculate forward returns
    returns = calculate_returns(data['close'], method='simple')
    forward_returns = returns.shift(-1)

    # Calculate performance statistics
    stats = signal_gen.calculate_signal_statistics(signals, forward_returns)

    logger.info(f"\nSignal Performance Statistics:")
    logger.info(f"  Total signals: {stats['total_signals']}")
    logger.info(f"  Long signals: {stats['long_signals']}")
    logger.info(f"  Short signals: {stats['short_signals']}")
    logger.info(f"\nLong Performance:")
    logger.info(f"  Win rate: {stats['long_win_rate']:.1%}")
    logger.info(f"  Avg return: {stats['long_avg_return']:.2%}")
    logger.info(f"  Sharpe: {stats['long_sharpe']:.2f}")
    logger.info(f"\nShort Performance:")
    logger.info(f"  Win rate: {stats['short_win_rate']:.1%}")
    logger.info(f"  Avg return: {stats['short_avg_return']:.2%}")
    logger.info(f"  Sharpe: {stats['short_sharpe']:.2f}")
    logger.info(f"\nOverall:")
    logger.info(f"  Total return: {stats['overall_return']:.2%}")
    logger.info(f"  Sharpe ratio: {stats['overall_sharpe']:.2f}")


def example_signal_filtering():
    """Example: Filter signals based on conditions."""
    logger.info("\n" + "=" * 60)
    logger.info("Example: Signal Filtering")
    logger.info("=" * 60)

    data = load_sample_data()

    from signals.composite_signals import FilteredSignal
    from research.volatility.realized_vol import RealizedVolatility

    # Base signal
    base_signal = MovingAverageCrossover(fast_period=20, slow_period=50)

    # Define filters
    def high_volatility_filter(data):
        """Only trade in high volatility environments."""
        vol_analyzer = RealizedVolatility()
        vol = vol_analyzer.calculate_close_to_close(data, window=20)
        return vol > 0.20  # Only trade when vol > 20%

    # Apply filter
    filtered_signal = FilteredSignal(
        base_signal=base_signal,
        filters=[high_volatility_filter],
        name="MA_HighVol"
    )

    base_signals = base_signal.generate(data)
    filtered_signals = filtered_signal.generate(data)

    logger.info(f"\nSignal Filtering Results:")
    logger.info(f"  Base signals: {(base_signals != 0).sum()}")
    logger.info(f"  Filtered signals: {(filtered_signals != 0).sum()}")
    logger.info(f"  Reduction: {(1 - (filtered_signals != 0).sum() / (base_signals != 0).sum()):.1%}")


if __name__ == "__main__":
    logger.info("Futures Research Platform - Signal Generation Examples")
    logger.info("=" * 60)

    # Run examples
    example_trend_signals()
    example_mean_reversion_signals()
    example_composite_signals()
    example_signal_performance()
    example_signal_filtering()

    logger.info("\n" + "=" * 60)
    logger.info("Examples completed successfully!")
    logger.info("=" * 60)
