"""
Example 02: Technical Indicators

Demonstrates how to calculate and use technical indicators.
"""
from datetime import datetime
import pandas as pd
import numpy as np

from data.loaders.csv_loader import CSVDataLoader
from indicators import (
    SimpleMovingAverage,
    ExponentialMovingAverage,
    RSI,
    MACD,
    ATR,
    BollingerBands,
    VWAP,
    CompositeIndicator,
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


def example_single_indicators():
    """Example: Calculate individual indicators."""
    logger.info("=" * 60)
    logger.info("Example: Single Indicators")
    logger.info("=" * 60)

    data = load_sample_data()

    # Simple Moving Average
    sma20 = SimpleMovingAverage(period=20)
    sma_values = sma20.calculate(data)

    logger.info(f"\nSMA(20):")
    logger.info(f"  Last 5 values:\n{sma_values.tail()}")

    # Exponential Moving Average
    ema20 = ExponentialMovingAverage(period=20)
    ema_values = ema20.calculate(data)

    logger.info(f"\nEMA(20):")
    logger.info(f"  Last 5 values:\n{ema_values.tail()}")

    # RSI
    rsi14 = RSI(period=14)
    rsi_values = rsi14.calculate(data)

    logger.info(f"\nRSI(14):")
    logger.info(f"  Last 5 values:\n{rsi_values.tail()}")
    logger.info(f"  Min: {rsi_values.min():.2f}, Max: {rsi_values.max():.2f}")

    # ATR
    atr14 = ATR(period=14)
    atr_values = atr14.calculate(data)

    logger.info(f"\nATR(14):")
    logger.info(f"  Last 5 values:\n{atr_values.tail()}")
    logger.info(f"  Mean: {atr_values.mean():.2f}")


def example_multi_column_indicators():
    """Example: Indicators that return multiple columns."""
    logger.info("\n" + "=" * 60)
    logger.info("Example: Multi-Column Indicators")
    logger.info("=" * 60)

    data = load_sample_data()

    # MACD
    macd = MACD(fast_period=12, slow_period=26, signal_period=9)
    macd_values = macd.calculate(data)

    logger.info(f"\nMACD:")
    logger.info(f"  Columns: {list(macd_values.columns)}")
    logger.info(f"  Last 5 rows:\n{macd_values.tail()}")

    # Bollinger Bands
    bb = BollingerBands(period=20, num_std=2.0)
    bb_values = bb.calculate(data)

    logger.info(f"\nBollinger Bands:")
    logger.info(f"  Columns: {list(bb_values.columns)}")
    logger.info(f"  Last 5 rows:\n{bb_values.tail()}")

    # Calculate band width
    band_width = bb_values['upper'] - bb_values['lower']
    logger.info(f"  Mean band width: {band_width.mean():.2f}")


def example_composite_indicator():
    """Example: Combine multiple indicators."""
    logger.info("\n" + "=" * 60)
    logger.info("Example: Composite Indicator")
    logger.info("=" * 60)

    data = load_sample_data()

    # Create composite with multiple indicators
    composite = CompositeIndicator([
        SimpleMovingAverage(period=20),
        SimpleMovingAverage(period=50),
        RSI(period=14),
        ATR(period=14),
        MACD(),
        BollingerBands(period=20),
    ], name="TechnicalFeatures")

    # Calculate all indicators at once
    features = composite.calculate(data)

    logger.info(f"\nComposite Indicator:")
    logger.info(f"  Number of indicators: {len(composite)}")
    logger.info(f"  Generated columns: {list(features.columns)}")
    logger.info(f"  Shape: {features.shape}")
    logger.info(f"\nLast 5 rows:\n{features.tail()}")

    # Access specific indicator
    sma20 = composite.get_indicator('SMA_20')
    logger.info(f"\nRetrieved indicator: {sma20}")


def example_custom_analysis():
    """Example: Custom analysis using indicators."""
    logger.info("\n" + "=" * 60)
    logger.info("Example: Custom Analysis")
    logger.info("=" * 60)

    data = load_sample_data()

    # Calculate indicators
    sma20 = SimpleMovingAverage(period=20).calculate(data)
    sma50 = SimpleMovingAverage(period=50).calculate(data)
    rsi = RSI(period=14).calculate(data)

    # Generate trading signals
    # Buy when: price > SMA20 > SMA50 and RSI < 70
    # Sell when: price < SMA20 < SMA50 or RSI > 70

    price = data['close']

    buy_signal = (
        (price > sma20) &
        (sma20 > sma50) &
        (rsi < 70)
    )

    sell_signal = (
        (price < sma20) |
        (rsi > 70)
    )

    logger.info(f"\nSignal Analysis:")
    logger.info(f"  Buy signals: {buy_signal.sum()} days")
    logger.info(f"  Sell signals: {sell_signal.sum()} days")
    logger.info(f"  Neutral days: {(~buy_signal & ~sell_signal).sum()} days")

    # Show some buy signal dates
    buy_dates = data.index[buy_signal]
    if len(buy_dates) > 0:
        logger.info(f"\nFirst 5 buy signals:")
        for date in buy_dates[:5]:
            logger.info(f"  {date.date()}: Price={price[date]:.2f}, RSI={rsi[date]:.2f}")


if __name__ == "__main__":
    logger.info("Futures Research Platform - Indicator Examples")
    logger.info("=" * 60)

    # Run examples
    example_single_indicators()
    example_multi_column_indicators()
    example_composite_indicator()
    example_custom_analysis()

    logger.info("\n" + "=" * 60)
    logger.info("Examples completed successfully!")
    logger.info("=" * 60)
