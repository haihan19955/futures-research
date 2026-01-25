"""
Example 01: Data Loading

Demonstrates how to load futures market data using different loaders.
"""
from datetime import datetime
from pathlib import Path
import pandas as pd
import numpy as np

from data.loaders.csv_loader import CSVDataLoader
from data.loaders.lean_loader import LEANDataLoader
from config.settings import settings
from utils import setup_logging, get_logger

# Setup logging
setup_logging(log_level="INFO", log_dir=settings.log_dir)
logger = get_logger(__name__)


def create_sample_data():
    """Create sample data for demonstration."""
    logger.info("Creating sample data...")

    # Generate synthetic ES futures data
    dates = pd.date_range(start='2023-01-01', end='2023-12-31', freq='D')

    np.random.seed(42)
    close_prices = 4000 + np.cumsum(np.random.randn(len(dates)) * 20)
    open_prices = close_prices + np.random.uniform(-10, 10, len(dates))
    high_prices = np.maximum(close_prices, open_prices) + np.random.uniform(5, 20, len(dates))
    low_prices = np.minimum(close_prices, open_prices) - np.random.uniform(5, 20, len(dates))
    volume = np.random.randint(100000, 500000, len(dates))

    df = pd.DataFrame({
        'open': open_prices,
        'high': high_prices,
        'low': low_prices,
        'close': close_prices,
        'volume': volume,
    }, index=dates)

    return df


def example_csv_loader():
    """Example: Using CSV data loader."""
    logger.info("=" * 60)
    logger.info("Example: CSV Data Loader")
    logger.info("=" * 60)

    # Create loader
    data_dir = settings.project_root / "examples" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    loader = CSVDataLoader(data_directory=str(data_dir))

    # Create and save sample data
    sample_data = create_sample_data()
    loader.save_data(sample_data, symbol='ES', resolution='daily')
    logger.info(f"Saved ES data to {data_dir}")

    # Load the data back
    data = loader.load_data(
        symbol='ES',
        start_date=datetime(2023, 1, 1),
        end_date=datetime(2023, 12, 31),
        resolution='daily',
    )

    logger.info(f"Loaded {len(data)} rows of ES data")
    logger.info(f"Date range: {data.index[0]} to {data.index[-1]}")
    logger.info(f"Columns: {list(data.columns)}")
    logger.info(f"\nFirst 5 rows:\n{data.head()}")
    logger.info(f"\nSummary statistics:\n{data.describe()}")

    # Get available symbols
    symbols = loader.get_available_symbols()
    logger.info(f"\nAvailable symbols: {symbols}")

    return data


def example_lean_loader():
    """Example: Using LEAN data loader."""
    logger.info("\n" + "=" * 60)
    logger.info("Example: LEAN Data Loader")
    logger.info("=" * 60)

    # Note: This is a placeholder since LEAN data integration requires
    # actual LEAN installation and data
    loader = LEANDataLoader(data_directory=settings.lean_data_dir)

    logger.info(f"LEAN data directory: {settings.lean_data_dir}")
    logger.info("Note: LEAN loader requires actual LEAN installation and data")
    logger.info("This is a placeholder implementation")


def example_data_validation():
    """Example: Data validation."""
    logger.info("\n" + "=" * 60)
    logger.info("Example: Data Validation")
    logger.info("=" * 60)

    from data.loaders.csv_loader import CSVDataLoader

    data_dir = settings.project_root / "examples" / "data"
    loader = CSVDataLoader(data_directory=str(data_dir))

    # Load data
    data = loader.load_data(
        symbol='ES',
        start_date=datetime(2023, 1, 1),
        end_date=datetime(2023, 12, 31),
    )

    # Validate
    try:
        loader.validate_data(data)
        logger.info("Data validation passed")
    except ValueError as e:
        logger.error(f"Data validation failed: {e}")


if __name__ == "__main__":
    logger.info("Futures Research Platform - Data Loading Examples")
    logger.info("=" * 60)

    # Run examples
    data = example_csv_loader()
    example_lean_loader()
    example_data_validation()

    logger.info("\n" + "=" * 60)
    logger.info("Examples completed successfully!")
    logger.info("=" * 60)
