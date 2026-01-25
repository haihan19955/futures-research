"""
Example 03: Data Cleaning and Validation

Demonstrates how to clean and validate market data.
"""
from datetime import datetime
import pandas as pd
import numpy as np

from data.loaders.csv_loader import CSVDataLoader
from data.cleaning.validators import DataValidator
from data.cleaning.cleaners import DataCleaner
from config.settings import settings
from utils import setup_logging, get_logger

# Setup logging
setup_logging(log_level="INFO", log_dir=settings.log_dir)
logger = get_logger(__name__)


def create_dirty_data():
    """Create sample data with quality issues."""
    # Load clean data
    data_dir = settings.project_root / "examples" / "data"
    loader = CSVDataLoader(data_directory=str(data_dir))
    data = loader.load_data(
        symbol='ES',
        start_date=datetime(2023, 1, 1),
        end_date=datetime(2023, 12, 31),
    )

    # Introduce data quality issues
    dirty_data = data.copy()

    # Add missing values
    dirty_data.loc[dirty_data.index[10:15], 'close'] = np.nan
    dirty_data.loc[dirty_data.index[30], 'open'] = np.nan

    # Add price spikes
    dirty_data.loc[dirty_data.index[50], 'close'] = dirty_data['close'].mean() * 2

    # Add duplicate timestamps
    duplicate_row = dirty_data.iloc[70:71]
    dirty_data = pd.concat([dirty_data, duplicate_row])
    dirty_data = dirty_data.sort_index()

    return dirty_data


def example_validation():
    """Example: Data validation."""
    logger.info("=" * 60)
    logger.info("Example: Data Validation")
    logger.info("=" * 60)

    # Create dirty data
    dirty_data = create_dirty_data()

    logger.info(f"Data shape: {dirty_data.shape}")
    logger.info(f"Missing values:\n{dirty_data.isna().sum()}")

    # Validate
    validator = DataValidator(
        check_missing=True,
        check_spikes=True,
        check_volume=True,
        spike_threshold_std=5.0,
    )

    is_valid, issues = validator.validate(dirty_data)

    logger.info(f"\nValidation result: {'PASSED' if is_valid else 'FAILED'}")

    if not is_valid:
        logger.info(f"\nIssues found ({len(issues)}):")
        for i, issue in enumerate(issues, 1):
            logger.info(f"  {i}. {issue}")

    # Check OHLC consistency
    ohlc_issues = validator.check_ohlc_consistency(dirty_data)

    if ohlc_issues:
        logger.info(f"\nOHLC consistency issues:")
        for issue in ohlc_issues:
            logger.info(f"  - {issue}")
    else:
        logger.info(f"\n[OK] OHLC consistency check passed")


def example_cleaning():
    """Example: Data cleaning."""
    logger.info("\n" + "=" * 60)
    logger.info("Example: Data Cleaning")
    logger.info("=" * 60)

    # Create dirty data
    dirty_data = create_dirty_data()

    logger.info(f"Before cleaning:")
    logger.info(f"  Shape: {dirty_data.shape}")
    logger.info(f"  Missing values: {dirty_data.isna().sum().sum()}")
    logger.info(f"  Duplicates: {dirty_data.index.duplicated().sum()}")

    # Clean data
    cleaner = DataCleaner(
        fill_method='forward',
        max_consecutive_missing=5,
        remove_outliers=True,
        outlier_method='zscore',
        outlier_threshold=3.0,
    )

    cleaned_data = cleaner.clean(dirty_data)

    logger.info(f"\nAfter cleaning:")
    logger.info(f"  Shape: {cleaned_data.shape}")
    logger.info(f"  Missing values: {cleaned_data.isna().sum().sum()}")
    logger.info(f"  Duplicates: {cleaned_data.index.duplicated().sum()}")

    # Validate cleaned data
    validator = DataValidator()
    is_valid, issues = validator.validate(cleaned_data)

    logger.info(f"\nCleaned data validation: {'PASSED' if is_valid else 'FAILED'}")

    if issues:
        logger.info("Remaining issues:")
        for issue in issues:
            logger.info(f"  - {issue}")


def example_resampling():
    """Example: Data resampling."""
    logger.info("\n" + "=" * 60)
    logger.info("Example: Data Resampling")
    logger.info("=" * 60)

    # Load daily data
    data_dir = settings.project_root / "examples" / "data"
    loader = CSVDataLoader(data_directory=str(data_dir))
    daily_data = loader.load_data(
        symbol='ES',
        start_date=datetime(2023, 1, 1),
        end_date=datetime(2023, 12, 31),
    )

    logger.info(f"Original daily data: {len(daily_data)} rows")

    # Resample to weekly
    cleaner = DataCleaner()
    weekly_data = cleaner.resample_data(daily_data, '1W')

    logger.info(f"Weekly resampled: {len(weekly_data)} rows")
    logger.info(f"\nFirst 5 weeks:\n{weekly_data.head()}")

    # Resample to monthly
    monthly_data = cleaner.resample_data(daily_data, '1M')

    logger.info(f"\nMonthly resampled: {len(monthly_data)} rows")
    logger.info(f"Months: {monthly_data.index.strftime('%Y-%m').tolist()}")


def example_complete_pipeline():
    """Example: Complete data preparation pipeline."""
    logger.info("\n" + "=" * 60)
    logger.info("Example: Complete Data Pipeline")
    logger.info("=" * 60)

    # Step 1: Load data
    logger.info("Step 1: Loading data...")
    data_dir = settings.project_root / "examples" / "data"
    loader = CSVDataLoader(data_directory=str(data_dir))
    raw_data = loader.load_data(
        symbol='ES',
        start_date=datetime(2023, 1, 1),
        end_date=datetime(2023, 12, 31),
    )
    logger.info(f"  Loaded {len(raw_data)} rows")

    # Step 2: Validate
    logger.info("\nStep 2: Validating data...")
    validator = DataValidator()
    is_valid, issues = validator.validate(raw_data)
    logger.info(f"  Validation: {'PASSED' if is_valid else 'FAILED'}")

    # Step 3: Clean (if needed)
    if not is_valid or raw_data.isna().any().any():
        logger.info("\nStep 3: Cleaning data...")
        cleaner = DataCleaner(
            fill_method='forward',
            remove_outliers=True,
        )
        clean_data = cleaner.clean(raw_data)
        logger.info(f"  Cleaned to {len(clean_data)} rows")
    else:
        clean_data = raw_data
        logger.info("\nStep 3: No cleaning needed")

    # Step 4: Final validation
    logger.info("\nStep 4: Final validation...")
    is_valid, issues = validator.validate(clean_data)
    logger.info(f"  Final validation: {'PASSED' if is_valid else 'FAILED'}")

    # Step 5: Save clean data
    logger.info("\nStep 5: Saving clean data...")
    clean_dir = settings.project_root / "examples" / "data" / "clean"
    clean_dir.mkdir(parents=True, exist_ok=True)

    clean_loader = CSVDataLoader(data_directory=str(clean_dir))
    clean_loader.save_data(clean_data, 'ES_clean', 'daily')
    logger.info(f"  Saved to {clean_dir}")

    logger.info("\n[OK] Pipeline completed successfully!")


if __name__ == "__main__":
    logger.info("Futures Research Platform - Data Cleaning Examples")
    logger.info("=" * 60)

    # Run examples
    example_validation()
    example_cleaning()
    example_resampling()
    example_complete_pipeline()

    logger.info("\n" + "=" * 60)
    logger.info("Examples completed successfully!")
    logger.info("=" * 60)
