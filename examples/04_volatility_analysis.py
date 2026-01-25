"""
Example 04: Volatility Analysis

Demonstrates volatility analysis using multiple estimators and clustering detection.
"""
from datetime import datetime
import pandas as pd
import numpy as np

from data.loaders.csv_loader import CSVDataLoader
from research.volatility.realized_vol import RealizedVolatility
from research.volatility.vol_clustering import VolatilityClustering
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


def example_volatility_estimators():
    """Example: Calculate multiple volatility estimators."""
    logger.info("=" * 60)
    logger.info("Example: Volatility Estimators")
    logger.info("=" * 60)

    data = load_sample_data()

    vol_analyzer = RealizedVolatility(annualization_factor=252)

    # Calculate all estimators
    all_vols = vol_analyzer.calculate_all_estimators(data, window=20)

    logger.info(f"\nVolatility Estimators (last 5 days):")
    logger.info(f"\n{all_vols.tail()}")

    # Get summary statistics
    stats = vol_analyzer.get_summary_statistics(data, window=20)

    logger.info(f"\nCurrent Volatility Statistics:")
    logger.info(f"  Current Vol: {stats['current']:.2%}")
    logger.info(f"  Mean Vol: {stats['mean']:.2%}")
    logger.info(f"  Percentile Rank: {stats['percentile_rank']:.1f}%")
    logger.info(f"  Regime: {stats['regime']}")


def example_volatility_cone():
    """Example: Volatility cone analysis."""
    logger.info("\n" + "=" * 60)
    logger.info("Example: Volatility Cone")
    logger.info("=" * 60)

    data = load_sample_data()

    vol_analyzer = RealizedVolatility()

    # Calculate volatility cone
    cone = vol_analyzer.calculate_cone(data, windows=[10, 20, 30, 60, 90])

    logger.info(f"\nVolatility Cone:")
    logger.info(f"\n{cone.to_string()}")

    # Identify if current volatility is extreme
    for _, row in cone.iterrows():
        window = int(row['window'])
        current = row['current']
        p10 = row['p10']
        p90 = row['p90']

        if current < p10:
            level = "VERY LOW"
        elif current > p90:
            level = "VERY HIGH"
        else:
            level = "NORMAL"

        logger.info(f"\n{window}-day window: Current vol {current:.2%} is {level}")


def example_volatility_clustering():
    """Example: Volatility clustering analysis."""
    logger.info("\n" + "=" * 60)
    logger.info("Example: Volatility Clustering")
    logger.info("=" * 60)

    data = load_sample_data()

    clustering = VolatilityClustering()

    # Calculate autocorrelation
    acf = clustering.calculate_autocorrelation(data, max_lag=10)

    logger.info(f"\nAutocorrelation of Squared Returns:")
    logger.info(f"\n{acf.to_string()}")

    # Ljung-Box test
    lb_test = clustering.ljung_box_test(data, lags=10)

    logger.info(f"\nLjung-Box Test:")
    logger.info(f"  Statistic: {lb_test['statistic']:.2f}")
    logger.info(f"  P-value: {lb_test['p_value']:.4f}")
    logger.info(f"  Significant: {lb_test['significant']}")

    if lb_test['significant']:
        logger.info(f"  -> Strong evidence of volatility clustering")

    # Volatility persistence
    persistence = clustering.calculate_volatility_persistence(data, window=20)

    logger.info(f"\nVolatility Persistence:")
    logger.info(f"  Persistence coefficient: {persistence:.3f}")

    if persistence > 0.7:
        logger.info(f"  -> High persistence: volatility shocks persist")
    elif persistence > 0.4:
        logger.info(f"  -> Moderate persistence")
    else:
        logger.info(f"  -> Low persistence: volatility mean-reverts quickly")


def example_regime_analysis():
    """Example: Volatility regime analysis."""
    logger.info("\n" + "=" * 60)
    logger.info("Example: Volatility Regime Analysis")
    logger.info("=" * 60)

    data = load_sample_data()

    vol_analyzer = RealizedVolatility()

    # Analyze regimes
    regime_df = vol_analyzer.analyze_vol_regime(
        data,
        window=20,
        low_threshold=0.15,
        high_threshold=0.30,
    )

    # Count regime occurrences
    regime_counts = regime_df['regime'].value_counts()

    logger.info(f"\nVolatility Regime Distribution:")
    for regime, count in regime_counts.items():
        pct = count / len(regime_df) * 100
        logger.info(f"  {regime}: {count} days ({pct:.1f}%)")

    # Current regime
    current_regime = regime_df['regime'].iloc[-1]
    current_vol = regime_df['volatility'].iloc[-1]

    logger.info(f"\nCurrent State:")
    logger.info(f"  Volatility: {current_vol:.2%}")
    logger.info(f"  Regime: {current_regime.upper()}")


def example_garch_forecasting():
    """Example: GARCH-like volatility forecasting."""
    logger.info("\n" + "=" * 60)
    logger.info("Example: GARCH-like Forecasting")
    logger.info("=" * 60)

    data = load_sample_data()

    clustering = VolatilityClustering()

    # Calculate GARCH-like volatility
    garch_vol = clustering.calculate_garch_like_vol(data, alpha=0.1, beta=0.85)

    # Compare with realized volatility
    vol_analyzer = RealizedVolatility()
    realized_vol = vol_analyzer.calculate_close_to_close(data, window=20)

    comparison = pd.DataFrame({
        'GARCH': garch_vol,
        'Realized': realized_vol,
    })

    logger.info(f"\nGARCH vs Realized Volatility (last 10 days):")
    logger.info(f"\n{comparison.tail(10).to_string()}")

    # Calculate forecast error
    comparison_clean = comparison.dropna()
    mae = (comparison_clean['GARCH'] - comparison_clean['Realized']).abs().mean()

    logger.info(f"\nMean Absolute Error: {mae:.4f}")


if __name__ == "__main__":
    logger.info("Futures Research Platform - Volatility Analysis Examples")
    logger.info("=" * 60)

    # Run examples
    example_volatility_estimators()
    example_volatility_cone()
    example_volatility_clustering()
    example_regime_analysis()
    example_garch_forecasting()

    logger.info("\n" + "=" * 60)
    logger.info("Examples completed successfully!")
    logger.info("=" * 60)
