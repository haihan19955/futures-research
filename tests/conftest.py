"""Pytest fixtures and configuration."""
import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
import tempfile


@pytest.fixture
def sample_ohlcv_data():
    """Create sample OHLCV data for testing."""
    np.random.seed(42)

    # Generate 100 days of data
    dates = pd.date_range(start='2023-01-01', periods=100, freq='D')

    # Generate realistic price data
    close_prices = 100 * np.exp(np.cumsum(np.random.randn(100) * 0.02))
    high_prices = close_prices * (1 + np.random.uniform(0, 0.02, 100))
    low_prices = close_prices * (1 - np.random.uniform(0, 0.02, 100))
    open_prices = close_prices * (1 + np.random.uniform(-0.01, 0.01, 100))

    # Generate volume
    volume = np.random.randint(1000, 10000, 100)

    df = pd.DataFrame({
        'open': open_prices,
        'high': high_prices,
        'low': low_prices,
        'close': close_prices,
        'volume': volume,
    }, index=dates)

    return df


@pytest.fixture
def sample_ohlcv_with_oi():
    """Create sample OHLCV data with open interest."""
    np.random.seed(42)

    dates = pd.date_range(start='2023-01-01', periods=100, freq='D')

    close_prices = 100 * np.exp(np.cumsum(np.random.randn(100) * 0.02))
    high_prices = close_prices * (1 + np.random.uniform(0, 0.02, 100))
    low_prices = close_prices * (1 - np.random.uniform(0, 0.02, 100))
    open_prices = close_prices * (1 + np.random.uniform(-0.01, 0.01, 100))
    volume = np.random.randint(1000, 10000, 100)
    open_interest = np.random.randint(5000, 50000, 100)

    df = pd.DataFrame({
        'open': open_prices,
        'high': high_prices,
        'low': low_prices,
        'close': close_prices,
        'volume': volume,
        'open_interest': open_interest,
    }, index=dates)

    return df


@pytest.fixture
def temp_dir():
    """Create temporary directory for testing."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def sample_config_data():
    """Sample configuration data."""
    return {
        'instruments': {
            'ES': {
                'name': 'E-mini S&P 500',
                'exchange': 'CME',
                'multiplier': 50,
                'tick_size': 0.25,
            },
            'NQ': {
                'name': 'E-mini NASDAQ-100',
                'exchange': 'CME',
                'multiplier': 20,
                'tick_size': 0.25,
            },
        }
    }


@pytest.fixture
def mock_contract_data():
    """Create mock contract data for continuous futures testing."""
    np.random.seed(42)

    # ESH23 (March 2023)
    dates_h23 = pd.date_range(start='2023-01-01', end='2023-03-17', freq='D')
    df_h23 = pd.DataFrame({
        'open': 100 + np.random.randn(len(dates_h23)),
        'high': 101 + np.random.randn(len(dates_h23)),
        'low': 99 + np.random.randn(len(dates_h23)),
        'close': 100 + np.random.randn(len(dates_h23)),
        'volume': np.linspace(10000, 1000, len(dates_h23)).astype(int),  # Decreasing volume
        'open_interest': np.linspace(50000, 5000, len(dates_h23)).astype(int),
    }, index=dates_h23)

    # ESM23 (June 2023)
    dates_m23 = pd.date_range(start='2023-02-01', end='2023-06-16', freq='D')
    df_m23 = pd.DataFrame({
        'open': 100 + np.random.randn(len(dates_m23)),
        'high': 101 + np.random.randn(len(dates_m23)),
        'low': 99 + np.random.randn(len(dates_m23)),
        'close': 100 + np.random.randn(len(dates_m23)),
        'volume': np.linspace(1000, 10000, len(dates_m23)).astype(int),  # Increasing volume
        'open_interest': np.linspace(5000, 50000, len(dates_m23)).astype(int),
    }, index=dates_m23)

    return {
        'ESH23': df_h23,
        'ESM23': df_m23,
    }
