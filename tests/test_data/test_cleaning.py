"""Tests for data cleaning utilities."""
import pytest
import pandas as pd
import numpy as np

from data.cleaning.validators import DataValidator
from data.cleaning.cleaners import DataCleaner


class TestDataValidator:
    """Tests for data validator."""

    def test_valid_data(self, sample_ohlcv_data):
        """Test validation of clean data."""
        validator = DataValidator()
        is_valid, issues = validator.validate(sample_ohlcv_data)

        assert is_valid is True
        assert len(issues) == 0

    def test_missing_values_detection(self, sample_ohlcv_data):
        """Test detection of missing values."""
        df = sample_ohlcv_data.copy()
        df.loc[df.index[5:10], 'close'] = np.nan

        validator = DataValidator(check_missing=True)
        is_valid, issues = validator.validate(df)

        assert is_valid is False
        assert any('missing values' in issue.lower() for issue in issues)

    def test_price_spike_detection(self, sample_ohlcv_data):
        """Test detection of price spikes."""
        df = sample_ohlcv_data.copy()

        # Create a massive spike
        df.loc[df.index[50], 'close'] = df.loc[df.index[49], 'close'] * 2

        validator = DataValidator(
            check_spikes=True,
            spike_threshold_std=3.0
        )
        is_valid, issues = validator.validate(df)

        assert is_valid is False
        assert any('spike' in issue.lower() for issue in issues)

    def test_ohlc_consistency(self):
        """Test OHLC consistency checking."""
        # Create inconsistent OHLC data
        df = pd.DataFrame({
            'open': [100, 101, 102],
            'high': [105, 106, 107],
            'low': [98, 99, 100],
            'close': [103, 104, 105],
            'volume': [1000, 1100, 1200],
        }, index=pd.date_range('2023-01-01', periods=3, freq='D'))

        # Make high < low for one row
        df.loc[df.index[1], 'high'] = 95

        validator = DataValidator()
        issues = validator.check_ohlc_consistency(df)

        assert len(issues) > 0
        assert any('High < Low' in issue for issue in issues)


class TestDataCleaner:
    """Tests for data cleaner."""

    def test_remove_duplicates(self):
        """Test removal of duplicate timestamps."""
        df = pd.DataFrame({
            'open': [100, 101, 102, 103],
            'high': [105, 106, 107, 108],
            'low': [98, 99, 100, 101],
            'close': [103, 104, 105, 106],
            'volume': [1000, 1100, 1200, 1300],
        }, index=pd.DatetimeIndex([
            '2023-01-01', '2023-01-02', '2023-01-02', '2023-01-03'
        ]))

        cleaner = DataCleaner()
        cleaned = cleaner._remove_duplicates(df)

        assert len(cleaned) == 3  # One duplicate removed
        assert not cleaned.index.duplicated().any()

    def test_forward_fill_missing(self):
        """Test forward fill of missing values."""
        df = pd.DataFrame({
            'open': [100, np.nan, np.nan, 103],
            'high': [105, np.nan, np.nan, 108],
            'low': [98, np.nan, np.nan, 101],
            'close': [103, np.nan, np.nan, 106],
            'volume': [1000, 1100, 1200, 1300],
        }, index=pd.date_range('2023-01-01', periods=4, freq='D'))

        cleaner = DataCleaner(fill_method='forward', max_consecutive_missing=5)
        cleaned = cleaner._handle_missing_values(df)

        assert cleaned['close'].iloc[1] == 103  # Forward filled
        assert cleaned['close'].iloc[2] == 103  # Forward filled

    def test_interpolate_missing(self):
        """Test interpolation of missing values."""
        df = pd.DataFrame({
            'open': [100, np.nan, 102],
            'high': [105, np.nan, 107],
            'low': [98, np.nan, 100],
            'close': [100, np.nan, 102],
            'volume': [1000, 1100, 1200],
        }, index=pd.date_range('2023-01-01', periods=3, freq='D'))

        cleaner = DataCleaner(fill_method='interpolate')
        cleaned = cleaner._handle_missing_values(df)

        # Should interpolate to 101 (midpoint between 100 and 102)
        assert abs(cleaned['close'].iloc[1] - 101.0) < 0.01

    def test_outlier_removal_zscore(self, sample_ohlcv_data):
        """Test outlier removal using z-score method."""
        df = sample_ohlcv_data.copy()

        # Add extreme outlier
        df.loc[df.index[50], 'close'] = df['close'].mean() + 10 * df['close'].std()

        cleaner = DataCleaner(
            remove_outliers=True,
            outlier_method='zscore',
            outlier_threshold=3.0
        )

        cleaned = cleaner._remove_outliers(df)

        # Outlier should be removed
        assert len(cleaned) < len(df)

    def test_resample_data(self, sample_ohlcv_data):
        """Test data resampling."""
        cleaner = DataCleaner()

        # Resample daily data to weekly
        resampled = cleaner.resample_data(sample_ohlcv_data, '1W')

        assert len(resampled) < len(sample_ohlcv_data)
        assert resampled.index.freq is not None or len(resampled) > 0
