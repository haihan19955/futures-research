"""Tests for data loaders."""
import pytest
import pandas as pd
from datetime import datetime

from data.loaders.csv_loader import CSVDataLoader
from data.loaders.base_loader import BaseDataLoader


class TestCSVDataLoader:
    """Tests for CSV data loader."""

    def test_initialization(self, temp_dir):
        """Test loader initialization."""
        loader = CSVDataLoader(data_directory=str(temp_dir))

        assert loader.data_directory == temp_dir
        assert loader.data_directory.exists()

    def test_save_and_load_data(self, temp_dir, sample_ohlcv_data):
        """Test saving and loading CSV data."""
        loader = CSVDataLoader(data_directory=str(temp_dir))

        # Save data
        loader.save_data(sample_ohlcv_data, symbol='ES', resolution='daily')

        # Load data back
        start_date = sample_ohlcv_data.index[0]
        end_date = sample_ohlcv_data.index[-1]

        loaded_data = loader.load_data(
            symbol='ES',
            start_date=start_date,
            end_date=end_date,
            resolution='daily',
        )

        assert len(loaded_data) == len(sample_ohlcv_data)
        assert all(col in loaded_data.columns for col in ['open', 'high', 'low', 'close', 'volume'])

    def test_column_mapping(self, temp_dir):
        """Test column name mapping."""
        # Create CSV with custom column names
        df = pd.DataFrame({
            'Date': ['2023-01-01', '2023-01-02'],
            'Open': [100, 101],
            'High': [102, 103],
            'Low': [99, 100],
            'Close': [101, 102],
            'Volume': [1000, 1100],
        })

        csv_file = temp_dir / "TEST.csv"
        df.to_csv(csv_file, index=False)

        # Load with mapping
        loader = CSVDataLoader(
            data_directory=str(temp_dir),
            column_mapping={'Date': 'date', 'Open': 'open', 'High': 'high',
                          'Low': 'low', 'Close': 'close', 'Volume': 'volume'}
        )

        loaded = loader.load_data(
            symbol='TEST',
            start_date=datetime(2023, 1, 1),
            end_date=datetime(2023, 1, 2),
        )

        assert 'open' in loaded.columns
        assert 'close' in loaded.columns

    def test_file_not_found(self, temp_dir):
        """Test error when file doesn't exist."""
        loader = CSVDataLoader(data_directory=str(temp_dir))

        with pytest.raises(FileNotFoundError):
            loader.load_data(
                symbol='NONEXISTENT',
                start_date=datetime(2023, 1, 1),
                end_date=datetime(2023, 1, 2),
            )

    def test_get_available_symbols(self, temp_dir, sample_ohlcv_data):
        """Test getting available symbols."""
        loader = CSVDataLoader(data_directory=str(temp_dir))

        # Save some data
        loader.save_data(sample_ohlcv_data, 'ES', 'daily')
        loader.save_data(sample_ohlcv_data, 'NQ', 'daily')

        symbols = loader.get_available_symbols()

        assert 'ES' in symbols
        assert 'NQ' in symbols


class TestBaseDataLoader:
    """Tests for base data loader."""

    def test_validate_data_success(self, sample_ohlcv_data):
        """Test data validation with valid data."""
        class DummyLoader(BaseDataLoader):
            def load_data(self, symbol, start_date, end_date, resolution='daily'):
                pass
            def get_available_symbols(self):
                pass
            def get_symbol_metadata(self, symbol):
                pass

        loader = DummyLoader()
        assert loader.validate_data(sample_ohlcv_data) is True

    def test_validate_data_missing_columns(self):
        """Test validation fails with missing columns."""
        class DummyLoader(BaseDataLoader):
            def load_data(self, symbol, start_date, end_date, resolution='daily'):
                pass
            def get_available_symbols(self):
                pass
            def get_symbol_metadata(self, symbol):
                pass

        loader = DummyLoader()

        # DataFrame missing required columns
        df = pd.DataFrame({'close': [100, 101]})
        df.index = pd.DatetimeIndex(['2023-01-01', '2023-01-02'])

        with pytest.raises(ValueError, match="Missing required columns"):
            loader.validate_data(df)

    def test_validate_data_negative_prices(self, sample_ohlcv_data):
        """Test validation fails with negative prices."""
        class DummyLoader(BaseDataLoader):
            def load_data(self, symbol, start_date, end_date, resolution='daily'):
                pass
            def get_available_symbols(self):
                pass
            def get_symbol_metadata(self, symbol):
                pass

        loader = DummyLoader()

        # Add negative price
        df = sample_ohlcv_data.copy()
        df.loc[df.index[0], 'close'] = -100

        with pytest.raises(ValueError, match="Negative prices"):
            loader.validate_data(df)
