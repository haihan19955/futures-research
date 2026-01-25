"""Tests for utils module."""
import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path

from utils import date_utils, math_utils, io_utils


class TestDateUtils:
    """Tests for date utilities."""

    def test_get_contract_month_code(self):
        """Test month code conversion."""
        assert date_utils.get_contract_month_code(1) == 'F'
        assert date_utils.get_contract_month_code(3) == 'H'
        assert date_utils.get_contract_month_code(12) == 'Z'

        with pytest.raises(ValueError):
            date_utils.get_contract_month_code(13)

    def test_parse_contract_symbol(self):
        """Test contract symbol parsing."""
        root, month, year = date_utils.parse_contract_symbol('ESH23')
        assert root == 'ES'
        assert month == 3
        assert year == 2023

        root, month, year = date_utils.parse_contract_symbol('ES')
        assert root == 'ES'
        assert month is None
        assert year is None

        root, month, year = date_utils.parse_contract_symbol('CLZ2023')
        assert root == 'CL'
        assert month == 12
        assert year == 2023

    def test_trading_days(self):
        """Test trading days calculation."""
        start = datetime(2023, 1, 2)  # Monday
        end = datetime(2023, 1, 6)    # Friday

        trading_days = date_utils.get_trading_days(start, end)

        assert len(trading_days) == 5  # Monday to Friday
        assert all(d.weekday() < 5 for d in trading_days)

    def test_is_trading_day(self):
        """Test trading day check."""
        monday = datetime(2023, 1, 2)
        saturday = datetime(2023, 1, 7)

        assert date_utils.is_trading_day(monday) is True
        assert date_utils.is_trading_day(saturday) is False


class TestMathUtils:
    """Tests for math utilities."""

    def test_rolling_window(self):
        """Test rolling window creation."""
        arr = np.array([1, 2, 3, 4, 5])
        windows = math_utils.rolling_window(arr, 3)

        assert windows.shape == (3, 3)
        assert np.array_equal(windows[0], [1, 2, 3])
        assert np.array_equal(windows[2], [3, 4, 5])

    def test_exponential_weights(self):
        """Test exponential weight generation."""
        weights = math_utils.exponential_weights(5, 0.5)

        assert len(weights) == 5
        assert abs(weights.sum() - 1.0) < 1e-10
        assert weights[-1] > weights[0]  # Most recent has highest weight

    def test_zscore(self):
        """Test z-score calculation."""
        data = pd.Series([1, 2, 3, 4, 5])
        z = math_utils.zscore(data)

        assert abs(z.mean()) < 1e-10  # Mean should be ~0
        assert abs(z.std() - 1.0) < 1e-10  # Std should be ~1

    def test_calculate_returns(self):
        """Test returns calculation."""
        prices = pd.Series([100, 110, 105, 115])

        # Simple returns
        simple_returns = math_utils.calculate_returns(prices, method='simple')
        assert abs(simple_returns.iloc[1] - 0.10) < 1e-10  # 10% return

        # Log returns
        log_returns = math_utils.calculate_returns(prices, method='log')
        assert not log_returns.isna().all()

    def test_calculate_sharpe_ratio(self):
        """Test Sharpe ratio calculation."""
        # Positive returns should give positive Sharpe
        returns = pd.Series([0.01, 0.02, 0.01, 0.015, 0.02])
        sharpe = math_utils.calculate_sharpe_ratio(returns)

        assert sharpe > 0

        # Zero returns should give 0 Sharpe
        returns_zero = pd.Series([0.0] * 10)
        sharpe_zero = math_utils.calculate_sharpe_ratio(returns_zero)
        assert sharpe_zero == 0.0

    def test_calculate_max_drawdown(self):
        """Test max drawdown calculation."""
        # Equity curve with known drawdown
        equity = np.array([100, 110, 105, 115, 90, 100])
        max_dd = math_utils.calculate_max_drawdown(equity)

        # Maximum drawdown is from 115 to 90 = 21.7%
        assert max_dd > 0.2
        assert max_dd < 0.25


class TestIOUtils:
    """Tests for I/O utilities."""

    def test_ensure_dir(self, temp_dir):
        """Test directory creation."""
        new_dir = temp_dir / "test" / "nested" / "dir"
        result = io_utils.ensure_dir(new_dir)

        assert new_dir.exists()
        assert new_dir.is_dir()

    def test_save_load_pickle(self, temp_dir):
        """Test pickle save/load."""
        data = {'key': 'value', 'number': 42}
        file_path = temp_dir / "test.pkl"

        io_utils.save_pickle(data, file_path)
        assert file_path.exists()

        loaded_data = io_utils.load_pickle(file_path)
        assert loaded_data == data

    def test_save_load_json(self, temp_dir):
        """Test JSON save/load."""
        data = {'key': 'value', 'number': 42}
        file_path = temp_dir / "test.json"

        io_utils.save_json(data, file_path)
        assert file_path.exists()

        loaded_data = io_utils.load_json(file_path)
        assert loaded_data == data

    def test_file_not_found(self, temp_dir):
        """Test file not found errors."""
        file_path = temp_dir / "nonexistent.pkl"

        with pytest.raises(FileNotFoundError):
            io_utils.load_pickle(file_path)

        with pytest.raises(FileNotFoundError):
            io_utils.load_json(file_path)
