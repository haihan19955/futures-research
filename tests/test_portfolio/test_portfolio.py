"""Tests for portfolio management."""
import pytest
import pandas as pd
from datetime import datetime

from portfolio import Portfolio, PortfolioPosition, Rebalancer


class TestPortfolioPosition:
    """Tests for PortfolioPosition class."""

    def test_position_creation(self):
        """Test position creation."""
        pos = PortfolioPosition(
            symbol='ES',
            quantity=10.0,
            entry_price=4500.0,
            entry_date=datetime(2023, 1, 1),
            current_price=4550.0,
            contract_multiplier=50.0,
        )

        assert pos.symbol == 'ES'
        assert pos.quantity == 10.0
        assert pos.entry_price == 4500.0

    def test_market_value(self):
        """Test market value calculation."""
        pos = PortfolioPosition(
            symbol='ES',
            quantity=10.0,
            entry_price=4500.0,
            entry_date=datetime(2023, 1, 1),
            current_price=4550.0,
            contract_multiplier=50.0,
        )

        expected_value = 10.0 * 4550.0 * 50.0
        assert pos.market_value == expected_value

    def test_unrealized_pnl(self):
        """Test unrealized P&L calculation."""
        pos = PortfolioPosition(
            symbol='ES',
            quantity=10.0,
            entry_price=4500.0,
            entry_date=datetime(2023, 1, 1),
            current_price=4550.0,
            contract_multiplier=50.0,
        )

        # P&L = 10 * (4550 - 4500) * 50 = 25,000
        expected_pnl = 10.0 * 50.0 * 50.0
        assert pos.unrealized_pnl == expected_pnl

    def test_unrealized_pnl_pct(self):
        """Test unrealized P&L percentage."""
        pos = PortfolioPosition(
            symbol='ES',
            quantity=10.0,
            entry_price=4500.0,
            entry_date=datetime(2023, 1, 1),
            current_price=4550.0,
        )

        expected_pct = (4550.0 - 4500.0) / 4500.0
        assert abs(pos.unrealized_pnl_pct - expected_pct) < 1e-6


class TestPortfolio:
    """Tests for Portfolio class."""

    def test_initialization(self):
        """Test portfolio initialization."""
        portfolio = Portfolio(initial_capital=100000.0, name="Test Portfolio")

        assert portfolio.initial_capital == 100000.0
        assert portfolio.cash == 100000.0
        assert len(portfolio.positions) == 0

    def test_add_position(self):
        """Test adding a position."""
        portfolio = Portfolio(initial_capital=100000.0)

        success = portfolio.add_position(
            symbol='ES',
            quantity=10.0,
            price=4500.0,
            date=datetime(2023, 1, 1),
            contract_multiplier=50.0,
        )

        assert success
        assert 'ES' in portfolio.positions
        assert portfolio.positions['ES'].quantity == 10.0

    def test_update_prices(self):
        """Test updating position prices."""
        portfolio = Portfolio(initial_capital=100000.0)

        portfolio.add_position(
            symbol='ES',
            quantity=10.0,
            price=4500.0,
            date=datetime(2023, 1, 1),
        )

        portfolio.update_prices({'ES': 4600.0})

        assert portfolio.positions['ES'].current_price == 4600.0

    def test_close_position(self):
        """Test closing a position."""
        portfolio = Portfolio(initial_capital=100000.0)

        portfolio.add_position(
            symbol='ES',
            quantity=10.0,
            price=4500.0,
            date=datetime(2023, 1, 1),
            contract_multiplier=1.0,
        )

        initial_cash = portfolio.cash

        realized_pnl = portfolio.close_position(
            symbol='ES',
            price=4600.0,
            date=datetime(2023, 1, 2),
        )

        assert realized_pnl is not None
        assert 'ES' not in portfolio.positions
        # Cash should increase by P&L
        assert portfolio.cash > initial_cash

    def test_total_value(self):
        """Test total portfolio value calculation."""
        portfolio = Portfolio(initial_capital=100000.0)

        portfolio.add_position(
            symbol='ES',
            quantity=10.0,
            price=4500.0,
            date=datetime(2023, 1, 1),
            contract_multiplier=50.0,
        )

        portfolio.update_prices({'ES': 4550.0})

        total_value = portfolio.total_value
        assert total_value > 0

    def test_leverage(self):
        """Test leverage calculation."""
        portfolio = Portfolio(initial_capital=100000.0)

        portfolio.add_position(
            symbol='ES',
            quantity=10.0,
            price=4500.0,
            date=datetime(2023, 1, 1),
            contract_multiplier=50.0,
        )

        portfolio.update_prices({'ES': 4500.0})

        leverage = portfolio.leverage
        assert leverage >= 0

    def test_get_positions_df(self):
        """Test getting positions as DataFrame."""
        portfolio = Portfolio(initial_capital=100000.0)

        portfolio.add_position(
            symbol='ES',
            quantity=10.0,
            price=4500.0,
            date=datetime(2023, 1, 1),
        )

        df = portfolio.get_positions_df()

        assert isinstance(df, pd.DataFrame)
        if len(df) > 0:
            assert 'symbol' in df.columns
            assert 'quantity' in df.columns

    def test_get_trades_df(self):
        """Test getting trades as DataFrame."""
        portfolio = Portfolio(initial_capital=100000.0)

        portfolio.add_position(
            symbol='ES',
            quantity=10.0,
            price=4500.0,
            date=datetime(2023, 1, 1),
        )

        df = portfolio.get_trades_df()

        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0

    def test_record_snapshot(self):
        """Test recording portfolio snapshot."""
        portfolio = Portfolio(initial_capital=100000.0)

        portfolio.record_snapshot(datetime(2023, 1, 1))
        portfolio.record_snapshot(datetime(2023, 1, 2))

        history = portfolio.get_history_df()

        assert isinstance(history, pd.DataFrame)
        assert len(history) == 2

    def test_summary(self):
        """Test portfolio summary generation."""
        portfolio = Portfolio(initial_capital=100000.0)

        portfolio.add_position(
            symbol='ES',
            quantity=10.0,
            price=4500.0,
            date=datetime(2023, 1, 1),
        )

        summary = portfolio.get_summary()

        assert isinstance(summary, str)
        assert 'PORTFOLIO' in summary


class TestRebalancer:
    """Tests for Rebalancer class."""

    def test_initialization(self):
        """Test rebalancer initialization."""
        rebalancer = Rebalancer(method='equal_weight')

        assert rebalancer.method.value == 'equal_weight'

    def test_equal_weight(self):
        """Test equal weight allocation."""
        rebalancer = Rebalancer(method='equal_weight')

        data = {
            'ES': pd.DataFrame({'close': [4500, 4510, 4520]}),
            'NQ': pd.DataFrame({'close': [15000, 15010, 15020]}),
        }

        weights = rebalancer.calculate_weights(data)

        assert len(weights) == 2
        assert abs(weights['ES'] - 0.5) < 0.01
        assert abs(weights['NQ'] - 0.5) < 0.01

    def test_inverse_volatility(self, sample_ohlcv_data):
        """Test inverse volatility weighting."""
        rebalancer = Rebalancer(method='inverse_volatility', lookback_period=20)

        # Create sample data for two instruments
        data = {
            'ES': sample_ohlcv_data.copy(),
            'NQ': sample_ohlcv_data.copy(),
        }

        weights = rebalancer.calculate_weights(data)

        assert len(weights) == 2
        assert abs(sum(weights.values()) - 1.0) < 0.01  # Weights sum to 1

    def test_calculate_turnover(self):
        """Test turnover calculation."""
        rebalancer = Rebalancer()

        current_weights = {'ES': 0.6, 'NQ': 0.4}
        target_weights = {'ES': 0.5, 'NQ': 0.5}

        turnover = rebalancer.calculate_turnover(current_weights, target_weights)

        assert 0 <= turnover <= 2
        assert abs(turnover - 0.1) < 0.01  # Should be 0.1
