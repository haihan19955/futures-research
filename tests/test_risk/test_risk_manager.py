"""Tests for risk management."""
import pytest
import pandas as pd
import numpy as np

from risk import RiskManager, PositionSizer


class TestPositionSizer:
    """Tests for PositionSizer class."""

    def test_initialization(self):
        """Test position sizer initialization."""
        sizer = PositionSizer(
            method='fixed_fraction',
            risk_per_trade=0.02,
        )

        assert sizer.method.value == 'fixed_fraction'
        assert sizer.risk_per_trade == 0.02

    def test_fixed_size(self):
        """Test fixed position sizing."""
        sizer = PositionSizer(method='fixed')

        size = sizer.calculate_size(
            signal=1.0,
            capital=100000.0,
            price=4500.0,
        )

        assert size > 0
        assert abs(size) <= sizer.max_position_size

    def test_fixed_fraction_size(self):
        """Test fixed fraction position sizing."""
        sizer = PositionSizer(method='fixed_fraction', risk_per_trade=0.02)

        size = sizer.calculate_size(
            signal=1.0,
            capital=100000.0,
            price=4500.0,
            stop_loss=4400.0,
            contract_multiplier=50.0,
        )

        assert size > 0
        # Risk should be approximately 2% of capital
        risk = abs(size) * (4500.0 - 4400.0) * 50.0
        assert risk <= 100000.0 * 0.02 * 1.1  # Allow 10% tolerance

    def test_volatility_target_size(self, sample_ohlcv_data):
        """Test volatility targeting position sizing."""
        sizer = PositionSizer(
            method='volatility_target',
            target_volatility=0.15,
            lookback_period=20,
        )

        size = sizer.calculate_size(
            signal=1.0,
            capital=100000.0,
            price=4500.0,
            data=sample_ohlcv_data,
            contract_multiplier=50.0,
        )

        assert size != 0

    def test_atr_size(self, sample_ohlcv_data):
        """Test ATR-based position sizing."""
        sizer = PositionSizer(
            method='atr',
            risk_per_trade=0.02,
            lookback_period=14,
        )

        size = sizer.calculate_size(
            signal=1.0,
            capital=100000.0,
            price=4500.0,
            data=sample_ohlcv_data,
            contract_multiplier=50.0,
        )

        assert size > 0

    def test_max_position_limit(self, sample_ohlcv_data):
        """Test maximum position size limit."""
        sizer = PositionSizer(
            method='volatility_target',
            max_position_size=5.0,
        )

        size = sizer.calculate_size(
            signal=1.0,
            capital=1000000.0,  # Large capital
            price=100.0,
            data=sample_ohlcv_data,
        )

        assert abs(size) <= 5.0

    def test_zero_signal(self):
        """Test zero signal returns zero size."""
        sizer = PositionSizer()

        size = sizer.calculate_size(
            signal=0.0,
            capital=100000.0,
            price=4500.0,
        )

        assert size == 0.0

    def test_short_signal(self):
        """Test short signal returns negative size."""
        sizer = PositionSizer(method='fixed')

        size = sizer.calculate_size(
            signal=-1.0,
            capital=100000.0,
            price=4500.0,
        )

        assert size < 0


class TestRiskManager:
    """Tests for RiskManager class."""

    def test_initialization(self):
        """Test risk manager initialization."""
        risk_mgr = RiskManager(
            max_position_size=10.0,
            max_portfolio_leverage=2.0,
            max_drawdown=0.20,
        )

        assert risk_mgr.max_position_size == 10.0
        assert risk_mgr.max_portfolio_leverage == 2.0
        assert risk_mgr.max_drawdown == 0.20

    def test_check_position_limit(self):
        """Test position limit checking."""
        risk_mgr = RiskManager(max_position_size=5.0)

        is_valid, adjusted = risk_mgr.check_position_limit(
            symbol='ES',
            proposed_size=3.0,
            current_positions={'NQ': 2.0},
        )

        assert is_valid
        assert adjusted == 3.0

    def test_position_limit_exceeded(self):
        """Test position limit exceeded."""
        risk_mgr = RiskManager(max_position_size=5.0)

        is_valid, adjusted = risk_mgr.check_position_limit(
            symbol='ES',
            proposed_size=10.0,
            current_positions={},
        )

        assert not is_valid
        assert adjusted == 5.0

    def test_check_leverage(self):
        """Test leverage checking."""
        risk_mgr = RiskManager(max_portfolio_leverage=2.0)

        positions_value = {'ES': 100000.0, 'NQ': 50000.0}

        is_valid, msg = risk_mgr.check_leverage(
            portfolio_value=100000.0,
            positions_value=positions_value,
            proposed_trade_value=10000.0,
        )

        assert isinstance(is_valid, bool)
        assert isinstance(msg, str)

    def test_check_concentration(self):
        """Test concentration limit checking."""
        risk_mgr = RiskManager(max_concentration=0.30)

        is_valid, msg = risk_mgr.check_concentration(
            symbol='ES',
            proposed_value=25000.0,
            portfolio_value=100000.0,
        )

        assert is_valid  # 25% is below 30% limit

    def test_concentration_exceeded(self):
        """Test concentration limit exceeded."""
        risk_mgr = RiskManager(max_concentration=0.30)

        is_valid, msg = risk_mgr.check_concentration(
            symbol='ES',
            proposed_value=40000.0,
            portfolio_value=100000.0,
        )

        assert not is_valid  # 40% exceeds 30% limit

    def test_update_drawdown(self):
        """Test drawdown tracking."""
        risk_mgr = RiskManager()

        # Set peak
        dd1 = risk_mgr.update_drawdown(100000.0)
        assert dd1 == 0.0

        # Drop in value
        dd2 = risk_mgr.update_drawdown(90000.0)
        assert dd2 < 0
        assert dd2 == -0.1  # 10% drawdown

    def test_drawdown_scalar(self):
        """Test drawdown position scaling."""
        risk_mgr = RiskManager(
            max_drawdown=0.20,
            drawdown_scaling=True,
        )

        risk_mgr.update_drawdown(100000.0)
        risk_mgr.update_drawdown(90000.0)  # 10% drawdown

        scalar = risk_mgr.get_drawdown_scalar()

        assert 0 <= scalar <= 1
        assert scalar < 1.0  # Should reduce positions

    def test_should_halt_trading(self):
        """Test trading halt check."""
        risk_mgr = RiskManager(max_drawdown=0.20)

        risk_mgr.update_drawdown(100000.0)
        risk_mgr.update_drawdown(90000.0)

        should_halt, reason = risk_mgr.should_halt_trading()

        assert not should_halt  # 10% < 20%

    def test_halt_at_max_drawdown(self):
        """Test trading halts at max drawdown."""
        risk_mgr = RiskManager(max_drawdown=0.20)

        risk_mgr.update_drawdown(100000.0)
        risk_mgr.update_drawdown(79000.0)  # 21% drawdown

        should_halt, reason = risk_mgr.should_halt_trading()

        assert should_halt

    def test_adjust_position_for_risk(self):
        """Test risk-adjusted position sizing."""
        risk_mgr = RiskManager(
            drawdown_scaling=True,
            volatility_scaling=True,
        )

        risk_mgr.update_drawdown(100000.0)
        risk_mgr.update_drawdown(90000.0)

        adjusted = risk_mgr.adjust_position_for_risk(
            proposed_size=10.0,
            current_volatility=0.20,
            target_volatility=0.15,
        )

        # Should be scaled down due to drawdown and high volatility
        assert adjusted < 10.0

    def test_no_scaling(self):
        """Test with scaling disabled."""
        risk_mgr = RiskManager(
            drawdown_scaling=False,
            volatility_scaling=False,
        )

        adjusted = risk_mgr.adjust_position_for_risk(
            proposed_size=10.0,
            current_volatility=0.20,
            target_volatility=0.15,
        )

        assert adjusted == 10.0  # No scaling applied
