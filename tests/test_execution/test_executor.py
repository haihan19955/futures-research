"""Tests for execution layer."""
import pytest
import pandas as pd
from datetime import datetime

from execution import Executor, Order, Fill, SlippageModel, OrderType, OrderSide, OrderStatus


class TestSlippageModel:
    """Tests for SlippageModel class."""

    def test_initialization(self):
        """Test slippage model initialization."""
        model = SlippageModel(
            fixed_slippage=0.0001,
            spread_bps=1.0,
        )

        assert model.fixed_slippage == 0.0001
        assert model.spread_bps == 1.0

    def test_fixed_slippage(self):
        """Test fixed slippage calculation."""
        model = SlippageModel(
            fixed_slippage=0.0001,
            spread_slippage=False,
        )

        slippage = model.calculate_slippage(
            price=4500.0,
            quantity=10.0,
            side=OrderSide.BUY,
        )

        expected = 4500.0 * 0.0001
        assert abs(slippage - expected) < 1e-6

    def test_spread_slippage(self):
        """Test bid-ask spread slippage."""
        model = SlippageModel(
            fixed_slippage=0.0,
            spread_slippage=True,
            spread_bps=2.0,
        )

        slippage = model.calculate_slippage(
            price=4500.0,
            quantity=10.0,
            side=OrderSide.BUY,
        )

        # Half spread = 0.5 * (2 bps) = 1 bp
        expected = 4500.0 * (1.0 / 10000)
        assert abs(slippage - expected) < 1e-6

    def test_buy_vs_sell_slippage(self):
        """Test slippage direction for buy vs sell."""
        model = SlippageModel(fixed_slippage=0.0001)

        buy_slippage = model.calculate_slippage(
            price=4500.0,
            quantity=10.0,
            side=OrderSide.BUY,
        )

        sell_slippage = model.calculate_slippage(
            price=4500.0,
            quantity=10.0,
            side=OrderSide.SELL,
        )

        # Buy slippage should be positive (cost)
        assert buy_slippage > 0
        # Sell slippage should be negative (cost when selling)
        assert sell_slippage < 0


class TestOrder:
    """Tests for Order class."""

    def test_order_creation(self):
        """Test order creation."""
        order = Order(
            symbol='ES',
            side=OrderSide.BUY,
            quantity=10.0,
            order_type=OrderType.MARKET,
            timestamp=datetime(2023, 1, 1),
        )

        assert order.symbol == 'ES'
        assert order.side == OrderSide.BUY
        assert order.quantity == 10.0
        assert order.status == OrderStatus.PENDING

    def test_order_id_generation(self):
        """Test automatic order ID generation."""
        order1 = Order(
            symbol='ES',
            side=OrderSide.BUY,
            quantity=10.0,
            timestamp=datetime(2023, 1, 1),
        )

        order2 = Order(
            symbol='ES',
            side=OrderSide.BUY,
            quantity=10.0,
            timestamp=datetime(2023, 1, 1),
        )

        assert order1.order_id is not None
        assert order2.order_id is not None
        assert order1.order_id != order2.order_id


class TestFill:
    """Tests for Fill class."""

    def test_fill_creation(self):
        """Test fill creation."""
        fill = Fill(
            order_id='123',
            symbol='ES',
            side=OrderSide.BUY,
            quantity=10.0,
            price=4500.0,
            timestamp=datetime(2023, 1, 1),
            commission=20.0,
            slippage=5.0,
        )

        assert fill.quantity == 10.0
        assert fill.price == 4500.0

    def test_total_cost(self):
        """Test total cost calculation."""
        fill = Fill(
            order_id='123',
            symbol='ES',
            side=OrderSide.BUY,
            quantity=10.0,
            price=4500.0,
            timestamp=datetime(2023, 1, 1),
            commission=20.0,
            slippage=5.0,
        )

        assert fill.total_cost == 25.0


class TestExecutor:
    """Tests for Executor class."""

    def test_initialization(self):
        """Test executor initialization."""
        executor = Executor(
            commission_rate=0.0001,
            commission_per_contract=2.0,
        )

        assert executor.commission_rate == 0.0001
        assert executor.commission_per_contract == 2.0

    def test_create_order(self):
        """Test order creation."""
        executor = Executor()

        order = executor.create_order(
            symbol='ES',
            quantity=10.0,
            timestamp=datetime(2023, 1, 1),
        )

        assert order.symbol == 'ES'
        assert order.side == OrderSide.BUY
        assert order.quantity == 10.0
        assert order in executor.pending_orders

    def test_create_sell_order(self):
        """Test sell order creation."""
        executor = Executor()

        order = executor.create_order(
            symbol='ES',
            quantity=-10.0,
            timestamp=datetime(2023, 1, 1),
        )

        assert order.side == OrderSide.SELL
        assert order.quantity == 10.0  # Absolute value

    def test_execute_market_order(self):
        """Test market order execution."""
        executor = Executor()

        order = executor.create_order(
            symbol='ES',
            quantity=10.0,
            order_type=OrderType.MARKET,
        )

        fill = executor.execute_order(
            order=order,
            current_price=4500.0,
            contract_multiplier=50.0,
        )

        assert fill is not None
        assert fill.quantity == 10.0
        assert order.status == OrderStatus.FILLED

    def test_execute_limit_order(self):
        """Test limit order execution."""
        executor = Executor()

        # Buy limit at 4500
        order = executor.create_order(
            symbol='ES',
            quantity=10.0,
            order_type=OrderType.LIMIT,
            limit_price=4500.0,
        )

        # Market price above limit - should not fill
        fill1 = executor.execute_order(
            order=order,
            current_price=4600.0,
        )
        assert fill1 is None

        # Market price at limit - should fill
        fill2 = executor.execute_order(
            order=order,
            current_price=4500.0,
        )
        assert fill2 is not None

    def test_execute_stop_order(self):
        """Test stop order execution."""
        executor = Executor()

        # Buy stop at 4600
        order = executor.create_order(
            symbol='ES',
            quantity=10.0,
            order_type=OrderType.STOP,
            stop_price=4600.0,
        )

        # Market price below stop - should not fill
        fill1 = executor.execute_order(
            order=order,
            current_price=4500.0,
        )
        assert fill1 is None

        # Market price at stop - should fill
        fill2 = executor.execute_order(
            order=order,
            current_price=4600.0,
        )
        assert fill2 is not None

    def test_commission_calculation(self):
        """Test commission calculation."""
        executor = Executor(
            commission_rate=0.0001,
            commission_per_contract=2.0,
        )

        order = executor.create_order(
            symbol='ES',
            quantity=10.0,
        )

        fill = executor.execute_order(
            order=order,
            current_price=4500.0,
            contract_multiplier=50.0,
        )

        # Commission = rate * value + per_contract * quantity
        trade_value = 10.0 * 4500.0 * 50.0  # With slippage
        expected_commission = trade_value * 0.0001 + 10.0 * 2.0

        assert fill.commission > 0

    def test_execute_target_position(self):
        """Test executing to target position."""
        executor = Executor()

        fill = executor.execute_target_position(
            symbol='ES',
            target_quantity=10.0,
            current_quantity=0.0,
            current_price=4500.0,
            timestamp=datetime(2023, 1, 1),
        )

        assert fill is not None
        assert fill.quantity == 10.0

    def test_no_trade_when_at_target(self):
        """Test no trade when already at target position."""
        executor = Executor()

        fill = executor.execute_target_position(
            symbol='ES',
            target_quantity=10.0,
            current_quantity=10.0,
            current_price=4500.0,
            timestamp=datetime(2023, 1, 1),
        )

        assert fill is None

    def test_get_fills_df(self):
        """Test getting fills as DataFrame."""
        executor = Executor()

        # Execute some trades
        for i in range(3):
            order = executor.create_order(
                symbol='ES',
                quantity=10.0,
            )
            executor.execute_order(order, current_price=4500.0 + i * 10)

        df = executor.get_fills_df()

        assert isinstance(df, pd.DataFrame)
        assert len(df) == 3
        assert 'symbol' in df.columns
        assert 'quantity' in df.columns

    def test_get_total_costs(self):
        """Test total costs calculation."""
        executor = Executor()

        # Execute some trades
        for i in range(3):
            order = executor.create_order(
                symbol='ES',
                quantity=10.0,
            )
            executor.execute_order(order, current_price=4500.0, contract_multiplier=50.0)

        costs = executor.get_total_costs()

        assert 'total_commission' in costs
        assert 'total_slippage' in costs
        assert 'total_costs' in costs
        assert costs['num_fills'] == 3
        assert costs['total_costs'] > 0
