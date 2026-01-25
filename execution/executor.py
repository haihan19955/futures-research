"""Execution engine implementation."""
import pandas as pd
import numpy as np
from typing import Optional, List, Dict
from dataclasses import dataclass
from datetime import datetime
from enum import Enum

from ..utils import get_logger

logger = get_logger(__name__)


class OrderType(Enum):
    """Order types."""

    MARKET = "market"
    LIMIT = "limit"
    STOP = "stop"
    STOP_LIMIT = "stop_limit"


class OrderSide(Enum):
    """Order sides."""

    BUY = "buy"
    SELL = "sell"


class OrderStatus(Enum):
    """Order status."""

    PENDING = "pending"
    FILLED = "filled"
    PARTIALLY_FILLED = "partially_filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"


@dataclass
class Order:
    """Trading order."""

    symbol: str
    side: OrderSide
    quantity: float
    order_type: OrderType = OrderType.MARKET
    limit_price: Optional[float] = None
    stop_price: Optional[float] = None
    timestamp: datetime = None
    order_id: str = None
    status: OrderStatus = OrderStatus.PENDING

    def __post_init__(self):
        """Initialize order ID and timestamp."""
        if self.order_id is None:
            self.order_id = f"{self.symbol}_{self.timestamp}_{np.random.randint(10000)}"
        if self.timestamp is None:
            self.timestamp = datetime.now()


@dataclass
class Fill:
    """Order fill (execution)."""

    order_id: str
    symbol: str
    side: OrderSide
    quantity: float
    price: float
    timestamp: datetime
    commission: float = 0.0
    slippage: float = 0.0

    @property
    def total_cost(self) -> float:
        """Total cost including commission and slippage."""
        return self.commission + abs(self.slippage)


class SlippageModel:
    """
    Slippage model for realistic execution simulation.

    Models market impact and bid-ask spread effects.
    """

    def __init__(
        self,
        fixed_slippage: float = 0.0001,  # 1 basis point
        volume_slippage: float = 0.0,    # Slippage based on volume
        spread_slippage: bool = True,     # Add bid-ask spread
        spread_bps: float = 1.0,          # Spread in basis points
    ):
        """
        Initialize slippage model.

        Args:
            fixed_slippage: Fixed slippage as fraction of price
            volume_slippage: Volume-based slippage coefficient
            spread_slippage: Include bid-ask spread
            spread_bps: Spread width in basis points
        """
        self.fixed_slippage = fixed_slippage
        self.volume_slippage = volume_slippage
        self.spread_slippage = spread_slippage
        self.spread_bps = spread_bps

    def calculate_slippage(
        self,
        price: float,
        quantity: float,
        side: OrderSide,
        volume: Optional[float] = None,
    ) -> float:
        """
        Calculate slippage for an order.

        Args:
            price: Reference price
            quantity: Order quantity
            side: Buy or sell
            volume: Market volume (for volume-based slippage)

        Returns:
            Slippage amount (positive = cost, negative = benefit)
        """
        total_slippage = 0.0

        # Fixed slippage
        fixed = price * self.fixed_slippage
        total_slippage += fixed

        # Spread slippage (cross the spread)
        if self.spread_slippage:
            spread = price * (self.spread_bps / 10000)  # Convert bps to fraction
            total_slippage += spread / 2  # Half spread

        # Volume-based slippage (market impact)
        if self.volume_slippage > 0 and volume is not None and volume > 0:
            impact_factor = abs(quantity) / volume
            impact = price * self.volume_slippage * impact_factor
            total_slippage += impact

        # Direction matters
        if side == OrderSide.BUY:
            return total_slippage  # Pay slippage when buying
        else:
            return -total_slippage  # Receive when selling (worse price)


class Executor:
    """
    Order execution engine.

    Handles order generation, execution simulation, and fill reporting.
    """

    def __init__(
        self,
        commission_rate: float = 0.0001,  # 1 basis point
        commission_per_contract: float = 2.0,  # $2 per contract
        slippage_model: Optional[SlippageModel] = None,
        use_bid_ask: bool = False,
    ):
        """
        Initialize executor.

        Args:
            commission_rate: Commission as fraction of trade value
            commission_per_contract: Fixed commission per contract
            slippage_model: Slippage model (default: fixed 1bp)
            use_bid_ask: Use bid/ask prices if available
        """
        self.commission_rate = commission_rate
        self.commission_per_contract = commission_per_contract
        self.use_bid_ask = use_bid_ask

        if slippage_model is None:
            self.slippage_model = SlippageModel()
        else:
            self.slippage_model = slippage_model

        # Order tracking
        self.pending_orders: List[Order] = []
        self.filled_orders: List[Fill] = []

    def create_order(
        self,
        symbol: str,
        quantity: float,
        order_type: OrderType = OrderType.MARKET,
        limit_price: Optional[float] = None,
        stop_price: Optional[float] = None,
        timestamp: Optional[datetime] = None,
    ) -> Order:
        """
        Create a trading order.

        Args:
            symbol: Instrument symbol
            quantity: Order quantity (positive = buy, negative = sell)
            order_type: Order type
            limit_price: Limit price (for limit orders)
            stop_price: Stop price (for stop orders)
            timestamp: Order timestamp

        Returns:
            Order object
        """
        if quantity == 0:
            raise ValueError("Order quantity cannot be zero")

        side = OrderSide.BUY if quantity > 0 else OrderSide.SELL
        abs_quantity = abs(quantity)

        order = Order(
            symbol=symbol,
            side=side,
            quantity=abs_quantity,
            order_type=order_type,
            limit_price=limit_price,
            stop_price=stop_price,
            timestamp=timestamp or datetime.now(),
        )

        self.pending_orders.append(order)

        return order

    def execute_order(
        self,
        order: Order,
        current_price: float,
        current_data: Optional[pd.Series] = None,
        contract_multiplier: float = 1.0,
    ) -> Optional[Fill]:
        """
        Execute an order.

        Args:
            order: Order to execute
            current_price: Current market price
            current_data: Current market data (for bid/ask)
            contract_multiplier: Contract multiplier

        Returns:
            Fill object if order executed, None otherwise
        """
        # Check if order can be filled
        can_fill, fill_price = self._can_fill_order(order, current_price, current_data)

        if not can_fill:
            return None

        # Calculate slippage
        volume = current_data.get('volume') if current_data is not None else None
        slippage = self.slippage_model.calculate_slippage(
            price=fill_price,
            quantity=order.quantity,
            side=order.side,
            volume=volume,
        )

        # Adjust fill price for slippage
        if order.side == OrderSide.BUY:
            actual_fill_price = fill_price + abs(slippage)
        else:
            actual_fill_price = fill_price - abs(slippage)

        # Calculate commission
        trade_value = order.quantity * actual_fill_price * contract_multiplier
        commission = (trade_value * self.commission_rate +
                     order.quantity * self.commission_per_contract)

        # Create fill
        fill = Fill(
            order_id=order.order_id,
            symbol=order.symbol,
            side=order.side,
            quantity=order.quantity,
            price=actual_fill_price,
            timestamp=order.timestamp,
            commission=commission,
            slippage=abs(slippage) * order.quantity * contract_multiplier,
        )

        # Update order status
        order.status = OrderStatus.FILLED

        # Track fill
        self.filled_orders.append(fill)

        # Remove from pending
        if order in self.pending_orders:
            self.pending_orders.remove(order)

        return fill

    def _can_fill_order(
        self,
        order: Order,
        current_price: float,
        current_data: Optional[pd.Series] = None,
    ) -> tuple[bool, float]:
        """
        Check if order can be filled and at what price.

        Args:
            order: Order to check
            current_price: Current market price
            current_data: Current market data

        Returns:
            Tuple of (can_fill, fill_price)
        """
        if order.order_type == OrderType.MARKET:
            # Market orders always fill at current price
            if self.use_bid_ask and current_data is not None:
                if order.side == OrderSide.BUY and 'ask' in current_data:
                    fill_price = current_data['ask']
                elif order.side == OrderSide.SELL and 'bid' in current_data:
                    fill_price = current_data['bid']
                else:
                    fill_price = current_price
            else:
                fill_price = current_price

            return True, fill_price

        elif order.order_type == OrderType.LIMIT:
            # Limit orders fill only if price is favorable
            if order.limit_price is None:
                raise ValueError("Limit order requires limit_price")

            if order.side == OrderSide.BUY:
                # Buy limit: fill if market price <= limit price
                if current_price <= order.limit_price:
                    return True, min(current_price, order.limit_price)
            else:
                # Sell limit: fill if market price >= limit price
                if current_price >= order.limit_price:
                    return True, max(current_price, order.limit_price)

            return False, 0.0

        elif order.order_type == OrderType.STOP:
            # Stop orders trigger when price crosses stop level
            if order.stop_price is None:
                raise ValueError("Stop order requires stop_price")

            if order.side == OrderSide.BUY:
                # Buy stop: trigger if price >= stop price
                if current_price >= order.stop_price:
                    return True, current_price
            else:
                # Sell stop: trigger if price <= stop price
                if current_price <= order.stop_price:
                    return True, current_price

            return False, 0.0

        else:
            raise ValueError(f"Unsupported order type: {order.order_type}")

    def execute_target_position(
        self,
        symbol: str,
        target_quantity: float,
        current_quantity: float,
        current_price: float,
        timestamp: datetime,
        current_data: Optional[pd.Series] = None,
        contract_multiplier: float = 1.0,
    ) -> Optional[Fill]:
        """
        Execute trade to reach target position.

        Args:
            symbol: Instrument symbol
            target_quantity: Target position quantity
            current_quantity: Current position quantity
            current_price: Current market price
            timestamp: Execution timestamp
            current_data: Current market data
            contract_multiplier: Contract multiplier

        Returns:
            Fill if trade executed, None otherwise
        """
        trade_quantity = target_quantity - current_quantity

        if abs(trade_quantity) < 0.01:  # Minimum trade size
            return None

        # Create and execute order
        order = self.create_order(
            symbol=symbol,
            quantity=trade_quantity,
            order_type=OrderType.MARKET,
            timestamp=timestamp,
        )

        fill = self.execute_order(
            order=order,
            current_price=current_price,
            current_data=current_data,
            contract_multiplier=contract_multiplier,
        )

        return fill

    def get_fills_df(self) -> pd.DataFrame:
        """Get all fills as DataFrame."""
        if not self.filled_orders:
            return pd.DataFrame()

        fills_data = []
        for fill in self.filled_orders:
            fills_data.append({
                'timestamp': fill.timestamp,
                'symbol': fill.symbol,
                'side': fill.side.value,
                'quantity': fill.quantity,
                'price': fill.price,
                'commission': fill.commission,
                'slippage': fill.slippage,
                'total_cost': fill.total_cost,
            })

        df = pd.DataFrame(fills_data)
        if 'timestamp' in df.columns:
            df = df.set_index('timestamp')

        return df

    def get_total_costs(self) -> Dict[str, float]:
        """Calculate total transaction costs."""
        total_commission = sum(fill.commission for fill in self.filled_orders)
        total_slippage = sum(fill.slippage for fill in self.filled_orders)

        return {
            'total_commission': total_commission,
            'total_slippage': total_slippage,
            'total_costs': total_commission + total_slippage,
            'num_fills': len(self.filled_orders),
        }
