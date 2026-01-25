"""Portfolio management implementation."""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from dataclasses import dataclass
from datetime import datetime

from ..utils import get_logger

logger = get_logger(__name__)


@dataclass
class PortfolioPosition:
    """Represents a position in the portfolio."""

    symbol: str
    quantity: float
    entry_price: float
    entry_date: datetime
    current_price: float = 0.0
    contract_multiplier: float = 1.0

    @property
    def market_value(self) -> float:
        """Current market value of position."""
        return self.quantity * self.current_price * self.contract_multiplier

    @property
    def unrealized_pnl(self) -> float:
        """Unrealized profit/loss."""
        return self.quantity * (self.current_price - self.entry_price) * self.contract_multiplier

    @property
    def unrealized_pnl_pct(self) -> float:
        """Unrealized P&L as percentage."""
        if self.entry_price == 0:
            return 0.0
        return (self.current_price - self.entry_price) / self.entry_price


class Portfolio:
    """
    Multi-instrument portfolio manager.

    Tracks positions, cash, and portfolio value across multiple instruments.
    """

    def __init__(
        self,
        initial_capital: float = 100000.0,
        name: str = "Portfolio",
    ):
        """
        Initialize portfolio.

        Args:
            initial_capital: Starting capital
            name: Portfolio name
        """
        self.initial_capital = initial_capital
        self.name = name

        # Current state
        self.cash = initial_capital
        self.positions: Dict[str, PortfolioPosition] = {}

        # History tracking
        self.history: List[Dict] = []
        self.trades: List[Dict] = []

    @property
    def total_value(self) -> float:
        """Total portfolio value (cash + positions)."""
        positions_value = sum(pos.market_value for pos in self.positions.values())
        return self.cash + positions_value

    @property
    def total_unrealized_pnl(self) -> float:
        """Total unrealized P&L across all positions."""
        return sum(pos.unrealized_pnl for pos in self.positions.values())

    @property
    def leverage(self) -> float:
        """Current leverage (gross exposure / total value)."""
        if self.total_value == 0:
            return 0.0
        gross_exposure = sum(abs(pos.market_value) for pos in self.positions.values())
        return gross_exposure / self.total_value

    def update_prices(self, prices: Dict[str, float]) -> None:
        """
        Update current prices for all positions.

        Args:
            prices: Dictionary mapping symbol to current price
        """
        for symbol, price in prices.items():
            if symbol in self.positions:
                self.positions[symbol].current_price = price

    def add_position(
        self,
        symbol: str,
        quantity: float,
        price: float,
        date: datetime,
        contract_multiplier: float = 1.0,
    ) -> bool:
        """
        Add or update a position.

        Args:
            symbol: Instrument symbol
            quantity: Number of contracts (positive for long, negative for short)
            price: Entry price
            date: Entry date
            contract_multiplier: Contract multiplier

        Returns:
            True if position was added successfully
        """
        # Calculate required cash
        position_value = abs(quantity * price * contract_multiplier)

        # Check if we have enough cash (simplified - in real futures, only margin needed)
        if position_value > self.cash:
            logger.warning(f"Insufficient cash to add position: need ${position_value:,.2f}, have ${self.cash:,.2f}")
            return False

        if symbol in self.positions:
            # Update existing position
            existing = self.positions[symbol]
            new_quantity = existing.quantity + quantity

            if new_quantity == 0:
                # Close position
                realized_pnl = quantity * (price - existing.entry_price) * contract_multiplier
                self.cash += realized_pnl

                self.trades.append({
                    'date': date,
                    'symbol': symbol,
                    'action': 'close',
                    'quantity': quantity,
                    'price': price,
                    'realized_pnl': realized_pnl,
                })

                del self.positions[symbol]
            else:
                # Partial fill or increase position
                # Update entry price (weighted average)
                total_cost = (existing.quantity * existing.entry_price +
                            quantity * price)
                existing.quantity = new_quantity
                existing.entry_price = total_cost / new_quantity if new_quantity != 0 else 0
                existing.current_price = price

                self.trades.append({
                    'date': date,
                    'symbol': symbol,
                    'action': 'update',
                    'quantity': quantity,
                    'price': price,
                })
        else:
            # New position
            self.positions[symbol] = PortfolioPosition(
                symbol=symbol,
                quantity=quantity,
                entry_price=price,
                entry_date=date,
                current_price=price,
                contract_multiplier=contract_multiplier,
            )

            self.trades.append({
                'date': date,
                'symbol': symbol,
                'action': 'open',
                'quantity': quantity,
                'price': price,
            })

        # Update cash (deduct for longs, add for shorts)
        # For futures, this would be margin, but simplified here
        # self.cash -= quantity * price * contract_multiplier

        return True

    def close_position(
        self,
        symbol: str,
        price: float,
        date: datetime,
    ) -> Optional[float]:
        """
        Close a position.

        Args:
            symbol: Instrument symbol
            price: Exit price
            date: Exit date

        Returns:
            Realized P&L, or None if position doesn't exist
        """
        if symbol not in self.positions:
            logger.warning(f"Cannot close position: {symbol} not in portfolio")
            return None

        position = self.positions[symbol]

        # Calculate realized P&L
        realized_pnl = position.quantity * (price - position.entry_price) * position.contract_multiplier

        # Update cash
        self.cash += realized_pnl
        self.cash += position.quantity * position.entry_price * position.contract_multiplier

        # Record trade
        self.trades.append({
            'date': date,
            'symbol': symbol,
            'action': 'close',
            'quantity': -position.quantity,
            'price': price,
            'realized_pnl': realized_pnl,
            'entry_price': position.entry_price,
            'holding_period': (date - position.entry_date).days,
        })

        # Remove position
        del self.positions[symbol]

        return realized_pnl

    def rebalance_to_targets(
        self,
        target_weights: Dict[str, float],
        prices: Dict[str, float],
        date: datetime,
        contract_multipliers: Dict[str, float] = None,
    ) -> Dict[str, float]:
        """
        Rebalance portfolio to target weights.

        Args:
            target_weights: Dictionary mapping symbol to target weight
            prices: Current prices for each symbol
            date: Rebalance date
            contract_multipliers: Contract multipliers for each symbol

        Returns:
            Dictionary of trades executed
        """
        if contract_multipliers is None:
            contract_multipliers = {symbol: 1.0 for symbol in target_weights.keys()}

        # Validate weights sum to 1
        total_weight = sum(target_weights.values())
        if not np.isclose(total_weight, 1.0):
            logger.warning(f"Target weights sum to {total_weight:.2%}, normalizing")
            target_weights = {k: v / total_weight for k, v in target_weights.items()}

        # Update current prices
        self.update_prices(prices)

        # Calculate target positions
        trades = {}
        current_value = self.total_value

        for symbol, target_weight in target_weights.items():
            target_value = current_value * target_weight
            price = prices[symbol]
            multiplier = contract_multipliers[symbol]

            # Calculate target quantity (number of contracts)
            target_quantity = target_value / (price * multiplier)

            # Current quantity
            current_quantity = self.positions[symbol].quantity if symbol in self.positions else 0

            # Calculate trade size
            trade_quantity = target_quantity - current_quantity

            if abs(trade_quantity) > 0.01:  # Min threshold
                # Execute trade
                success = self.add_position(
                    symbol=symbol,
                    quantity=trade_quantity,
                    price=price,
                    date=date,
                    contract_multiplier=multiplier,
                )

                if success:
                    trades[symbol] = trade_quantity

        return trades

    def get_positions_df(self) -> pd.DataFrame:
        """Get current positions as DataFrame."""
        if not self.positions:
            return pd.DataFrame()

        positions_data = []
        for symbol, pos in self.positions.items():
            positions_data.append({
                'symbol': symbol,
                'quantity': pos.quantity,
                'entry_price': pos.entry_price,
                'current_price': pos.current_price,
                'market_value': pos.market_value,
                'unrealized_pnl': pos.unrealized_pnl,
                'unrealized_pnl_pct': pos.unrealized_pnl_pct,
                'entry_date': pos.entry_date,
            })

        return pd.DataFrame(positions_data)

    def get_trades_df(self) -> pd.DataFrame:
        """Get trade history as DataFrame."""
        if not self.trades:
            return pd.DataFrame()

        return pd.DataFrame(self.trades)

    def record_snapshot(self, date: datetime) -> None:
        """Record current portfolio state."""
        self.history.append({
            'date': date,
            'cash': self.cash,
            'positions_value': sum(pos.market_value for pos in self.positions.values()),
            'total_value': self.total_value,
            'unrealized_pnl': self.total_unrealized_pnl,
            'leverage': self.leverage,
            'num_positions': len(self.positions),
        })

    def get_history_df(self) -> pd.DataFrame:
        """Get portfolio history as DataFrame."""
        if not self.history:
            return pd.DataFrame()

        df = pd.DataFrame(self.history)
        if 'date' in df.columns:
            df = df.set_index('date')
        return df

    def get_summary(self) -> str:
        """Generate portfolio summary string."""
        lines = [
            "=" * 60,
            f"PORTFOLIO: {self.name}",
            "=" * 60,
            f"Total Value: ${self.total_value:,.2f}",
            f"Cash: ${self.cash:,.2f}",
            f"Positions Value: ${sum(pos.market_value for pos in self.positions.values()):,.2f}",
            f"Unrealized P&L: ${self.total_unrealized_pnl:,.2f}",
            f"Leverage: {self.leverage:.2f}x",
            f"Number of Positions: {len(self.positions)}",
            "",
            "Positions:",
        ]

        if self.positions:
            for symbol, pos in self.positions.items():
                lines.append(
                    f"  {symbol}: {pos.quantity:,.0f} @ ${pos.current_price:.2f} "
                    f"(P&L: ${pos.unrealized_pnl:,.2f}, {pos.unrealized_pnl_pct:.2%})"
                )
        else:
            lines.append("  No positions")

        lines.append("=" * 60)

        return "\n".join(lines)
