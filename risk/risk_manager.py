"""Risk management implementation."""
import pandas as pd
import numpy as np
from typing import Dict, Optional, Tuple
from enum import Enum

from ..utils import get_logger

logger = get_logger(__name__)


class PositionSizeMethod(Enum):
    """Position sizing methods."""

    FIXED = "fixed"  # Fixed contract size
    FIXED_FRACTION = "fixed_fraction"  # Fixed fraction of capital
    VOLATILITY_TARGET = "volatility_target"  # Target portfolio volatility
    KELLY = "kelly"  # Kelly criterion
    ATR = "atr"  # ATR-based sizing


class PositionSizer:
    """
    Position sizing calculator.

    Determines optimal position size based on various risk metrics.
    """

    def __init__(
        self,
        method: str = "fixed_fraction",
        risk_per_trade: float = 0.02,  # 2% risk per trade
        target_volatility: float = 0.15,  # 15% annual volatility
        lookback_period: int = 20,
        max_position_size: float = 10.0,  # Maximum contracts
    ):
        """
        Initialize position sizer.

        Args:
            method: Position sizing method
            risk_per_trade: Risk per trade as fraction of capital
            target_volatility: Target annual volatility
            lookback_period: Lookback period for volatility calculation
            max_position_size: Maximum position size (contracts)
        """
        self.method = PositionSizeMethod(method)
        self.risk_per_trade = risk_per_trade
        self.target_volatility = target_volatility
        self.lookback_period = lookback_period
        self.max_position_size = max_position_size

    def calculate_size(
        self,
        signal: float,
        capital: float,
        price: float,
        data: pd.DataFrame = None,
        stop_loss: float = None,
        contract_multiplier: float = 1.0,
    ) -> float:
        """
        Calculate position size.

        Args:
            signal: Trading signal (-1 to 1)
            capital: Available capital
            price: Current price
            data: Historical price data (for volatility-based sizing)
            stop_loss: Stop loss price (for fixed fraction)
            contract_multiplier: Contract multiplier

        Returns:
            Position size in contracts
        """
        if signal == 0:
            return 0.0

        if self.method == PositionSizeMethod.FIXED:
            size = self._fixed_size(signal)

        elif self.method == PositionSizeMethod.FIXED_FRACTION:
            size = self._fixed_fraction_size(
                signal, capital, price, stop_loss, contract_multiplier
            )

        elif self.method == PositionSizeMethod.VOLATILITY_TARGET:
            if data is None:
                raise ValueError("VOLATILITY_TARGET requires historical data")
            size = self._volatility_target_size(
                signal, capital, price, data, contract_multiplier
            )

        elif self.method == PositionSizeMethod.ATR:
            if data is None:
                raise ValueError("ATR method requires historical data")
            size = self._atr_size(signal, capital, price, data, contract_multiplier)

        else:
            raise ValueError(f"Unknown position sizing method: {self.method}")

        # Apply maximum position size limit
        size = np.clip(size, -self.max_position_size, self.max_position_size)

        return size

    def _fixed_size(self, signal: float) -> float:
        """Fixed position size."""
        return np.sign(signal) * 1.0

    def _fixed_fraction_size(
        self,
        signal: float,
        capital: float,
        price: float,
        stop_loss: Optional[float],
        contract_multiplier: float,
    ) -> float:
        """
        Fixed fraction position sizing.

        Size position to risk fixed percentage of capital.
        """
        if stop_loss is None:
            # Use default 2% stop
            stop_loss = price * 0.98 if signal > 0 else price * 1.02

        # Calculate risk per contract
        risk_per_contract = abs(price - stop_loss) * contract_multiplier

        if risk_per_contract == 0:
            return self._fixed_size(signal)

        # Calculate position size
        risk_amount = capital * self.risk_per_trade
        size = np.sign(signal) * (risk_amount / risk_per_contract)

        return size

    def _volatility_target_size(
        self,
        signal: float,
        capital: float,
        price: float,
        data: pd.DataFrame,
        contract_multiplier: float,
    ) -> float:
        """
        Volatility targeting position sizing.

        Adjusts position size to target a specific portfolio volatility.
        """
        # Calculate recent volatility
        returns = data['close'].pct_change().dropna()

        if len(returns) >= self.lookback_period:
            recent_returns = returns.iloc[-self.lookback_period:]
            realized_vol = recent_returns.std() * np.sqrt(252)  # Annualized
        else:
            realized_vol = returns.std() * np.sqrt(252)

        if realized_vol == 0:
            return self._fixed_size(signal)

        # Target position based on volatility scaling
        # Position size = (Target Vol / Realized Vol) * Base Position
        vol_scalar = self.target_volatility / realized_vol

        # Base position as percentage of capital
        base_notional = capital * self.risk_per_trade
        target_notional = base_notional * vol_scalar

        # Convert to contracts
        size = np.sign(signal) * (target_notional / (price * contract_multiplier))

        return size

    def _atr_size(
        self,
        signal: float,
        capital: float,
        price: float,
        data: pd.DataFrame,
        contract_multiplier: float,
    ) -> float:
        """
        ATR-based position sizing.

        Uses Average True Range for volatility estimation.
        """
        # Calculate ATR
        high = data['high']
        low = data['low']
        close = data['close']

        tr1 = high - low
        tr2 = abs(high - close.shift())
        tr3 = abs(low - close.shift())

        true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = true_range.rolling(window=self.lookback_period).mean().iloc[-1]

        if pd.isna(atr) or atr == 0:
            return self._fixed_size(signal)

        # Risk amount
        risk_amount = capital * self.risk_per_trade

        # Position size based on ATR stop
        # Typically use 2x ATR as stop distance
        stop_distance = 2 * atr
        risk_per_contract = stop_distance * contract_multiplier

        size = np.sign(signal) * (risk_amount / risk_per_contract)

        return size


class RiskManager:
    """
    Portfolio-level risk manager.

    Monitors and controls portfolio risk through:
    - Position limits
    - Drawdown controls
    - Leverage limits
    - Concentration limits
    """

    def __init__(
        self,
        max_position_size: float = 10.0,
        max_portfolio_leverage: float = 2.0,
        max_drawdown: float = 0.20,  # 20% max drawdown
        max_concentration: float = 0.30,  # 30% max per position
        drawdown_scaling: bool = True,
        volatility_scaling: bool = True,
    ):
        """
        Initialize risk manager.

        Args:
            max_position_size: Maximum position size per instrument
            max_portfolio_leverage: Maximum portfolio leverage
            max_drawdown: Maximum allowed drawdown
            max_concentration: Maximum weight per position
            drawdown_scaling: Scale positions based on drawdown
            volatility_scaling: Scale positions based on volatility
        """
        self.max_position_size = max_position_size
        self.max_portfolio_leverage = max_portfolio_leverage
        self.max_drawdown = max_drawdown
        self.max_concentration = max_concentration
        self.drawdown_scaling = drawdown_scaling
        self.volatility_scaling = volatility_scaling

        # Track state
        self.peak_value = 0.0
        self.current_drawdown = 0.0

    def check_position_limit(
        self,
        symbol: str,
        proposed_size: float,
        current_positions: Dict[str, float],
    ) -> Tuple[bool, float]:
        """
        Check if proposed position size is within limits.

        Args:
            symbol: Instrument symbol
            proposed_size: Proposed position size
            current_positions: Current positions

        Returns:
            Tuple of (is_valid, adjusted_size)
        """
        # Check individual position limit
        if abs(proposed_size) > self.max_position_size:
            logger.warning(
                f"Position size {proposed_size:.2f} exceeds limit {self.max_position_size:.2f}"
            )
            adjusted_size = np.sign(proposed_size) * self.max_position_size
            return False, adjusted_size

        return True, proposed_size

    def check_leverage(
        self,
        portfolio_value: float,
        positions_value: Dict[str, float],
        proposed_trade_value: float,
    ) -> Tuple[bool, str]:
        """
        Check if trade would exceed leverage limit.

        Args:
            portfolio_value: Total portfolio value
            positions_value: Current position values
            proposed_trade_value: Proposed trade value

        Returns:
            Tuple of (is_valid, message)
        """
        if portfolio_value == 0:
            return False, "Portfolio value is zero"

        # Calculate current leverage
        current_gross_exposure = sum(abs(v) for v in positions_value.values())
        current_leverage = current_gross_exposure / portfolio_value

        # Calculate proposed leverage
        proposed_gross_exposure = current_gross_exposure + abs(proposed_trade_value)
        proposed_leverage = proposed_gross_exposure / portfolio_value

        if proposed_leverage > self.max_portfolio_leverage:
            return False, f"Leverage {proposed_leverage:.2f}x exceeds limit {self.max_portfolio_leverage:.2f}x"

        return True, "OK"

    def check_concentration(
        self,
        symbol: str,
        proposed_value: float,
        portfolio_value: float,
    ) -> Tuple[bool, str]:
        """
        Check if position concentration is within limits.

        Args:
            symbol: Instrument symbol
            proposed_value: Proposed position value
            portfolio_value: Total portfolio value

        Returns:
            Tuple of (is_valid, message)
        """
        if portfolio_value == 0:
            return False, "Portfolio value is zero"

        concentration = abs(proposed_value) / portfolio_value

        if concentration > self.max_concentration:
            return False, f"Concentration {concentration:.1%} exceeds limit {self.max_concentration:.1%}"

        return True, "OK"

    def update_drawdown(
        self,
        current_value: float,
    ) -> float:
        """
        Update drawdown tracking.

        Args:
            current_value: Current portfolio value

        Returns:
            Current drawdown (negative value)
        """
        # Update peak
        if current_value > self.peak_value:
            self.peak_value = current_value

        # Calculate drawdown
        if self.peak_value > 0:
            self.current_drawdown = (current_value - self.peak_value) / self.peak_value
        else:
            self.current_drawdown = 0.0

        return self.current_drawdown

    def get_drawdown_scalar(self) -> float:
        """
        Get position size scalar based on drawdown.

        Reduces position sizes as drawdown increases.

        Returns:
            Scalar between 0 and 1
        """
        if not self.drawdown_scaling:
            return 1.0

        if self.current_drawdown >= 0:
            return 1.0

        # Linear scaling: reduce positions as drawdown increases
        # At max_drawdown, scalar = 0
        scalar = 1.0 - (abs(self.current_drawdown) / self.max_drawdown)
        scalar = max(0.0, min(1.0, scalar))

        return scalar

    def should_halt_trading(self) -> Tuple[bool, str]:
        """
        Check if trading should be halted due to risk limits.

        Returns:
            Tuple of (should_halt, reason)
        """
        # Check drawdown limit
        if abs(self.current_drawdown) >= self.max_drawdown:
            return True, f"Max drawdown {self.max_drawdown:.1%} reached"

        return False, "OK"

    def adjust_position_for_risk(
        self,
        proposed_size: float,
        current_volatility: float,
        target_volatility: float = 0.15,
    ) -> float:
        """
        Adjust position size based on current risk conditions.

        Args:
            proposed_size: Proposed position size
            current_volatility: Current realized volatility
            target_volatility: Target volatility

        Returns:
            Adjusted position size
        """
        adjusted_size = proposed_size

        # Apply drawdown scaling
        if self.drawdown_scaling:
            dd_scalar = self.get_drawdown_scalar()
            adjusted_size *= dd_scalar

        # Apply volatility scaling
        if self.volatility_scaling and current_volatility > 0:
            vol_scalar = target_volatility / current_volatility
            vol_scalar = np.clip(vol_scalar, 0.5, 2.0)  # Limit scaling range
            adjusted_size *= vol_scalar

        return adjusted_size
