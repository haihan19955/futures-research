"""Roll rules for continuous futures contracts."""
from abc import ABC, abstractmethod
from datetime import datetime, timedelta
from typing import List, Tuple
import pandas as pd

from ...utils import get_logger

logger = get_logger(__name__)


class BaseRollRule(ABC):
    """
    Abstract base class for roll rules.

    Roll rules determine when to switch from one futures contract to another
    in a continuous contract series.
    """

    def __init__(self, days_before_expiry: int = 5):
        """
        Initialize roll rule.

        Args:
            days_before_expiry: Days before expiry to roll
        """
        self.days_before_expiry = days_before_expiry

    @abstractmethod
    def should_roll(
        self,
        current_contract_data: pd.DataFrame,
        next_contract_data: pd.DataFrame,
        current_date: datetime,
        expiry_date: datetime,
    ) -> bool:
        """
        Determine if should roll to next contract.

        Args:
            current_contract_data: Data for current contract
            next_contract_data: Data for next contract
            current_date: Current date
            expiry_date: Expiry date of current contract

        Returns:
            True if should roll, False otherwise
        """
        pass

    def days_until_expiry(
        self,
        current_date: datetime,
        expiry_date: datetime,
    ) -> int:
        """
        Calculate days until expiry.

        Args:
            current_date: Current date
            expiry_date: Expiry date

        Returns:
            Number of days until expiry
        """
        return (expiry_date - current_date).days


class CalendarRollRule(BaseRollRule):
    """
    Calendar-based roll rule.

    Rolls N days before contract expiry, regardless of volume or open interest.
    """

    def should_roll(
        self,
        current_contract_data: pd.DataFrame,
        next_contract_data: pd.DataFrame,
        current_date: datetime,
        expiry_date: datetime,
    ) -> bool:
        """
        Check if should roll based on calendar days.

        Args:
            current_contract_data: Current contract data
            next_contract_data: Next contract data
            current_date: Current date
            expiry_date: Expiry date

        Returns:
            True if within roll window
        """
        days_left = self.days_until_expiry(current_date, expiry_date)
        should_roll = days_left <= self.days_before_expiry

        if should_roll:
            logger.debug(
                f"Calendar roll: {days_left} days until expiry "
                f"(<= {self.days_before_expiry})"
            )

        return should_roll


class VolumeRollRule(BaseRollRule):
    """
    Volume-based roll rule.

    Rolls when next contract's volume exceeds current contract's volume,
    or when approaching expiry.
    """

    def __init__(
        self,
        days_before_expiry: int = 5,
        min_volume_threshold: int = 1000,
    ):
        """
        Initialize volume roll rule.

        Args:
            days_before_expiry: Days before expiry to force roll
            min_volume_threshold: Minimum volume to consider for rolling
        """
        super().__init__(days_before_expiry)
        self.min_volume_threshold = min_volume_threshold

    def should_roll(
        self,
        current_contract_data: pd.DataFrame,
        next_contract_data: pd.DataFrame,
        current_date: datetime,
        expiry_date: datetime,
    ) -> bool:
        """
        Check if should roll based on volume.

        Rolls when:
        1. Next contract volume > current contract volume AND
           next contract has minimum volume threshold
        2. OR within forced roll window

        Args:
            current_contract_data: Current contract data
            next_contract_data: Next contract data
            current_date: Current date
            expiry_date: Expiry date

        Returns:
            True if should roll
        """
        # Force roll if approaching expiry
        days_left = self.days_until_expiry(current_date, expiry_date)
        if days_left <= self.days_before_expiry:
            logger.debug(f"Volume roll: Forced roll {days_left} days before expiry")
            return True

        # Check if data is available
        if current_contract_data.empty or next_contract_data.empty:
            return False

        # Get latest volumes
        current_volume = current_contract_data['volume'].iloc[-1]
        next_volume = next_contract_data['volume'].iloc[-1]

        # Roll if next contract has more volume and meets threshold
        should_roll = (
            next_volume > current_volume and
            next_volume >= self.min_volume_threshold
        )

        if should_roll:
            logger.debug(
                f"Volume roll: next={next_volume:.0f} > current={current_volume:.0f}"
            )

        return should_roll


class OpenInterestRollRule(BaseRollRule):
    """
    Open interest-based roll rule.

    Rolls when next contract's open interest exceeds current contract,
    or when approaching expiry.
    """

    def __init__(
        self,
        days_before_expiry: int = 5,
        min_oi_threshold: int = 5000,
    ):
        """
        Initialize open interest roll rule.

        Args:
            days_before_expiry: Days before expiry to force roll
            min_oi_threshold: Minimum open interest to consider for rolling
        """
        super().__init__(days_before_expiry)
        self.min_oi_threshold = min_oi_threshold

    def should_roll(
        self,
        current_contract_data: pd.DataFrame,
        next_contract_data: pd.DataFrame,
        current_date: datetime,
        expiry_date: datetime,
    ) -> bool:
        """
        Check if should roll based on open interest.

        Rolls when:
        1. Next contract OI > current contract OI AND
           next contract has minimum OI threshold
        2. OR within forced roll window

        Args:
            current_contract_data: Current contract data
            next_contract_data: Next contract data
            current_date: Current date
            expiry_date: Expiry date

        Returns:
            True if should roll
        """
        # Force roll if approaching expiry
        days_left = self.days_until_expiry(current_date, expiry_date)
        if days_left <= self.days_before_expiry:
            logger.debug(f"OI roll: Forced roll {days_left} days before expiry")
            return True

        # Check if open interest data is available
        if 'open_interest' not in current_contract_data.columns:
            logger.warning("Open interest data not available, falling back to calendar roll")
            return False

        if current_contract_data.empty or next_contract_data.empty:
            return False

        # Get latest open interest
        current_oi = current_contract_data['open_interest'].iloc[-1]
        next_oi = next_contract_data['open_interest'].iloc[-1]

        # Roll if next contract has more OI and meets threshold
        should_roll = (
            next_oi > current_oi and
            next_oi >= self.min_oi_threshold
        )

        if should_roll:
            logger.debug(
                f"OI roll: next={next_oi:.0f} > current={current_oi:.0f}"
            )

        return should_roll


def get_roll_rule(rule_type: str, **kwargs) -> BaseRollRule:
    """
    Factory function to create roll rule instances.

    Args:
        rule_type: Type of roll rule ('calendar', 'volume', 'open_interest')
        **kwargs: Additional arguments for roll rule

    Returns:
        Roll rule instance

    Raises:
        ValueError: If rule_type is unknown
    """
    rule_map = {
        'calendar': CalendarRollRule,
        'volume': VolumeRollRule,
        'open_interest': OpenInterestRollRule,
    }

    if rule_type not in rule_map:
        raise ValueError(
            f"Unknown roll rule type: {rule_type}. "
            f"Available: {list(rule_map.keys())}"
        )

    return rule_map[rule_type](**kwargs)
