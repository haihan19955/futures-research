"""Date and time utilities for futures trading."""
import re
from datetime import datetime, timedelta
from typing import List, Optional, Tuple
import pandas as pd
import pytz


# Futures contract month codes
MONTH_CODES = {
    1: 'F',   # January
    2: 'G',   # February
    3: 'H',   # March
    4: 'J',   # April
    5: 'K',   # May
    6: 'M',   # June
    7: 'N',   # July
    8: 'Q',   # August
    9: 'U',   # September
    10: 'V',  # October
    11: 'X',  # November
    12: 'Z',  # December
}

REVERSE_MONTH_CODES = {v: k for k, v in MONTH_CODES.items()}


def to_utc(dt: datetime) -> datetime:
    """
    Convert datetime to UTC timezone.

    Args:
        dt: Datetime to convert

    Returns:
        UTC datetime
    """
    if dt.tzinfo is None:
        # Assume naive datetime is UTC
        return pytz.utc.localize(dt)
    return dt.astimezone(pytz.utc)


def get_trading_days(
    start_date: datetime,
    end_date: datetime,
    exchange: str = "NYSE",
) -> List[datetime]:
    """
    Get list of trading days between start and end dates.

    Args:
        start_date: Start date
        end_date: End date
        exchange: Exchange name for calendar

    Returns:
        List of trading day datetimes
    """
    # For now, simple implementation excluding weekends
    # TODO: Integrate with exchange calendar for proper holiday handling
    trading_days = []
    current = start_date

    while current <= end_date:
        if current.weekday() < 5:  # Monday=0, Friday=4
            trading_days.append(current)
        current += timedelta(days=1)

    return trading_days


def is_trading_day(date: datetime, exchange: str = "NYSE") -> bool:
    """
    Check if given date is a trading day.

    Args:
        date: Date to check
        exchange: Exchange name

    Returns:
        True if trading day, False otherwise
    """
    # Simple check: weekday and not holiday
    # TODO: Integrate proper exchange calendar
    if date.weekday() >= 5:  # Saturday or Sunday
        return False

    # Add holiday checking here
    return True


def get_contract_month_code(month: int) -> str:
    """
    Get futures contract month code.

    Args:
        month: Month number (1-12)

    Returns:
        Single character month code

    Raises:
        ValueError: If month is not in range 1-12
    """
    if month not in MONTH_CODES:
        raise ValueError(f"Invalid month: {month}. Must be 1-12.")
    return MONTH_CODES[month]


def parse_contract_symbol(symbol: str) -> Tuple[str, Optional[int], Optional[int]]:
    """
    Parse futures contract symbol into root, month, and year.

    Examples:
        'ESH23' -> ('ES', 3, 2023)
        'ES' -> ('ES', None, None)
        'CLZ2023' -> ('CL', 12, 2023)

    Args:
        symbol: Contract symbol

    Returns:
        Tuple of (root_symbol, month, year)
    """
    # Pattern: ROOT + MONTH_CODE + YEAR
    # Year can be 1, 2, or 4 digits
    pattern = r'^([A-Z]+)([FGHJKMNQUVXZ])?(\d{1,4})?$'
    match = re.match(pattern, symbol.upper())

    if not match:
        raise ValueError(f"Invalid contract symbol format: {symbol}")

    root = match.group(1)
    month_code = match.group(2)
    year_str = match.group(3)

    # Parse month
    month = REVERSE_MONTH_CODES.get(month_code) if month_code else None

    # Parse year
    year = None
    if year_str:
        year_int = int(year_str)
        if len(year_str) == 1:
            # Single digit: assume 202X
            year = 2020 + year_int
        elif len(year_str) == 2:
            # Two digits: assume 20YY
            year = 2000 + year_int
        else:
            # Full year
            year = year_int

    return root, month, year


def get_expiry_date(
    root_symbol: str,
    year: int,
    month: int,
    exchange: str = "CME",
) -> datetime:
    """
    Get approximate expiry date for a futures contract.

    Note: This is a simplified implementation. Real expiry rules are complex
    and vary by contract and exchange.

    Args:
        root_symbol: Root symbol (e.g., 'ES', 'CL')
        year: Expiry year
        month: Expiry month
        exchange: Exchange name

    Returns:
        Approximate expiry datetime
    """
    # Default: third Friday of the expiry month
    # This is accurate for equity index futures like ES, NQ
    first_day = datetime(year, month, 1)

    # Find first Friday
    days_until_friday = (4 - first_day.weekday()) % 7
    first_friday = first_day + timedelta(days=days_until_friday)

    # Third Friday is 2 weeks later
    third_friday = first_friday + timedelta(weeks=2)

    # Set time to market close (typically 4:00 PM ET for equities)
    expiry = third_friday.replace(hour=16, minute=0, second=0, microsecond=0)

    return expiry


def align_timestamps(
    df1: pd.DataFrame,
    df2: pd.DataFrame,
    method: str = "inner",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Align timestamps of two dataframes.

    Args:
        df1: First dataframe with datetime index
        df2: Second dataframe with datetime index
        method: Join method ('inner', 'outer', 'left', 'right')

    Returns:
        Tuple of aligned dataframes
    """
    if not isinstance(df1.index, pd.DatetimeIndex):
        raise ValueError("df1 must have DatetimeIndex")
    if not isinstance(df2.index, pd.DatetimeIndex):
        raise ValueError("df2 must have DatetimeIndex")

    df1_aligned, df2_aligned = df1.align(df2, join=method, axis=0)
    return df1_aligned, df2_aligned
