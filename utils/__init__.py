"""Utility modules for the futures research platform."""

from .logging_config import setup_logging, get_logger
from .date_utils import (
    to_utc,
    get_trading_days,
    is_trading_day,
    get_contract_month_code,
    parse_contract_symbol,
    get_expiry_date,
    align_timestamps,
)
from .math_utils import (
    rolling_window,
    exponential_weights,
    zscore,
    calculate_returns,
    calculate_sharpe_ratio,
    calculate_max_drawdown,
)
from .io_utils import (
    ensure_dir,
    save_pickle,
    load_pickle,
    save_json,
    load_json,
    get_file_age_days,
)

__all__ = [
    # Logging
    "setup_logging",
    "get_logger",
    # Date utilities
    "to_utc",
    "get_trading_days",
    "is_trading_day",
    "get_contract_month_code",
    "parse_contract_symbol",
    "get_expiry_date",
    "align_timestamps",
    # Math utilities
    "rolling_window",
    "exponential_weights",
    "zscore",
    "calculate_returns",
    "calculate_sharpe_ratio",
    "calculate_max_drawdown",
    # I/O utilities
    "ensure_dir",
    "save_pickle",
    "load_pickle",
    "save_json",
    "load_json",
    "get_file_age_days",
]
