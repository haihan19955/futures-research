"""Mathematical utilities for quantitative analysis."""
import numpy as np
import pandas as pd
from typing import Union, Optional


def rolling_window(
    arr: np.ndarray,
    window: int,
) -> np.ndarray:
    """
    Create rolling window view of array.

    Args:
        arr: Input array
        window: Window size

    Returns:
        2D array where each row is a window

    Example:
        >>> rolling_window(np.array([1, 2, 3, 4, 5]), 3)
        array([[1, 2, 3],
               [2, 3, 4],
               [3, 4, 5]])
    """
    if window > len(arr):
        raise ValueError(f"Window size {window} larger than array length {len(arr)}")

    shape = (len(arr) - window + 1, window)
    strides = (arr.strides[0], arr.strides[0])
    return np.lib.stride_tricks.as_strided(arr, shape=shape, strides=strides)


def exponential_weights(
    length: int,
    alpha: float,
) -> np.ndarray:
    """
    Generate exponential decay weights.

    Args:
        length: Number of weights
        alpha: Decay parameter (0 < alpha <= 1)

    Returns:
        Array of normalized exponential weights (sum to 1)

    Example:
        >>> exponential_weights(5, 0.5)
        array([0.032, 0.065, 0.129, 0.258, 0.516])
    """
    if not 0 < alpha <= 1:
        raise ValueError("Alpha must be in range (0, 1]")

    weights = alpha ** np.arange(length - 1, -1, -1)
    return weights / weights.sum()


def zscore(
    data: Union[np.ndarray, pd.Series],
    window: Optional[int] = None,
) -> Union[np.ndarray, pd.Series]:
    """
    Calculate z-score (standardize).

    Args:
        data: Input data
        window: If provided, calculate rolling z-score

    Returns:
        Z-scored data
    """
    if isinstance(data, pd.Series):
        if window is None:
            return (data - data.mean()) / data.std()
        else:
            rolling_mean = data.rolling(window).mean()
            rolling_std = data.rolling(window).std()
            return (data - rolling_mean) / rolling_std
    else:
        if window is None:
            return (data - np.mean(data)) / np.std(data)
        else:
            result = np.full_like(data, np.nan, dtype=float)
            for i in range(window - 1, len(data)):
                window_data = data[i - window + 1:i + 1]
                result[i] = (data[i] - np.mean(window_data)) / np.std(window_data)
            return result


def calculate_returns(
    prices: Union[np.ndarray, pd.Series],
    method: str = "log",
) -> Union[np.ndarray, pd.Series]:
    """
    Calculate returns from prices.

    Args:
        prices: Price series
        method: 'log' for log returns, 'simple' for simple returns

    Returns:
        Returns series
    """
    if method == "log":
        if isinstance(prices, pd.Series):
            return np.log(prices / prices.shift(1))
        else:
            return np.diff(np.log(prices), prepend=np.nan)
    elif method == "simple":
        if isinstance(prices, pd.Series):
            return prices.pct_change()
        else:
            returns = np.full_like(prices, np.nan, dtype=float)
            returns[1:] = (prices[1:] - prices[:-1]) / prices[:-1]
            return returns
    else:
        raise ValueError(f"Unknown return method: {method}")


def calculate_sharpe_ratio(
    returns: Union[np.ndarray, pd.Series],
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
) -> float:
    """
    Calculate annualized Sharpe ratio.

    Args:
        returns: Return series
        risk_free_rate: Annualized risk-free rate
        periods_per_year: Number of periods per year (252 for daily, 12 for monthly)

    Returns:
        Sharpe ratio
    """
    if isinstance(returns, pd.Series):
        returns = returns.dropna().values

    # Remove NaN values
    returns = returns[~np.isnan(returns)]

    if len(returns) == 0:
        return 0.0

    excess_returns = returns - (risk_free_rate / periods_per_year)

    if np.std(returns) == 0:
        return 0.0

    sharpe = np.mean(excess_returns) / np.std(returns) * np.sqrt(periods_per_year)
    return float(sharpe)


def calculate_max_drawdown(
    equity_curve: Union[np.ndarray, pd.Series],
) -> float:
    """
    Calculate maximum drawdown.

    Args:
        equity_curve: Equity curve (cumulative returns or portfolio value)

    Returns:
        Maximum drawdown as a positive decimal (e.g., 0.25 for 25% drawdown)
    """
    if isinstance(equity_curve, pd.Series):
        equity_curve = equity_curve.values

    # Calculate running maximum
    running_max = np.maximum.accumulate(equity_curve)

    # Calculate drawdown
    drawdown = (equity_curve - running_max) / running_max

    # Return maximum drawdown as positive value
    return float(-np.min(drawdown))


def calculate_sortino_ratio(
    returns: Union[np.ndarray, pd.Series],
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
) -> float:
    """
    Calculate annualized Sortino ratio.

    Args:
        returns: Return series
        risk_free_rate: Annualized risk-free rate
        periods_per_year: Number of periods per year

    Returns:
        Sortino ratio
    """
    if isinstance(returns, pd.Series):
        returns = returns.dropna().values

    returns = returns[~np.isnan(returns)]

    if len(returns) == 0:
        return 0.0

    excess_returns = returns - (risk_free_rate / periods_per_year)
    downside_returns = excess_returns[excess_returns < 0]

    if len(downside_returns) == 0 or np.std(downside_returns) == 0:
        return 0.0

    sortino = np.mean(excess_returns) / np.std(downside_returns) * np.sqrt(periods_per_year)
    return float(sortino)


def calculate_calmar_ratio(
    returns: Union[np.ndarray, pd.Series],
    periods_per_year: int = 252,
) -> float:
    """
    Calculate Calmar ratio (annualized return / max drawdown).

    Args:
        returns: Return series
        periods_per_year: Number of periods per year

    Returns:
        Calmar ratio
    """
    if isinstance(returns, pd.Series):
        returns_array = returns.dropna().values
    else:
        returns_array = returns[~np.isnan(returns)]

    if len(returns_array) == 0:
        return 0.0

    # Annualized return
    total_return = np.prod(1 + returns_array) - 1
    num_periods = len(returns_array)
    annualized_return = (1 + total_return) ** (periods_per_year / num_periods) - 1

    # Max drawdown
    equity_curve = np.cumprod(1 + returns_array)
    max_dd = calculate_max_drawdown(equity_curve)

    if max_dd == 0:
        return 0.0

    return float(annualized_return / max_dd)


def winsorize(
    data: Union[np.ndarray, pd.Series],
    lower_percentile: float = 0.01,
    upper_percentile: float = 0.99,
) -> Union[np.ndarray, pd.Series]:
    """
    Winsorize data by clipping extreme values.

    Args:
        data: Input data
        lower_percentile: Lower percentile (0-1)
        upper_percentile: Upper percentile (0-1)

    Returns:
        Winsorized data
    """
    if isinstance(data, pd.Series):
        lower_bound = data.quantile(lower_percentile)
        upper_bound = data.quantile(upper_percentile)
        return data.clip(lower=lower_bound, upper=upper_bound)
    else:
        lower_bound = np.percentile(data[~np.isnan(data)], lower_percentile * 100)
        upper_bound = np.percentile(data[~np.isnan(data)], upper_percentile * 100)
        return np.clip(data, lower_bound, upper_bound)
