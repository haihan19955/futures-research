"""Intraday session statistics and patterns."""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from datetime import time

from ...utils import get_logger

logger = get_logger(__name__)


class SessionStatistics:
    """
    Analyze intraday patterns and session statistics.

    Note: Requires intraday data (minute/hour bars).
    """

    def __init__(self):
        """Initialize session statistics analyzer."""
        pass

    def calculate_time_of_day_stats(
        self,
        data: pd.DataFrame,
        groupby_minute: int = 30,
    ) -> pd.DataFrame:
        """
        Calculate statistics by time of day.

        Args:
            data: DataFrame with intraday OHLCV data
            groupby_minute: Minutes to group by

        Returns:
            DataFrame with statistics for each time bucket
        """
        if not isinstance(data.index, pd.DatetimeIndex):
            raise ValueError("Data must have DatetimeIndex")

        # Extract time information
        data_copy = data.copy()
        data_copy['time_bucket'] = (
            data_copy.index.hour * 60 + data_copy.index.minute
        ) // groupby_minute

        # Calculate returns
        returns = data_copy['close'].pct_change()
        data_copy['returns'] = returns

        # Group by time bucket
        grouped = data_copy.groupby('time_bucket')

        stats = grouped.agg({
            'returns': ['mean', 'std', 'count'],
            'volume': ['mean', 'sum'],
            'close': ['first', 'last'],
        })

        stats.columns = ['_'.join(col).strip() for col in stats.columns.values]

        # Calculate win rate
        stats['win_rate'] = grouped['returns'].apply(lambda x: (x > 0).sum() / len(x))

        # Add time labels
        stats['time_start'] = stats.index * groupby_minute
        stats['time_label'] = stats['time_start'].apply(
            lambda m: f"{m // 60:02d}:{m % 60:02d}"
        )

        return stats

    def identify_opening_range(
        self,
        data: pd.DataFrame,
        minutes: int = 30,
    ) -> pd.DataFrame:
        """
        Identify opening range for each day.

        Args:
            data: DataFrame with intraday data
            minutes: Minutes for opening range

        Returns:
            DataFrame with opening range statistics
        """
        if not isinstance(data.index, pd.DatetimeIndex):
            raise ValueError("Data must have DatetimeIndex")

        # Group by date
        data_copy = data.copy()
        data_copy['date'] = data_copy.index.date

        opening_ranges = []

        for date, day_data in data_copy.groupby('date'):
            # Get first N minutes
            day_start = day_data.index[0]
            range_end = day_start + pd.Timedelta(minutes=minutes)

            opening_data = day_data[day_data.index <= range_end]

            if len(opening_data) > 0:
                or_high = opening_data['high'].max()
                or_low = opening_data['low'].min()
                or_range = or_high - or_low
                or_open = opening_data['open'].iloc[0]

                # Check if day breaks out of opening range
                rest_of_day = day_data[day_data.index > range_end]

                if len(rest_of_day) > 0:
                    broke_high = (rest_of_day['high'] > or_high).any()
                    broke_low = (rest_of_day['low'] < or_low).any()
                    day_close = rest_of_day['close'].iloc[-1]
                else:
                    broke_high = False
                    broke_low = False
                    day_close = or_open

                opening_ranges.append({
                    'date': date,
                    'or_high': or_high,
                    'or_low': or_low,
                    'or_range': or_range,
                    'or_open': or_open,
                    'broke_high': broke_high,
                    'broke_low': broke_low,
                    'day_close': day_close,
                    'direction': 'up' if broke_high and not broke_low else
                                'down' if broke_low and not broke_high else
                                'both' if broke_high and broke_low else 'range',
                })

        return pd.DataFrame(opening_ranges)

    def calculate_session_returns(
        self,
        data: pd.DataFrame,
        sessions: Dict[str, tuple[time, time]],
    ) -> pd.DataFrame:
        """
        Calculate returns for different trading sessions.

        Args:
            data: DataFrame with intraday data
            sessions: Dictionary of {session_name: (start_time, end_time)}

        Returns:
            DataFrame with session returns
        """
        if not isinstance(data.index, pd.DatetimeIndex):
            raise ValueError("Data must have DatetimeIndex")

        data_copy = data.copy()
        data_copy['date'] = data_copy.index.date

        session_returns = []

        for date, day_data in data_copy.groupby('date'):
            day_returns = {'date': date}

            for session_name, (start_time, end_time) in sessions.items():
                # Filter by time
                session_data = day_data[
                    (day_data.index.time >= start_time) &
                    (day_data.index.time <= end_time)
                ]

                if len(session_data) >= 2:
                    session_open = session_data['open'].iloc[0]
                    session_close = session_data['close'].iloc[-1]
                    session_return = (session_close - session_open) / session_open

                    day_returns[f'{session_name}_return'] = session_return
                    day_returns[f'{session_name}_volume'] = session_data['volume'].sum()
                else:
                    day_returns[f'{session_name}_return'] = np.nan
                    day_returns[f'{session_name}_volume'] = np.nan

            session_returns.append(day_returns)

        return pd.DataFrame(session_returns)

    def detect_reversal_times(
        self,
        data: pd.DataFrame,
        window: int = 5,
    ) -> pd.DataFrame:
        """
        Detect common reversal times.

        Args:
            data: DataFrame with intraday data
            window: Window for detecting local extrema

        Returns:
            DataFrame with reversal time statistics
        """
        if not isinstance(data.index, pd.DatetimeIndex):
            raise ValueError("Data must have DatetimeIndex")

        data_copy = data.copy()

        # Find local highs and lows
        data_copy['local_high'] = (
            (data_copy['high'] == data_copy['high'].rolling(window, center=True).max())
        )
        data_copy['local_low'] = (
            (data_copy['low'] == data_copy['low'].rolling(window, center=True).min())
        )

        # Extract reversal times
        high_times = data_copy[data_copy['local_high']].index.time
        low_times = data_copy[data_copy['local_low']].index.time

        # Count occurrences
        high_time_counts = pd.Series(high_times).value_counts()
        low_time_counts = pd.Series(low_times).value_counts()

        result = pd.DataFrame({
            'time': pd.Series(dtype=object),
            'high_reversals': pd.Series(dtype=int),
            'low_reversals': pd.Series(dtype=int),
        })

        all_times = set(high_time_counts.index) | set(low_time_counts.index)

        for t in all_times:
            result = pd.concat([result, pd.DataFrame({
                'time': [t],
                'high_reversals': [high_time_counts.get(t, 0)],
                'low_reversals': [low_time_counts.get(t, 0)],
            })], ignore_index=True)

        result['total_reversals'] = result['high_reversals'] + result['low_reversals']
        result = result.sort_values('total_reversals', ascending=False)

        return result

    def calculate_vwap_deviation(
        self,
        data: pd.DataFrame,
    ) -> pd.Series:
        """
        Calculate deviation from VWAP by time of day.

        Args:
            data: DataFrame with intraday OHLCV data

        Returns:
            Series with VWAP deviation
        """
        if not isinstance(data.index, pd.DatetimeIndex):
            raise ValueError("Data must have DatetimeIndex")

        # Calculate typical price
        typical_price = (data['high'] + data['low'] + data['close']) / 3

        # Group by date
        data_copy = data.copy()
        data_copy['date'] = data_copy.index.date
        data_copy['typical_price'] = typical_price

        vwap_deviations = []

        for date, day_data in data_copy.groupby('date'):
            # Calculate cumulative VWAP
            tpv_cumsum = (day_data['typical_price'] * day_data['volume']).cumsum()
            volume_cumsum = day_data['volume'].cumsum()
            vwap = tpv_cumsum / volume_cumsum

            # Calculate deviation
            deviation = (day_data['close'] - vwap) / vwap

            vwap_deviations.append(deviation)

        return pd.concat(vwap_deviations)

    def identify_volume_patterns(
        self,
        data: pd.DataFrame,
        groupby_minute: int = 30,
    ) -> pd.DataFrame:
        """
        Identify volume patterns by time of day.

        Args:
            data: DataFrame with intraday data
            groupby_minute: Minutes to group by

        Returns:
            DataFrame with volume statistics
        """
        if not isinstance(data.index, pd.DatetimeIndex):
            raise ValueError("Data must have DatetimeIndex")

        data_copy = data.copy()
        data_copy['time_bucket'] = (
            data_copy.index.hour * 60 + data_copy.index.minute
        ) // groupby_minute

        # Group by time bucket
        volume_stats = data_copy.groupby('time_bucket')['volume'].agg([
            'mean',
            'std',
            'min',
            'max',
            'count',
        ])

        # Add time labels
        volume_stats['time_start'] = volume_stats.index * groupby_minute
        volume_stats['time_label'] = volume_stats['time_start'].apply(
            lambda m: f"{m // 60:02d}:{m % 60:02d}"
        )

        # Calculate relative volume
        volume_stats['relative_volume'] = volume_stats['mean'] / volume_stats['mean'].mean()

        return volume_stats
