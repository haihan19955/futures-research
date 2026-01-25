"""Data validation utilities."""
from typing import List, Tuple
import pandas as pd
import numpy as np

from ...utils import get_logger

logger = get_logger(__name__)


class DataValidator:
    """
    Validates market data quality and integrity.
    """

    def __init__(
        self,
        check_missing: bool = True,
        check_spikes: bool = True,
        check_volume: bool = True,
        spike_threshold_std: float = 5.0,
        volume_threshold_std: float = 10.0,
    ):
        """
        Initialize data validator.

        Args:
            check_missing: Check for missing values
            check_spikes: Check for price spikes
            check_volume: Check for volume anomalies
            spike_threshold_std: Standard deviation threshold for price spikes
            volume_threshold_std: Standard deviation threshold for volume anomalies
        """
        self.check_missing = check_missing
        self.check_spikes = check_spikes
        self.check_volume = check_volume
        self.spike_threshold_std = spike_threshold_std
        self.volume_threshold_std = volume_threshold_std

    def validate(self, df: pd.DataFrame) -> Tuple[bool, List[str]]:
        """
        Validate DataFrame.

        Args:
            df: DataFrame to validate

        Returns:
            Tuple of (is_valid, list_of_issues)
        """
        issues = []

        if self.check_missing:
            missing_issues = self._check_missing_values(df)
            issues.extend(missing_issues)

        if self.check_spikes:
            spike_issues = self._check_price_spikes(df)
            issues.extend(spike_issues)

        if self.check_volume:
            volume_issues = self._check_volume_anomalies(df)
            issues.extend(volume_issues)

        # Basic schema validation
        schema_issues = self._check_schema(df)
        issues.extend(schema_issues)

        is_valid = len(issues) == 0

        if not is_valid:
            for issue in issues:
                logger.warning(f"Validation issue: {issue}")

        return is_valid, issues

    def _check_schema(self, df: pd.DataFrame) -> List[str]:
        """Check basic schema requirements."""
        issues = []

        required_cols = ['open', 'high', 'low', 'close', 'volume']
        missing_cols = set(required_cols) - set(df.columns)

        if missing_cols:
            issues.append(f"Missing required columns: {missing_cols}")

        if not isinstance(df.index, pd.DatetimeIndex):
            issues.append("Index is not DatetimeIndex")

        return issues

    def _check_missing_values(self, df: pd.DataFrame) -> List[str]:
        """Check for missing values."""
        issues = []

        for col in ['open', 'high', 'low', 'close']:
            if col in df.columns:
                missing_count = df[col].isna().sum()
                if missing_count > 0:
                    missing_pct = (missing_count / len(df)) * 100
                    issues.append(
                        f"{col}: {missing_count} missing values ({missing_pct:.2f}%)"
                    )

        return issues

    def _check_price_spikes(self, df: pd.DataFrame) -> List[str]:
        """Check for unrealistic price spikes."""
        issues = []

        if 'close' not in df.columns or len(df) < 2:
            return issues

        # Calculate returns
        returns = df['close'].pct_change()

        # Find outliers
        mean_return = returns.mean()
        std_return = returns.std()

        if std_return == 0:
            return issues

        z_scores = np.abs((returns - mean_return) / std_return)
        spikes = z_scores > self.spike_threshold_std

        if spikes.any():
            spike_dates = df.index[spikes].tolist()
            issues.append(
                f"Price spikes detected: {len(spike_dates)} occurrences. "
                f"First: {spike_dates[0]}"
            )

        return issues

    def _check_volume_anomalies(self, df: pd.DataFrame) -> List[str]:
        """Check for volume anomalies."""
        issues = []

        if 'volume' not in df.columns:
            return issues

        # Check for zero/negative volume
        invalid_volume = (df['volume'] <= 0).sum()
        if invalid_volume > 0:
            issues.append(f"Invalid volume: {invalid_volume} rows with volume <= 0")

        # Check for volume spikes
        if len(df) > 1:
            volume_mean = df['volume'].mean()
            volume_std = df['volume'].std()

            if volume_std > 0:
                z_scores = np.abs((df['volume'] - volume_mean) / volume_std)
                volume_spikes = z_scores > self.volume_threshold_std

                if volume_spikes.any():
                    spike_count = volume_spikes.sum()
                    issues.append(
                        f"Volume anomalies detected: {spike_count} occurrences"
                    )

        return issues

    def check_ohlc_consistency(self, df: pd.DataFrame) -> List[str]:
        """
        Check OHLC consistency (high >= low, etc.).

        Args:
            df: DataFrame with OHLC data

        Returns:
            List of issues found
        """
        issues = []

        required_cols = ['open', 'high', 'low', 'close']
        if not all(col in df.columns for col in required_cols):
            return ["Missing OHLC columns"]

        # High should be >= Low
        invalid_hl = df['high'] < df['low']
        if invalid_hl.any():
            issues.append(f"High < Low: {invalid_hl.sum()} occurrences")

        # High should be >= Open and Close
        invalid_ho = df['high'] < df['open']
        if invalid_ho.any():
            issues.append(f"High < Open: {invalid_ho.sum()} occurrences")

        invalid_hc = df['high'] < df['close']
        if invalid_hc.any():
            issues.append(f"High < Close: {invalid_hc.sum()} occurrences")

        # Low should be <= Open and Close
        invalid_lo = df['low'] > df['open']
        if invalid_lo.any():
            issues.append(f"Low > Open: {invalid_lo.sum()} occurrences")

        invalid_lc = df['low'] > df['close']
        if invalid_lc.any():
            issues.append(f"Low > Close: {invalid_lc.sum()} occurrences")

        return issues
