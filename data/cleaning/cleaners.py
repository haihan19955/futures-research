"""Data cleaning utilities."""
import pandas as pd
import numpy as np
from typing import Optional

from ...utils import get_logger

logger = get_logger(__name__)


class DataCleaner:
    """
    Cleans and prepares market data.
    """

    def __init__(
        self,
        fill_method: str = "forward",
        max_consecutive_missing: int = 5,
        remove_outliers: bool = True,
        outlier_method: str = "iqr",
        outlier_threshold: float = 3.0,
    ):
        """
        Initialize data cleaner.

        Args:
            fill_method: Method to fill missing values
                - 'forward': Forward fill
                - 'backward': Backward fill
                - 'interpolate': Linear interpolation
                - 'drop': Drop missing values
            max_consecutive_missing: Maximum consecutive missing values to fill
            remove_outliers: Whether to remove outliers
            outlier_method: Method for outlier detection ('iqr', 'zscore')
            outlier_threshold: Threshold for outlier detection
        """
        self.fill_method = fill_method
        self.max_consecutive_missing = max_consecutive_missing
        self.remove_outliers = remove_outliers
        self.outlier_method = outlier_method
        self.outlier_threshold = outlier_threshold

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean DataFrame.

        Args:
            df: Input DataFrame

        Returns:
            Cleaned DataFrame
        """
        logger.info(f"Cleaning data: {len(df)} rows")

        df = df.copy()

        # Remove duplicates
        df = self._remove_duplicates(df)

        # Handle missing values
        df = self._handle_missing_values(df)

        # Remove outliers
        if self.remove_outliers:
            df = self._remove_outliers(df)

        # Ensure sorted by date
        df = df.sort_index()

        logger.info(f"Cleaning complete: {len(df)} rows remaining")

        return df

    def _remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove duplicate timestamps."""
        duplicate_count = df.index.duplicated().sum()

        if duplicate_count > 0:
            logger.warning(f"Removing {duplicate_count} duplicate timestamps")
            df = df[~df.index.duplicated(keep='first')]

        return df

    def _handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values according to fill_method."""
        price_cols = ['open', 'high', 'low', 'close']
        existing_price_cols = [col for col in price_cols if col in df.columns]

        if not existing_price_cols:
            return df

        # Count missing values
        missing_before = df[existing_price_cols].isna().sum().sum()

        if missing_before == 0:
            return df

        logger.info(f"Handling {missing_before} missing values")

        if self.fill_method == "forward":
            df[existing_price_cols] = df[existing_price_cols].fillna(
                method='ffill',
                limit=self.max_consecutive_missing
            )

        elif self.fill_method == "backward":
            df[existing_price_cols] = df[existing_price_cols].fillna(
                method='bfill',
                limit=self.max_consecutive_missing
            )

        elif self.fill_method == "interpolate":
            df[existing_price_cols] = df[existing_price_cols].interpolate(
                method='linear',
                limit=self.max_consecutive_missing,
                limit_direction='both'
            )

        elif self.fill_method == "drop":
            df = df.dropna(subset=existing_price_cols)

        else:
            raise ValueError(f"Unknown fill method: {self.fill_method}")

        # Handle volume - use 0 for missing volume
        if 'volume' in df.columns:
            df['volume'] = df['volume'].fillna(0)

        missing_after = df[existing_price_cols].isna().sum().sum()
        logger.info(
            f"Missing values: {missing_before} -> {missing_after} "
            f"({missing_before - missing_after} filled)"
        )

        return df

    def _remove_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove outliers from data."""
        if 'close' not in df.columns or len(df) < 10:
            return df

        if self.outlier_method == "zscore":
            df = self._remove_outliers_zscore(df)
        elif self.outlier_method == "iqr":
            df = self._remove_outliers_iqr(df)
        else:
            raise ValueError(f"Unknown outlier method: {self.outlier_method}")

        return df

    def _remove_outliers_zscore(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove outliers using z-score method."""
        returns = df['close'].pct_change()
        mean_return = returns.mean()
        std_return = returns.std()

        if std_return == 0:
            return df

        z_scores = np.abs((returns - mean_return) / std_return)
        outliers = z_scores > self.outlier_threshold

        outlier_count = outliers.sum()
        if outlier_count > 0:
            logger.warning(f"Removing {outlier_count} outliers (z-score method)")
            df = df[~outliers]

        return df

    def _remove_outliers_iqr(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove outliers using IQR method."""
        returns = df['close'].pct_change()

        Q1 = returns.quantile(0.25)
        Q3 = returns.quantile(0.75)
        IQR = Q3 - Q1

        lower_bound = Q1 - self.outlier_threshold * IQR
        upper_bound = Q3 + self.outlier_threshold * IQR

        outliers = (returns < lower_bound) | (returns > upper_bound)

        outlier_count = outliers.sum()
        if outlier_count > 0:
            logger.warning(f"Removing {outlier_count} outliers (IQR method)")
            df = df[~outliers]

        return df

    def resample_data(
        self,
        df: pd.DataFrame,
        target_frequency: str,
    ) -> pd.DataFrame:
        """
        Resample data to a different frequency.

        Args:
            df: Input DataFrame
            target_frequency: Target frequency ('1min', '5min', '1H', '1D', etc.)

        Returns:
            Resampled DataFrame
        """
        if not isinstance(df.index, pd.DatetimeIndex):
            raise ValueError("DataFrame must have DatetimeIndex for resampling")

        logger.info(f"Resampling data to {target_frequency}")

        # Define aggregation rules
        agg_dict = {
            'open': 'first',
            'high': 'max',
            'low': 'min',
            'close': 'last',
            'volume': 'sum',
        }

        # Only include columns that exist
        agg_dict = {k: v for k, v in agg_dict.items() if k in df.columns}

        # Add open_interest if exists (take last)
        if 'open_interest' in df.columns:
            agg_dict['open_interest'] = 'last'

        # Resample
        resampled = df.resample(target_frequency).agg(agg_dict)

        # Drop rows with no data
        resampled = resampled.dropna(how='all')

        logger.info(f"Resampled: {len(df)} -> {len(resampled)} rows")

        return resampled
