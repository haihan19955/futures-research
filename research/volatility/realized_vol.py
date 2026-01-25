"""Realized volatility analysis."""
import pandas as pd
import numpy as np
from typing import Optional, Dict, Any

from ...utils import get_logger, calculate_returns

logger = get_logger(__name__)


class RealizedVolatility:
    """
    Calculate and analyze realized volatility.

    Provides multiple volatility estimators and analysis tools.
    """

    def __init__(self, annualization_factor: int = 252):
        """
        Initialize realized volatility analyzer.

        Args:
            annualization_factor: Factor to annualize volatility (252 for daily)
        """
        self.annualization_factor = annualization_factor

    def calculate_close_to_close(
        self,
        data: pd.DataFrame,
        window: int = 20,
    ) -> pd.Series:
        """
        Calculate close-to-close realized volatility.

        Args:
            data: DataFrame with close prices
            window: Rolling window size

        Returns:
            Series with annualized volatility
        """
        returns = calculate_returns(data['close'], method='log')
        vol = returns.rolling(window=window).std() * np.sqrt(self.annualization_factor)
        return vol

    def calculate_parkinson(
        self,
        data: pd.DataFrame,
        window: int = 20,
    ) -> pd.Series:
        """
        Calculate Parkinson volatility estimator.

        Uses high-low range for more efficient estimation.

        Args:
            data: DataFrame with high and low prices
            window: Rolling window size

        Returns:
            Series with annualized volatility
        """
        hl_ratio = np.log(data['high'] / data['low'])
        variance = (hl_ratio ** 2).rolling(window=window).mean()
        vol = np.sqrt(variance / (4 * np.log(2))) * np.sqrt(self.annualization_factor)
        return vol

    def calculate_garman_klass(
        self,
        data: pd.DataFrame,
        window: int = 20,
    ) -> pd.Series:
        """
        Calculate Garman-Klass volatility estimator.

        Uses OHLC data for more accurate estimation.

        Args:
            data: DataFrame with OHLC prices
            window: Rolling window size

        Returns:
            Series with annualized volatility
        """
        log_hl = np.log(data['high'] / data['low'])
        log_co = np.log(data['close'] / data['open'])

        variance = (
            0.5 * (log_hl ** 2)
            - (2 * np.log(2) - 1) * (log_co ** 2)
        )

        avg_variance = variance.rolling(window=window).mean()
        vol = np.sqrt(avg_variance * self.annualization_factor)
        return vol

    def calculate_rogers_satchell(
        self,
        data: pd.DataFrame,
        window: int = 20,
    ) -> pd.Series:
        """
        Calculate Rogers-Satchell volatility estimator.

        Handles drift better than Garman-Klass.

        Args:
            data: DataFrame with OHLC prices
            window: Rolling window size

        Returns:
            Series with annualized volatility
        """
        log_ho = np.log(data['high'] / data['open'])
        log_hc = np.log(data['high'] / data['close'])
        log_lo = np.log(data['low'] / data['open'])
        log_lc = np.log(data['low'] / data['close'])

        variance = (log_ho * log_hc + log_lo * log_lc).rolling(window=window).mean()
        vol = np.sqrt(np.abs(variance) * self.annualization_factor)
        return vol

    def calculate_yang_zhang(
        self,
        data: pd.DataFrame,
        window: int = 20,
    ) -> pd.Series:
        """
        Calculate Yang-Zhang volatility estimator.

        Most efficient estimator, handles overnight jumps.

        Args:
            data: DataFrame with OHLC prices
            window: Rolling window size

        Returns:
            Series with annualized volatility
        """
        # Overnight volatility
        log_co = np.log(data['open'] / data['close'].shift())
        overnight_vol = log_co.rolling(window=window).var()

        # Open-to-close volatility
        log_oc = np.log(data['close'] / data['open'])
        oc_vol = log_oc.rolling(window=window).var()

        # Rogers-Satchell component
        log_ho = np.log(data['high'] / data['open'])
        log_hc = np.log(data['high'] / data['close'])
        log_lo = np.log(data['low'] / data['open'])
        log_lc = np.log(data['low'] / data['close'])
        rs_vol = (log_ho * log_hc + log_lo * log_lc).rolling(window=window).mean()

        # Combine components
        k = 0.34 / (1.34 + (window + 1) / (window - 1))
        variance = overnight_vol + k * oc_vol + (1 - k) * rs_vol

        vol = np.sqrt(np.abs(variance) * self.annualization_factor)
        return vol

    def calculate_all_estimators(
        self,
        data: pd.DataFrame,
        window: int = 20,
    ) -> pd.DataFrame:
        """
        Calculate all volatility estimators.

        Args:
            data: DataFrame with OHLC prices
            window: Rolling window size

        Returns:
            DataFrame with all volatility estimators
        """
        result = pd.DataFrame(index=data.index)

        result['close_to_close'] = self.calculate_close_to_close(data, window)
        result['parkinson'] = self.calculate_parkinson(data, window)
        result['garman_klass'] = self.calculate_garman_klass(data, window)
        result['rogers_satchell'] = self.calculate_rogers_satchell(data, window)
        result['yang_zhang'] = self.calculate_yang_zhang(data, window)

        return result

    def calculate_cone(
        self,
        data: pd.DataFrame,
        windows: list[int] = [10, 20, 30, 60, 90],
    ) -> pd.DataFrame:
        """
        Calculate volatility cone (percentile distribution across windows).

        Args:
            data: DataFrame with OHLC prices
            windows: List of window sizes

        Returns:
            DataFrame with volatility statistics for each window
        """
        results = []

        for window in windows:
            vol = self.calculate_close_to_close(data, window)
            vol_clean = vol.dropna()

            if len(vol_clean) > 0:
                results.append({
                    'window': window,
                    'current': vol.iloc[-1] if not vol.empty else np.nan,
                    'mean': vol_clean.mean(),
                    'std': vol_clean.std(),
                    'min': vol_clean.min(),
                    'max': vol_clean.max(),
                    'p10': vol_clean.quantile(0.10),
                    'p25': vol_clean.quantile(0.25),
                    'p50': vol_clean.quantile(0.50),
                    'p75': vol_clean.quantile(0.75),
                    'p90': vol_clean.quantile(0.90),
                })

        return pd.DataFrame(results)

    def analyze_vol_regime(
        self,
        data: pd.DataFrame,
        window: int = 20,
        low_threshold: float = 0.15,
        high_threshold: float = 0.30,
    ) -> pd.DataFrame:
        """
        Classify volatility regimes.

        Args:
            data: DataFrame with prices
            window: Window for volatility calculation
            low_threshold: Threshold for low volatility
            high_threshold: Threshold for high volatility

        Returns:
            DataFrame with volatility and regime classification
        """
        vol = self.calculate_close_to_close(data, window)

        regime = pd.Series('medium', index=data.index)
        regime[vol < low_threshold] = 'low'
        regime[vol > high_threshold] = 'high'

        result = pd.DataFrame({
            'volatility': vol,
            'regime': regime,
        }, index=data.index)

        return result

    def get_summary_statistics(
        self,
        data: pd.DataFrame,
        window: int = 20,
    ) -> Dict[str, Any]:
        """
        Get comprehensive volatility statistics.

        Args:
            data: DataFrame with OHLC prices
            window: Window for calculations

        Returns:
            Dictionary with statistics
        """
        vol = self.calculate_close_to_close(data, window)
        vol_clean = vol.dropna()

        if len(vol_clean) == 0:
            return {}

        return {
            'current': vol.iloc[-1],
            'mean': vol_clean.mean(),
            'std': vol_clean.std(),
            'min': vol_clean.min(),
            'max': vol_clean.max(),
            'percentile_rank': (vol.iloc[-1] <= vol_clean).sum() / len(vol_clean) * 100,
            'regime': self._classify_vol_level(vol.iloc[-1], vol_clean),
        }

    def _classify_vol_level(
        self,
        current_vol: float,
        historical_vol: pd.Series,
    ) -> str:
        """Classify current volatility level."""
        percentile = (current_vol <= historical_vol).sum() / len(historical_vol)

        if percentile < 0.25:
            return 'very_low'
        elif percentile < 0.50:
            return 'low'
        elif percentile < 0.75:
            return 'medium'
        elif percentile < 0.90:
            return 'high'
        else:
            return 'very_high'
