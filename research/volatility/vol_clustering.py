"""Volatility clustering analysis."""
import pandas as pd
import numpy as np
from typing import Tuple, Dict

from ...utils import get_logger, calculate_returns

logger = get_logger(__name__)


class VolatilityClustering:
    """
    Analyze volatility clustering patterns.

    Volatility clustering refers to the tendency for large changes
    to be followed by large changes, and small changes by small changes.
    """

    def __init__(self):
        """Initialize volatility clustering analyzer."""
        pass

    def calculate_autocorrelation(
        self,
        data: pd.DataFrame,
        max_lag: int = 20,
    ) -> pd.Series:
        """
        Calculate autocorrelation of squared returns.

        High autocorrelation indicates strong clustering.

        Args:
            data: DataFrame with close prices
            max_lag: Maximum lag to calculate

        Returns:
            Series with autocorrelation at each lag
        """
        returns = calculate_returns(data['close'], method='log')
        squared_returns = returns ** 2

        acf = {}
        for lag in range(1, max_lag + 1):
            corr = squared_returns.corr(squared_returns.shift(lag))
            acf[lag] = corr

        return pd.Series(acf)

    def ljung_box_test(
        self,
        data: pd.DataFrame,
        lags: int = 10,
    ) -> Dict[str, float]:
        """
        Ljung-Box test for autocorrelation in squared returns.

        Tests null hypothesis of no autocorrelation.

        Args:
            data: DataFrame with close prices
            lags: Number of lags to test

        Returns:
            Dictionary with test statistic and p-value
        """
        returns = calculate_returns(data['close'], method='log')
        squared_returns = returns ** 2
        n = len(squared_returns.dropna())

        # Calculate autocorrelations
        acf_vals = []
        for k in range(1, lags + 1):
            acf_k = squared_returns.corr(squared_returns.shift(k))
            acf_vals.append(acf_k)

        # Ljung-Box statistic
        Q = n * (n + 2) * sum((acf_k ** 2) / (n - k) for k, acf_k in enumerate(acf_vals, 1))

        # Approximate p-value using chi-squared distribution
        # (simplified - proper implementation would use scipy.stats.chi2)
        from scipy.stats import chi2
        p_value = 1 - chi2.cdf(Q, lags)

        return {
            'statistic': Q,
            'p_value': p_value,
            'lags': lags,
            'significant': p_value < 0.05,
        }

    def calculate_volatility_persistence(
        self,
        data: pd.DataFrame,
        window: int = 20,
    ) -> float:
        """
        Calculate volatility persistence.

        Measures how long volatility shocks persist.

        Args:
            data: DataFrame with close prices
            window: Window for volatility calculation

        Returns:
            Persistence coefficient (0-1)
        """
        returns = calculate_returns(data['close'], method='log')
        vol = returns.rolling(window=window).std()

        # AR(1) coefficient
        vol_lagged = vol.shift(1)
        valid_mask = vol.notna() & vol_lagged.notna()

        if valid_mask.sum() < 2:
            return 0.0

        persistence = vol[valid_mask].corr(vol_lagged[valid_mask])

        return float(persistence)

    def identify_volatility_clusters(
        self,
        data: pd.DataFrame,
        window: int = 20,
        threshold: float = 1.5,
    ) -> pd.DataFrame:
        """
        Identify periods of high volatility clustering.

        Args:
            data: DataFrame with close prices
            window: Window for volatility calculation
            threshold: Standard deviation threshold for high volatility

        Returns:
            DataFrame with volatility and cluster indicators
        """
        returns = calculate_returns(data['close'], method='log')
        vol = returns.rolling(window=window).std()

        # Calculate z-score of volatility
        vol_mean = vol.mean()
        vol_std = vol.std()
        vol_zscore = (vol - vol_mean) / vol_std

        # Identify clusters
        high_vol_cluster = vol_zscore > threshold
        low_vol_cluster = vol_zscore < -threshold

        result = pd.DataFrame({
            'returns': returns,
            'volatility': vol,
            'vol_zscore': vol_zscore,
            'high_vol_cluster': high_vol_cluster,
            'low_vol_cluster': low_vol_cluster,
        }, index=data.index)

        return result

    def calculate_garch_like_vol(
        self,
        data: pd.DataFrame,
        alpha: float = 0.1,
        beta: float = 0.85,
    ) -> pd.Series:
        """
        Calculate GARCH-like volatility forecast.

        Simplified GARCH(1,1) without full MLE estimation.

        Args:
            data: DataFrame with close prices
            alpha: Weight on recent squared returns
            beta: Weight on previous volatility

        Returns:
            Series with volatility forecast
        """
        returns = calculate_returns(data['close'], method='log')
        squared_returns = returns ** 2

        # Initialize
        vol = pd.Series(index=data.index, dtype=float)
        vol.iloc[0] = squared_returns.iloc[1:21].mean() ** 0.5  # Initial vol

        # GARCH recursion: σ²(t) = ω + α*r²(t-1) + β*σ²(t-1)
        omega = (1 - alpha - beta) * vol.iloc[0] ** 2

        for i in range(1, len(data)):
            if pd.notna(squared_returns.iloc[i - 1]) and pd.notna(vol.iloc[i - 1]):
                variance = omega + alpha * squared_returns.iloc[i - 1] + beta * (vol.iloc[i - 1] ** 2)
                vol.iloc[i] = np.sqrt(max(variance, 0))
            else:
                vol.iloc[i] = vol.iloc[i - 1]

        return vol

    def analyze_regime_transitions(
        self,
        data: pd.DataFrame,
        window: int = 20,
        low_threshold: float = 0.15,
        high_threshold: float = 0.30,
    ) -> Dict:
        """
        Analyze transitions between volatility regimes.

        Args:
            data: DataFrame with close prices
            window: Window for volatility calculation
            low_threshold: Low volatility threshold
            high_threshold: High volatility threshold

        Returns:
            Dictionary with transition statistics
        """
        returns = calculate_returns(data['close'], method='log')
        vol = returns.rolling(window=window).std() * np.sqrt(252)

        # Classify regimes
        regime = pd.Series('medium', index=data.index)
        regime[vol < low_threshold] = 'low'
        regime[vol > high_threshold] = 'high'

        # Count transitions
        transitions = {}
        regime_changes = regime != regime.shift(1)

        for from_regime in ['low', 'medium', 'high']:
            for to_regime in ['low', 'medium', 'high']:
                if from_regime != to_regime:
                    mask = (regime.shift(1) == from_regime) & (regime == to_regime)
                    count = mask.sum()
                    transitions[f'{from_regime}_to_{to_regime}'] = count

        # Calculate persistence (average duration in each regime)
        persistence = {}
        for regime_name in ['low', 'medium', 'high']:
            in_regime = regime == regime_name
            regime_changes_in = in_regime != in_regime.shift(1)
            regime_starts = regime_changes_in & in_regime

            if regime_starts.sum() > 0:
                durations = []
                current_duration = 0

                for is_in_regime in in_regime:
                    if is_in_regime:
                        current_duration += 1
                    else:
                        if current_duration > 0:
                            durations.append(current_duration)
                            current_duration = 0

                if current_duration > 0:
                    durations.append(current_duration)

                persistence[regime_name] = np.mean(durations) if durations else 0
            else:
                persistence[regime_name] = 0

        return {
            'transitions': transitions,
            'persistence': persistence,
        }
