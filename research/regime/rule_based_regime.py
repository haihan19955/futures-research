"""Rule-based market regime detection."""
import pandas as pd
import numpy as np
from typing import Dict, List

from ...indicators import SimpleMovingAverage, ATR, RSI
from ...utils import get_logger, calculate_returns

logger = get_logger(__name__)


class RuleBasedRegime:
    """
    Detect market regimes using rule-based methods.

    Identifies regimes like trending, ranging, volatile, calm, etc.
    """

    def __init__(self):
        """Initialize rule-based regime detector."""
        pass

    def detect_trend_regime(
        self,
        data: pd.DataFrame,
        fast_ma: int = 20,
        slow_ma: int = 50,
        adr_window: int = 20,
        trend_threshold: float = 0.02,
    ) -> pd.Series:
        """
        Detect trend regime using moving averages and ADR.

        Args:
            data: DataFrame with OHLC data
            fast_ma: Fast moving average period
            slow_ma: Slow moving average period
            adr_window: Average daily range window
            trend_threshold: Threshold for trend identification

        Returns:
            Series with regime labels ('uptrend', 'downtrend', 'sideways')
        """
        # Calculate moving averages
        fast_sma = SimpleMovingAverage(period=fast_ma).calculate(data)
        slow_sma = SimpleMovingAverage(period=slow_ma).calculate(data)

        # Calculate average daily range
        daily_range = (data['high'] - data['low']) / data['close']
        adr = daily_range.rolling(window=adr_window).mean()

        # MA slope
        ma_spread = (fast_sma - slow_sma) / slow_sma

        # Classify regime
        regime = pd.Series('sideways', index=data.index)

        # Strong uptrend
        uptrend_mask = (
            (data['close'] > fast_sma) &
            (fast_sma > slow_sma) &
            (ma_spread > trend_threshold)
        )
        regime[uptrend_mask] = 'uptrend'

        # Strong downtrend
        downtrend_mask = (
            (data['close'] < fast_sma) &
            (fast_sma < slow_sma) &
            (ma_spread < -trend_threshold)
        )
        regime[downtrend_mask] = 'downtrend'

        return regime

    def detect_volatility_regime(
        self,
        data: pd.DataFrame,
        window: int = 20,
        low_threshold: float = 0.15,
        high_threshold: float = 0.30,
    ) -> pd.Series:
        """
        Detect volatility regime.

        Args:
            data: DataFrame with close prices
            window: Window for volatility calculation
            low_threshold: Low volatility threshold
            high_threshold: High volatility threshold

        Returns:
            Series with regime labels ('low_vol', 'normal_vol', 'high_vol')
        """
        returns = calculate_returns(data['close'], method='log')
        vol = returns.rolling(window=window).std() * np.sqrt(252)

        regime = pd.Series('normal_vol', index=data.index)
        regime[vol < low_threshold] = 'low_vol'
        regime[vol > high_threshold] = 'high_vol'

        return regime

    def detect_momentum_regime(
        self,
        data: pd.DataFrame,
        rsi_period: int = 14,
        roc_period: int = 20,
    ) -> pd.Series:
        """
        Detect momentum regime.

        Args:
            data: DataFrame with close prices
            rsi_period: RSI period
            roc_period: Rate of change period

        Returns:
            Series with regime labels ('strong_bull', 'bull', 'neutral', 'bear', 'strong_bear')
        """
        rsi = RSI(period=rsi_period).calculate(data)

        returns = calculate_returns(data['close'], method='simple')
        roc = returns.rolling(window=roc_period).sum()

        regime = pd.Series('neutral', index=data.index)

        # Strong bullish momentum
        strong_bull_mask = (rsi > 70) & (roc > 0.10)
        regime[strong_bull_mask] = 'strong_bull'

        # Bullish momentum
        bull_mask = (rsi > 50) & (rsi <= 70) & (roc > 0)
        regime[bull_mask] = 'bull'

        # Bearish momentum
        bear_mask = (rsi < 50) & (rsi >= 30) & (roc < 0)
        regime[bear_mask] = 'bear'

        # Strong bearish momentum
        strong_bear_mask = (rsi < 30) & (roc < -0.10)
        regime[strong_bear_mask] = 'strong_bear'

        return regime

    def detect_comprehensive_regime(
        self,
        data: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Detect comprehensive regime combining multiple factors.

        Args:
            data: DataFrame with OHLC data

        Returns:
            DataFrame with multiple regime classifications
        """
        trend_regime = self.detect_trend_regime(data)
        vol_regime = self.detect_volatility_regime(data)
        momentum_regime = self.detect_momentum_regime(data)

        # Combine into overall regime
        regime_df = pd.DataFrame({
            'trend': trend_regime,
            'volatility': vol_regime,
            'momentum': momentum_regime,
        }, index=data.index)

        # Create composite regime label
        regime_df['composite'] = (
            regime_df['trend'].astype(str) + '_' +
            regime_df['volatility'].astype(str)
        )

        return regime_df

    def calculate_regime_statistics(
        self,
        data: pd.DataFrame,
        regime: pd.Series,
    ) -> Dict[str, Dict]:
        """
        Calculate statistics for each regime.

        Args:
            data: DataFrame with OHLC data
            regime: Series with regime labels

        Returns:
            Dictionary with statistics per regime
        """
        returns = calculate_returns(data['close'], method='log')

        stats = {}
        for regime_name in regime.unique():
            if pd.isna(regime_name):
                continue

            regime_mask = regime == regime_name
            regime_returns = returns[regime_mask]
            regime_data = data[regime_mask]

            if len(regime_returns) > 0:
                stats[regime_name] = {
                    'count': len(regime_returns),
                    'mean_return': regime_returns.mean(),
                    'volatility': regime_returns.std() * np.sqrt(252),
                    'sharpe': (regime_returns.mean() / regime_returns.std() * np.sqrt(252))
                                if regime_returns.std() > 0 else 0,
                    'win_rate': (regime_returns > 0).sum() / len(regime_returns),
                    'avg_duration': self._calculate_avg_duration(regime, regime_name),
                }

        return stats

    def _calculate_avg_duration(
        self,
        regime: pd.Series,
        regime_name: str,
    ) -> float:
        """Calculate average duration in a regime."""
        in_regime = regime == regime_name
        regime_changes = in_regime != in_regime.shift(1)

        durations = []
        current_duration = 0

        for is_in in in_regime:
            if is_in:
                current_duration += 1
            else:
                if current_duration > 0:
                    durations.append(current_duration)
                    current_duration = 0

        if current_duration > 0:
            durations.append(current_duration)

        return np.mean(durations) if durations else 0.0

    def detect_regime_transitions(
        self,
        regime: pd.Series,
    ) -> pd.DataFrame:
        """
        Detect and analyze regime transitions.

        Args:
            regime: Series with regime labels

        Returns:
            DataFrame with transition information
        """
        # Find transition points
        regime_changed = regime != regime.shift(1)
        transition_dates = regime.index[regime_changed]

        transitions = []
        for i, date in enumerate(transition_dates[1:], start=1):
            prev_date = transition_dates[i - 1]
            from_regime = regime[prev_date]
            to_regime = regime[date]
            duration = (date - prev_date).days if hasattr(date - prev_date, 'days') else i

            transitions.append({
                'date': date,
                'from_regime': from_regime,
                'to_regime': to_regime,
                'duration_days': duration,
            })

        return pd.DataFrame(transitions)

    def forecast_regime_probability(
        self,
        regime_history: pd.Series,
        current_regime: str,
        horizon: int = 5,
    ) -> Dict[str, float]:
        """
        Forecast regime probabilities using transition matrix.

        Args:
            regime_history: Historical regime series
            current_regime: Current regime
            horizon: Forecast horizon (days)

        Returns:
            Dictionary of regime probabilities
        """
        # Build transition matrix
        transition_matrix = self._build_transition_matrix(regime_history)

        if current_regime not in transition_matrix:
            return {}

        # Forecast using transition matrix powers
        current_probs = {regime: 0.0 for regime in transition_matrix.keys()}
        current_probs[current_regime] = 1.0

        for _ in range(horizon):
            next_probs = {regime: 0.0 for regime in transition_matrix.keys()}

            for from_regime, prob in current_probs.items():
                if from_regime in transition_matrix:
                    for to_regime, trans_prob in transition_matrix[from_regime].items():
                        next_probs[to_regime] += prob * trans_prob

            current_probs = next_probs

        return current_probs

    def _build_transition_matrix(
        self,
        regime: pd.Series,
    ) -> Dict[str, Dict[str, float]]:
        """Build regime transition probability matrix."""
        transitions = {}

        for i in range(1, len(regime)):
            from_regime = regime.iloc[i - 1]
            to_regime = regime.iloc[i]

            if pd.isna(from_regime) or pd.isna(to_regime):
                continue

            if from_regime not in transitions:
                transitions[from_regime] = {}

            if to_regime not in transitions[from_regime]:
                transitions[from_regime][to_regime] = 0

            transitions[from_regime][to_regime] += 1

        # Convert counts to probabilities
        for from_regime in transitions:
            total = sum(transitions[from_regime].values())
            if total > 0:
                for to_regime in transitions[from_regime]:
                    transitions[from_regime][to_regime] /= total

        return transitions
