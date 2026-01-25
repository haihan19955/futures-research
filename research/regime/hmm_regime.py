"""Hidden Markov Model regime detection."""
import pandas as pd
import numpy as np
from typing import Optional, Dict
from hmmlearn import hmm

from ...utils import get_logger, calculate_returns

logger = get_logger(__name__)


class HMMRegime:
    """
    Detect market regimes using Hidden Markov Models.

    Uses returns and volatility as observables to identify latent regimes.
    """

    def __init__(
        self,
        n_regimes: int = 3,
        random_state: int = 42,
    ):
        """
        Initialize HMM regime detector.

        Args:
            n_regimes: Number of regimes to detect
            random_state: Random seed for reproducibility
        """
        self.n_regimes = n_regimes
        self.random_state = random_state
        self.model = None
        self.regime_labels = None

    def fit(
        self,
        data: pd.DataFrame,
        features: list[str] = None,
    ) -> 'HMMRegime':
        """
        Fit HMM model to data.

        Args:
            data: DataFrame with market data
            features: List of feature columns to use (defaults to returns and vol)

        Returns:
            Self
        """
        if features is None:
            # Use returns and volatility as default features
            returns = calculate_returns(data['close'], method='log')
            vol = returns.rolling(window=20).std()

            X = pd.DataFrame({
                'returns': returns,
                'volatility': vol,
            }).dropna()
        else:
            X = data[features].dropna()

        # Standardize features
        X_std = (X - X.mean()) / X.std()

        # Fit Gaussian HMM
        self.model = hmm.GaussianHMM(
            n_components=self.n_regimes,
            covariance_type='full',
            n_iter=1000,
            random_state=self.random_state,
        )

        self.model.fit(X_std.values)

        # Predict regimes
        regimes = self.model.predict(X_std.values)

        # Label regimes based on mean returns
        self.regime_labels = self._label_regimes(X, regimes)

        logger.info(f"Fitted HMM with {self.n_regimes} regimes")
        logger.info(f"Regime labels: {self.regime_labels}")

        return self

    def predict(
        self,
        data: pd.DataFrame,
        features: list[str] = None,
    ) -> pd.Series:
        """
        Predict regimes for new data.

        Args:
            data: DataFrame with market data
            features: List of feature columns

        Returns:
            Series with regime predictions
        """
        if self.model is None:
            raise ValueError("Model not fitted. Call fit() first.")

        if features is None:
            returns = calculate_returns(data['close'], method='log')
            vol = returns.rolling(window=20).std()

            X = pd.DataFrame({
                'returns': returns,
                'volatility': vol,
            }).dropna()
        else:
            X = data[features].dropna()

        # Standardize
        X_std = (X - X.mean()) / X.std()

        # Predict
        regimes = self.model.predict(X_std.values)

        # Map to labeled regimes
        regime_series = pd.Series(
            [self.regime_labels[r] for r in regimes],
            index=X.index
        )

        return regime_series

    def decode(
        self,
        data: pd.DataFrame,
        features: list[str] = None,
    ) -> tuple[pd.Series, np.ndarray]:
        """
        Find most likely regime sequence (Viterbi algorithm).

        Args:
            data: DataFrame with market data
            features: List of feature columns

        Returns:
            Tuple of (regime series, log probability)
        """
        if self.model is None:
            raise ValueError("Model not fitted. Call fit() first.")

        if features is None:
            returns = calculate_returns(data['close'], method='log')
            vol = returns.rolling(window=20).std()

            X = pd.DataFrame({
                'returns': returns,
                'volatility': vol,
            }).dropna()
        else:
            X = data[features].dropna()

        X_std = (X - X.mean()) / X.std()

        # Viterbi decoding
        logprob, regimes = self.model.decode(X_std.values)

        regime_series = pd.Series(
            [self.regime_labels[r] for r in regimes],
            index=X.index
        )

        return regime_series, logprob

    def predict_proba(
        self,
        data: pd.DataFrame,
        features: list[str] = None,
    ) -> pd.DataFrame:
        """
        Predict regime probabilities.

        Args:
            data: DataFrame with market data
            features: List of feature columns

        Returns:
            DataFrame with regime probabilities
        """
        if self.model is None:
            raise ValueError("Model not fitted. Call fit() first.")

        if features is None:
            returns = calculate_returns(data['close'], method='log')
            vol = returns.rolling(window=20).std()

            X = pd.DataFrame({
                'returns': returns,
                'volatility': vol,
            }).dropna()
        else:
            X = data[features].dropna()

        X_std = (X - X.mean()) / X.std()

        # Predict probabilities
        probas = self.model.predict_proba(X_std.values)

        # Create DataFrame
        proba_df = pd.DataFrame(
            probas,
            index=X.index,
            columns=[f'prob_{self.regime_labels[i]}' for i in range(self.n_regimes)]
        )

        return proba_df

    def get_regime_statistics(
        self,
        data: pd.DataFrame,
        regimes: pd.Series,
    ) -> Dict[str, Dict]:
        """
        Calculate statistics for each regime.

        Args:
            data: DataFrame with market data
            regimes: Series with regime predictions

        Returns:
            Dictionary with regime statistics
        """
        returns = calculate_returns(data['close'], method='log')

        stats = {}
        for regime_name in regimes.unique():
            regime_mask = regimes == regime_name
            regime_returns = returns[regime_mask]

            if len(regime_returns) > 0:
                stats[regime_name] = {
                    'count': len(regime_returns),
                    'frequency': len(regime_returns) / len(regimes),
                    'mean_return': regime_returns.mean() * 252,  # Annualized
                    'volatility': regime_returns.std() * np.sqrt(252),
                    'sharpe': (regime_returns.mean() / regime_returns.std() * np.sqrt(252))
                                if regime_returns.std() > 0 else 0,
                    'skewness': regime_returns.skew(),
                    'kurtosis': regime_returns.kurtosis(),
                }

        return stats

    def get_transition_matrix(self) -> pd.DataFrame:
        """
        Get regime transition probability matrix.

        Returns:
            DataFrame with transition probabilities
        """
        if self.model is None:
            raise ValueError("Model not fitted. Call fit() first.")

        trans_matrix = pd.DataFrame(
            self.model.transmat_,
            index=[self.regime_labels[i] for i in range(self.n_regimes)],
            columns=[self.regime_labels[i] for i in range(self.n_regimes)]
        )

        return trans_matrix

    def get_steady_state_probs(self) -> Dict[str, float]:
        """
        Calculate steady-state regime probabilities.

        Returns:
            Dictionary with steady-state probabilities
        """
        if self.model is None:
            raise ValueError("Model not fitted. Call fit() first.")

        # Steady state is eigenvector of transition matrix with eigenvalue 1
        eigenvalues, eigenvectors = np.linalg.eig(self.model.transmat_.T)

        # Find eigenvector for eigenvalue closest to 1
        idx = np.argmin(np.abs(eigenvalues - 1))
        steady_state = np.real(eigenvectors[:, idx])
        steady_state = steady_state / steady_state.sum()

        return {
            self.regime_labels[i]: steady_state[i]
            for i in range(self.n_regimes)
        }

    def _label_regimes(
        self,
        features: pd.DataFrame,
        regimes: np.ndarray,
    ) -> Dict[int, str]:
        """Label regimes based on mean returns."""
        # Calculate mean return for each regime
        regime_returns = {}
        for r in range(self.n_regimes):
            mask = regimes == r
            regime_returns[r] = features.loc[mask, 'returns'].mean()

        # Sort regimes by mean return
        sorted_regimes = sorted(regime_returns.items(), key=lambda x: x[1])

        # Assign labels
        labels = {}
        if self.n_regimes == 2:
            labels[sorted_regimes[0][0]] = 'bear'
            labels[sorted_regimes[1][0]] = 'bull'
        elif self.n_regimes == 3:
            labels[sorted_regimes[0][0]] = 'bear'
            labels[sorted_regimes[1][0]] = 'neutral'
            labels[sorted_regimes[2][0]] = 'bull'
        elif self.n_regimes == 4:
            labels[sorted_regimes[0][0]] = 'crisis'
            labels[sorted_regimes[1][0]] = 'bear'
            labels[sorted_regimes[2][0]] = 'neutral'
            labels[sorted_regimes[3][0]] = 'bull'
        else:
            # Generic labeling
            for i, (regime_id, _) in enumerate(sorted_regimes):
                labels[regime_id] = f'regime_{i}'

        return labels

    def plot_regimes(
        self,
        data: pd.DataFrame,
        regimes: pd.Series,
    ) -> None:
        """
        Plot price series with regime overlays.

        Args:
            data: DataFrame with market data
            regimes: Series with regime predictions
        """
        try:
            import matplotlib.pyplot as plt

            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

            # Plot price
            ax1.plot(data.index, data['close'], label='Close Price', color='black')
            ax1.set_ylabel('Price')
            ax1.legend()
            ax1.grid(True, alpha=0.3)

            # Plot regimes
            regime_colors = {
                'crisis': 'red',
                'bear': 'orange',
                'neutral': 'gray',
                'bull': 'green',
            }

            for regime_name in regimes.unique():
                mask = regimes == regime_name
                color = regime_colors.get(regime_name, 'blue')
                ax2.fill_between(
                    regimes.index,
                    0, 1,
                    where=mask,
                    alpha=0.3,
                    color=color,
                    label=regime_name
                )

            ax2.set_ylabel('Regime')
            ax2.set_xlabel('Date')
            ax2.set_yticks([])
            ax2.legend(loc='upper right')
            ax2.grid(True, alpha=0.3)

            plt.tight_layout()
            plt.show()

        except ImportError:
            logger.warning("matplotlib not available for plotting")
