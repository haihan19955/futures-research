"""Term structure curve analysis for futures."""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from datetime import datetime

from ...utils import get_logger

logger = get_logger(__name__)


class CurveAnalyzer:
    """
    Analyze futures term structure curves.

    Provides tools for analyzing contango, backwardation, and curve dynamics.
    """

    def __init__(self):
        """Initialize curve analyzer."""
        pass

    def calculate_curve_slope(
        self,
        front_contract: pd.Series,
        back_contract: pd.Series,
        normalize: bool = True,
    ) -> pd.Series:
        """
        Calculate term structure slope.

        Args:
            front_contract: Front contract prices
            back_contract: Back contract prices
            normalize: Whether to normalize by front price

        Returns:
            Series with slope (positive = contango, negative = backwardation)
        """
        if normalize:
            slope = (back_contract - front_contract) / front_contract
        else:
            slope = back_contract - front_contract

        return slope

    def classify_curve_state(
        self,
        front_contract: pd.Series,
        back_contract: pd.Series,
        threshold: float = 0.005,
    ) -> pd.Series:
        """
        Classify curve state (contango/flat/backwardation).

        Args:
            front_contract: Front contract prices
            back_contract: Back contract prices
            threshold: Threshold for flat classification

        Returns:
            Series with curve state labels
        """
        slope = self.calculate_curve_slope(front_contract, back_contract)

        state = pd.Series('flat', index=slope.index)
        state[slope > threshold] = 'contango'
        state[slope < -threshold] = 'backwardation'

        return state

    def calculate_roll_yield(
        self,
        front_contract: pd.Series,
        back_contract: pd.Series,
        days_to_roll: int = 30,
    ) -> pd.Series:
        """
        Calculate expected roll yield.

        Args:
            front_contract: Front contract prices
            back_contract: Back contract prices
            days_to_roll: Days until roll

        Returns:
            Series with annualized roll yield
        """
        # Roll yield = (Front - Back) / Back * (365 / days_to_roll)
        roll_yield = (front_contract - back_contract) / back_contract
        annualized = roll_yield * (365 / days_to_roll)

        return annualized

    def analyze_curve_dynamics(
        self,
        contracts: Dict[str, pd.Series],
        date: datetime = None,
    ) -> Dict:
        """
        Analyze current curve dynamics across multiple contracts.

        Args:
            contracts: Dictionary of {contract_name: price_series}
            date: Date to analyze (uses last available if None)

        Returns:
            Dictionary with curve analysis
        """
        if date is None:
            # Use latest date where all contracts have data
            valid_dates = None
            for series in contracts.values():
                if valid_dates is None:
                    valid_dates = set(series.dropna().index)
                else:
                    valid_dates &= set(series.dropna().index)

            if not valid_dates:
                return {}

            date = max(valid_dates)

        # Extract prices at date
        prices = {}
        for name, series in contracts.items():
            if date in series.index and pd.notna(series[date]):
                prices[name] = series[date]

        if len(prices) < 2:
            return {}

        # Sort by contract month
        sorted_contracts = sorted(prices.items())
        contract_names = [c[0] for c in sorted_contracts]
        price_levels = [c[1] for c in sorted_contracts]

        # Calculate spreads
        spreads = [price_levels[i + 1] - price_levels[i]
                   for i in range(len(price_levels) - 1)]

        # Calculate slope
        if len(price_levels) >= 2:
            overall_slope = (price_levels[-1] - price_levels[0]) / price_levels[0]
        else:
            overall_slope = 0.0

        # Determine curve shape
        if overall_slope > 0.01:
            curve_shape = 'contango'
        elif overall_slope < -0.01:
            curve_shape = 'backwardation'
        else:
            curve_shape = 'flat'

        return {
            'date': date,
            'contracts': contract_names,
            'prices': price_levels,
            'spreads': spreads,
            'overall_slope': overall_slope,
            'curve_shape': curve_shape,
            'front_price': price_levels[0],
            'back_price': price_levels[-1],
        }

    def calculate_butterfly_spread(
        self,
        front: pd.Series,
        middle: pd.Series,
        back: pd.Series,
    ) -> pd.Series:
        """
        Calculate butterfly spread.

        Measures curvature of term structure.

        Args:
            front: Front contract prices
            middle: Middle contract prices
            back: Back contract prices

        Returns:
            Series with butterfly spread
        """
        # Butterfly = (Front + Back) / 2 - Middle
        butterfly = (front + back) / 2 - middle

        return butterfly

    def analyze_carry(
        self,
        spot_prices: pd.Series,
        futures_prices: pd.Series,
        days_to_expiry: pd.Series,
    ) -> pd.DataFrame:
        """
        Analyze carry (basis and implied yield).

        Args:
            spot_prices: Spot/front contract prices
            futures_prices: Further out futures prices
            days_to_expiry: Days until futures expiry

        Returns:
            DataFrame with carry analysis
        """
        # Basis = Futures - Spot
        basis = futures_prices - spot_prices

        # Basis as percentage
        basis_pct = basis / spot_prices

        # Implied carry yield (annualized)
        carry_yield = (basis / spot_prices) * (365 / days_to_expiry)

        result = pd.DataFrame({
            'spot': spot_prices,
            'futures': futures_prices,
            'basis': basis,
            'basis_pct': basis_pct,
            'carry_yield': carry_yield,
            'days_to_expiry': days_to_expiry,
        })

        return result

    def detect_curve_inversions(
        self,
        contracts: Dict[str, pd.Series],
        min_inversion: float = 0.01,
    ) -> pd.DataFrame:
        """
        Detect curve inversions (backwardation events).

        Args:
            contracts: Dictionary of contract price series
            min_inversion: Minimum inversion percentage to flag

        Returns:
            DataFrame with inversion events
        """
        # Get common dates
        common_index = None
        for series in contracts.values():
            if common_index is None:
                common_index = series.dropna().index
            else:
                common_index = common_index.intersection(series.dropna().index)

        inversions = []

        # Sort contracts by name (assuming chronological)
        sorted_contracts = sorted(contracts.items())

        for i in range(len(sorted_contracts) - 1):
            front_name, front_series = sorted_contracts[i]
            back_name, back_series = sorted_contracts[i + 1]

            # Calculate spread
            spread_pct = (front_series - back_series) / back_series

            # Find inversions
            is_inverted = spread_pct > min_inversion

            for date in common_index:
                if date in is_inverted.index and is_inverted[date]:
                    inversions.append({
                        'date': date,
                        'front_contract': front_name,
                        'back_contract': back_name,
                        'front_price': front_series[date],
                        'back_price': back_series[date],
                        'inversion_pct': spread_pct[date] * 100,
                    })

        return pd.DataFrame(inversions)

    def calculate_term_structure_pca(
        self,
        contracts: Dict[str, pd.Series],
        n_components: int = 3,
    ) -> Dict:
        """
        Principal component analysis of term structure movements.

        Args:
            contracts: Dictionary of contract price series
            n_components: Number of principal components

        Returns:
            Dictionary with PCA results
        """
        from sklearn.decomposition import PCA

        # Align all series
        df = pd.DataFrame(contracts)
        df_returns = df.pct_change().dropna()

        if len(df_returns) < n_components:
            logger.warning("Not enough data for PCA")
            return {}

        # Perform PCA
        pca = PCA(n_components=n_components)
        components = pca.fit_transform(df_returns)

        # Create results
        component_names = [f'PC{i + 1}' for i in range(n_components)]
        principal_components = pd.DataFrame(
            components,
            index=df_returns.index,
            columns=component_names
        )

        loadings = pd.DataFrame(
            pca.components_.T,
            index=df_returns.columns,
            columns=component_names
        )

        return {
            'principal_components': principal_components,
            'loadings': loadings,
            'explained_variance': pca.explained_variance_ratio_,
            'total_variance_explained': pca.explained_variance_ratio_.sum(),
        }
