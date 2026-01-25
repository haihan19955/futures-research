"""Tests for volatility analysis modules."""
import pytest
import pandas as pd
import numpy as np

from research.volatility.realized_vol import RealizedVolatility
from research.volatility.vol_clustering import VolatilityClustering


class TestRealizedVolatility:
    """Tests for realized volatility analysis."""

    def test_close_to_close_vol(self, sample_ohlcv_data):
        """Test close-to-close volatility calculation."""
        vol_analyzer = RealizedVolatility(annualization_factor=252)
        vol = vol_analyzer.calculate_close_to_close(sample_ohlcv_data, window=20)

        assert isinstance(vol, pd.Series)
        assert len(vol) == len(sample_ohlcv_data)
        # First 19 values should be NaN
        assert vol.iloc[:19].isna().all()
        # Rest should be positive
        assert (vol.iloc[20:] > 0).all()

    def test_parkinson_vol(self, sample_ohlcv_data):
        """Test Parkinson volatility estimator."""
        vol_analyzer = RealizedVolatility()
        vol = vol_analyzer.calculate_parkinson(sample_ohlcv_data, window=20)

        assert isinstance(vol, pd.Series)
        assert (vol.dropna() > 0).all()

    def test_all_estimators(self, sample_ohlcv_data):
        """Test all volatility estimators together."""
        vol_analyzer = RealizedVolatility()
        all_vols = vol_analyzer.calculate_all_estimators(sample_ohlcv_data, window=20)

        assert isinstance(all_vols, pd.DataFrame)
        expected_cols = ['close_to_close', 'parkinson', 'garman_klass',
                        'rogers_satchell', 'yang_zhang']
        assert all(col in all_vols.columns for col in expected_cols)

    def test_volatility_cone(self, sample_ohlcv_data):
        """Test volatility cone calculation."""
        vol_analyzer = RealizedVolatility()
        cone = vol_analyzer.calculate_cone(sample_ohlcv_data, windows=[10, 20, 30])

        assert isinstance(cone, pd.DataFrame)
        assert len(cone) == 3
        assert 'window' in cone.columns
        assert 'mean' in cone.columns
        assert 'p50' in cone.columns

    def test_vol_regime_analysis(self, sample_ohlcv_data):
        """Test volatility regime classification."""
        vol_analyzer = RealizedVolatility()
        regime_df = vol_analyzer.analyze_vol_regime(sample_ohlcv_data, window=20)

        assert isinstance(regime_df, pd.DataFrame)
        assert 'volatility' in regime_df.columns
        assert 'regime' in regime_df.columns
        assert set(regime_df['regime'].dropna().unique()).issubset({'low', 'medium', 'high'})

    def test_summary_statistics(self, sample_ohlcv_data):
        """Test volatility summary statistics."""
        vol_analyzer = RealizedVolatility()
        stats = vol_analyzer.get_summary_statistics(sample_ohlcv_data, window=20)

        assert isinstance(stats, dict)
        assert 'current' in stats
        assert 'mean' in stats
        assert 'regime' in stats


class TestVolatilityClustering:
    """Tests for volatility clustering analysis."""

    def test_autocorrelation(self, sample_ohlcv_data):
        """Test autocorrelation calculation."""
        clustering = VolatilityClustering()
        acf = clustering.calculate_autocorrelation(sample_ohlcv_data, max_lag=10)

        assert isinstance(acf, pd.Series)
        assert len(acf) == 10
        assert all(-1 <= val <= 1 for val in acf.dropna())

    def test_ljung_box_test(self, sample_ohlcv_data):
        """Test Ljung-Box test."""
        clustering = VolatilityClustering()
        result = clustering.ljung_box_test(sample_ohlcv_data, lags=10)

        assert isinstance(result, dict)
        assert 'statistic' in result
        assert 'p_value' in result
        assert 'significant' in result
        assert isinstance(result['significant'], bool)

    def test_volatility_persistence(self, sample_ohlcv_data):
        """Test volatility persistence calculation."""
        clustering = VolatilityClustering()
        persistence = clustering.calculate_volatility_persistence(sample_ohlcv_data, window=20)

        assert isinstance(persistence, float)
        assert -1 <= persistence <= 1

    def test_identify_clusters(self, sample_ohlcv_data):
        """Test volatility cluster identification."""
        clustering = VolatilityClustering()
        clusters = clustering.identify_volatility_clusters(sample_ohlcv_data, window=20)

        assert isinstance(clusters, pd.DataFrame)
        assert 'volatility' in clusters.columns
        assert 'high_vol_cluster' in clusters.columns
        assert 'low_vol_cluster' in clusters.columns

    def test_garch_like_vol(self, sample_ohlcv_data):
        """Test GARCH-like volatility calculation."""
        clustering = VolatilityClustering()
        garch_vol = clustering.calculate_garch_like_vol(sample_ohlcv_data)

        assert isinstance(garch_vol, pd.Series)
        assert len(garch_vol) == len(sample_ohlcv_data)
        assert (garch_vol.dropna() > 0).all()
