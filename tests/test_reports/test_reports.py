"""Tests for reporting module."""
import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import matplotlib.pyplot as plt

from reports import ReportGenerator, PerformanceVisualizer
from backtest import Backtester
from strategies import MomentumStrategy


class TestPerformanceVisualizer:
    """Tests for PerformanceVisualizer class."""

    def test_initialization(self):
        """Test visualizer initialization."""
        viz = PerformanceVisualizer()
        assert viz.figsize == (12, 8)

    def test_plot_equity_curve(self, sample_ohlcv_data):
        """Test equity curve plotting."""
        viz = PerformanceVisualizer()

        # Create sample equity curve
        equity = pd.Series(
            np.cumsum(np.random.randn(100)) + 100000,
            index=pd.date_range('2023-01-01', periods=100)
        )

        fig = viz.plot_equity_curve(equity, title="Test Equity")

        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_plot_drawdown(self):
        """Test drawdown plotting."""
        viz = PerformanceVisualizer()

        # Create sample drawdown
        drawdown = pd.Series(
            -np.abs(np.random.randn(100) * 0.05),
            index=pd.date_range('2023-01-01', periods=100)
        )

        fig = viz.plot_drawdown(drawdown, title="Test Drawdown")

        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_plot_returns_distribution(self):
        """Test returns distribution plotting."""
        viz = PerformanceVisualizer()

        # Create sample returns
        returns = pd.Series(
            np.random.randn(100) * 0.01,
            index=pd.date_range('2023-01-01', periods=100)
        )

        fig = viz.plot_returns_distribution(returns, title="Test Returns")

        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_plot_monthly_returns(self):
        """Test monthly returns heatmap."""
        viz = PerformanceVisualizer()

        # Create sample returns for multiple months
        returns = pd.Series(
            np.random.randn(250) * 0.01,
            index=pd.date_range('2023-01-01', periods=250)
        )

        fig = viz.plot_monthly_returns(returns, title="Test Monthly")

        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_plot_rolling_metrics(self):
        """Test rolling metrics plotting."""
        viz = PerformanceVisualizer()

        # Create sample returns
        returns = pd.Series(
            np.random.randn(200) * 0.01,
            index=pd.date_range('2023-01-01', periods=200)
        )

        fig = viz.plot_rolling_metrics(returns, window=30, title="Test Rolling")

        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_plot_trade_analysis(self):
        """Test trade analysis plotting."""
        viz = PerformanceVisualizer()

        # Create sample trades DataFrame
        trades = pd.DataFrame({
            'realized_pnl': np.random.randn(20) * 1000,
            'quantity': np.random.randint(1, 10, 20),
            'holding_period': np.random.randint(1, 30, 20),
        }, index=pd.date_range('2023-01-01', periods=20))

        fig = viz.plot_trade_analysis(trades, title="Test Trades")

        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_create_performance_dashboard(self):
        """Test performance dashboard creation."""
        viz = PerformanceVisualizer()

        # Create sample data
        dates = pd.date_range('2023-01-01', periods=200)
        equity = pd.Series(np.cumsum(np.random.randn(200)) + 100000, index=dates)
        drawdown = pd.Series(-np.abs(np.random.randn(200) * 0.05), index=dates)
        returns = pd.Series(np.random.randn(200) * 0.01, index=dates)

        fig = viz.create_performance_dashboard(
            equity=equity,
            drawdown=drawdown,
            returns=returns,
        )

        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_save_plot(self):
        """Test saving plot to file."""
        viz = PerformanceVisualizer()

        equity = pd.Series(
            np.cumsum(np.random.randn(100)) + 100000,
            index=pd.date_range('2023-01-01', periods=100)
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = Path(tmpdir) / 'test_equity.png'
            fig = viz.plot_equity_curve(equity, save_path=save_path)

            assert save_path.exists()
            plt.close(fig)


class TestReportGenerator:
    """Tests for ReportGenerator class."""

    def test_initialization(self):
        """Test report generator initialization."""
        with tempfile.TemporaryDirectory() as tmpdir:
            generator = ReportGenerator(output_dir=tmpdir)
            assert generator.output_dir == Path(tmpdir)
            assert generator.output_dir.exists()

    def test_generate_text_report(self, sample_ohlcv_data):
        """Test text report generation."""
        # Run backtest to get results
        strategy = MomentumStrategy(fast_period=10, slow_period=20)
        backtester = Backtester(initial_capital=100000.0)
        result = backtester.run(strategy, sample_ohlcv_data, verbose=False)

        # Generate report
        with tempfile.TemporaryDirectory() as tmpdir:
            generator = ReportGenerator(output_dir=tmpdir)
            report = generator.generate_text_report(
                result,
                strategy_name="TestStrategy",
            )

            assert isinstance(report, str)
            assert "BACKTEST REPORT" in report
            assert "TestStrategy" in report
            assert "PERFORMANCE METRICS" in report
            assert "Sharpe Ratio" in report

    def test_save_text_report(self, sample_ohlcv_data):
        """Test saving text report to file."""
        strategy = MomentumStrategy(fast_period=10, slow_period=20)
        backtester = Backtester(initial_capital=100000.0)
        result = backtester.run(strategy, sample_ohlcv_data, verbose=False)

        with tempfile.TemporaryDirectory() as tmpdir:
            generator = ReportGenerator(output_dir=tmpdir)
            save_path = Path(tmpdir) / 'report.txt'

            report = generator.generate_text_report(
                result,
                strategy_name="TestStrategy",
                save_path=save_path,
            )

            assert save_path.exists()

            # Read and verify content
            with open(save_path, 'r') as f:
                content = f.read()
                assert content == report

    def test_generate_html_report(self, sample_ohlcv_data):
        """Test HTML report generation."""
        strategy = MomentumStrategy(fast_period=10, slow_period=20)
        backtester = Backtester(initial_capital=100000.0)
        result = backtester.run(strategy, sample_ohlcv_data, verbose=False)

        with tempfile.TemporaryDirectory() as tmpdir:
            generator = ReportGenerator(output_dir=tmpdir)
            html = generator.generate_html_report(
                result,
                strategy_name="TestStrategy",
                include_charts=False,  # Skip charts for speed
            )

            assert isinstance(html, str)
            assert "<!DOCTYPE html>" in html
            assert "TestStrategy" in html
            assert "Total Return" in html
            assert "Sharpe Ratio" in html

    def test_save_html_report(self, sample_ohlcv_data):
        """Test saving HTML report to file."""
        strategy = MomentumStrategy(fast_period=10, slow_period=20)
        backtester = Backtester(initial_capital=100000.0)
        result = backtester.run(strategy, sample_ohlcv_data, verbose=False)

        with tempfile.TemporaryDirectory() as tmpdir:
            generator = ReportGenerator(output_dir=tmpdir)
            save_path = Path(tmpdir) / 'report.html'

            html = generator.generate_html_report(
                result,
                strategy_name="TestStrategy",
                save_path=save_path,
                include_charts=False,
            )

            assert save_path.exists()

    def test_generate_html_with_charts(self, sample_ohlcv_data):
        """Test HTML report with embedded charts."""
        strategy = MomentumStrategy(fast_period=10, slow_period=20)
        backtester = Backtester(initial_capital=100000.0)
        result = backtester.run(strategy, sample_ohlcv_data, verbose=False)

        with tempfile.TemporaryDirectory() as tmpdir:
            generator = ReportGenerator(output_dir=tmpdir)
            save_path = Path(tmpdir) / 'report.html'

            html = generator.generate_html_report(
                result,
                strategy_name="TestStrategy",
                save_path=save_path,
                include_charts=True,
            )

            # Check that charts were created
            charts_dir = Path(tmpdir) / 'charts'
            assert charts_dir.exists()

            # Should have multiple chart files
            chart_files = list(charts_dir.glob('*.png'))
            assert len(chart_files) > 0

    def test_generate_full_report(self, sample_ohlcv_data):
        """Test full report generation in multiple formats."""
        strategy = MomentumStrategy(fast_period=10, slow_period=20)
        backtester = Backtester(initial_capital=100000.0)
        result = backtester.run(strategy, sample_ohlcv_data, verbose=False)

        with tempfile.TemporaryDirectory() as tmpdir:
            generator = ReportGenerator(output_dir=tmpdir)

            paths = generator.generate_full_report(
                result,
                strategy_name="TestStrategy",
                format='both',
            )

            assert 'text' in paths
            assert 'html' in paths
            assert paths['text'].exists()
            assert paths['html'].exists()

    def test_generate_text_only_report(self, sample_ohlcv_data):
        """Test generating text report only."""
        strategy = MomentumStrategy(fast_period=10, slow_period=20)
        backtester = Backtester(initial_capital=100000.0)
        result = backtester.run(strategy, sample_ohlcv_data, verbose=False)

        with tempfile.TemporaryDirectory() as tmpdir:
            generator = ReportGenerator(output_dir=tmpdir)

            paths = generator.generate_full_report(
                result,
                strategy_name="TestStrategy",
                format='text',
            )

            assert 'text' in paths
            assert 'html' not in paths

    def test_generate_html_only_report(self, sample_ohlcv_data):
        """Test generating HTML report only."""
        strategy = MomentumStrategy(fast_period=10, slow_period=20)
        backtester = Backtester(initial_capital=100000.0)
        result = backtester.run(strategy, sample_ohlcv_data, verbose=False)

        with tempfile.TemporaryDirectory() as tmpdir:
            generator = ReportGenerator(output_dir=tmpdir)

            paths = generator.generate_full_report(
                result,
                strategy_name="TestStrategy",
                format='html',
            )

            assert 'html' in paths
            assert 'text' not in paths

    def test_report_with_trades(self, sample_ohlcv_data):
        """Test report generation with trade data."""
        strategy = MomentumStrategy(fast_period=10, slow_period=20)
        backtester = Backtester(initial_capital=100000.0)
        result = backtester.run(strategy, sample_ohlcv_data, verbose=False)

        with tempfile.TemporaryDirectory() as tmpdir:
            generator = ReportGenerator(output_dir=tmpdir)

            report = generator.generate_text_report(
                result,
                strategy_name="TestStrategy",
            )

            if len(result.trades) > 0:
                assert "TRADE ANALYSIS" in report
                assert "Total Commission" in report
