"""Report generation for backtest results."""
import pandas as pd
import numpy as np
from typing import Dict, Optional, Any
from pathlib import Path
from datetime import datetime

from backtest import BacktestResult
from portfolio import Portfolio
from reports.visualizations import PerformanceVisualizer
from utils import get_logger

logger = get_logger(__name__)


class ReportGenerator:
    """
    Generates comprehensive reports from backtest results.

    Supports:
    - Text reports
    - HTML reports with embedded charts
    - PDF exports (requires additional dependencies)
    """

    def __init__(
        self,
        output_dir: Optional[Path] = None,
    ):
        """
        Initialize report generator.

        Args:
            output_dir: Directory for report output
        """
        if output_dir is None:
            output_dir = Path.cwd() / 'reports'

        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.visualizer = PerformanceVisualizer()

    def generate_text_report(
        self,
        result: BacktestResult,
        strategy_name: str = "Strategy",
        save_path: Optional[Path] = None,
    ) -> str:
        """
        Generate text report from backtest results.

        Args:
            result: BacktestResult object
            strategy_name: Name of strategy
            save_path: Path to save report

        Returns:
            Report string
        """
        metrics = result.performance_metrics

        lines = [
            "=" * 80,
            f"BACKTEST REPORT: {strategy_name}",
            "=" * 80,
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            "=" * 80,
            "SUMMARY",
            "=" * 80,
            f"Period: {result.start_date.strftime('%Y-%m-%d')} to {result.end_date.strftime('%Y-%m-%d')}",
            f"Initial Capital: ${result.initial_capital:,.2f}",
            f"Final Value: ${result.equity_curve.iloc[-1]:,.2f}",
            f"Net Profit: ${result.equity_curve.iloc[-1] - result.initial_capital:,.2f}",
            "",
            "=" * 80,
            "PERFORMANCE METRICS",
            "=" * 80,
            "",
            "Returns:",
            f"  Total Return:              {metrics['total_return']:>12.2%}",
            f"  Annualized Return:         {metrics['annualized_return']:>12.2%}",
            f"  Annualized Volatility:     {metrics['annualized_volatility']:>12.2%}",
            "",
            "Risk-Adjusted Returns:",
            f"  Sharpe Ratio:              {metrics['sharpe_ratio']:>12.2f}",
            f"  Sortino Ratio:             {metrics['sortino_ratio']:>12.2f}",
            f"  Calmar Ratio:              {metrics['calmar_ratio']:>12.2f}",
            "",
            "Risk Metrics:",
            f"  Maximum Drawdown:          {metrics['max_drawdown']:>12.2%}",
            f"  Max DD Duration:           {self._calculate_max_dd_duration(result.drawdown_series):>12} days",
            "",
            "Trading Statistics:",
            f"  Number of Trades:          {metrics['num_trades']:>12}",
            f"  Win Rate:                  {metrics['win_rate']:>12.1%}",
            f"  Profit Factor:             {metrics['profit_factor']:>12.2f}",
            f"  Average Win:               {metrics.get('avg_win', 0):>12.2%}",
            f"  Average Loss:              {metrics.get('avg_loss', 0):>12.2%}",
            "",
        ]

        # Trade analysis
        if len(result.trades) > 0:
            lines.extend([
                "=" * 80,
                "TRADE ANALYSIS",
                "=" * 80,
                "",
                f"Total Trades:              {len(result.trades):>12}",
                f"Total Commission:          ${result.trades['commission'].sum():>11,.2f}",
                f"Total Slippage:            ${result.trades['slippage'].sum():>11,.2f}",
                f"Avg Commission per Trade:  ${result.trades['commission'].mean():>11,.2f}",
                "",
            ])

            # First 10 trades
            lines.extend([
                "First 10 Trades:",
                "",
                result.trades.head(10).to_string(),
                "",
            ])

        # Monthly returns
        lines.extend([
            "=" * 80,
            "MONTHLY RETURNS",
            "=" * 80,
            "",
        ])

        monthly_returns = (1 + result.daily_returns).resample('M').prod() - 1
        monthly_df = pd.DataFrame({
            'Month': monthly_returns.index.strftime('%Y-%m'),
            'Return': monthly_returns.values,
        })
        lines.append(monthly_df.to_string(index=False))
        lines.append("")

        # Period statistics
        lines.extend([
            "=" * 80,
            "PERIOD STATISTICS",
            "=" * 80,
            "",
            "Daily Returns:",
            f"  Mean:                      {result.daily_returns.mean():>12.4%}",
            f"  Median:                    {result.daily_returns.median():>12.4%}",
            f"  Std Dev:                   {result.daily_returns.std():>12.4%}",
            f"  Skewness:                  {result.daily_returns.skew():>12.2f}",
            f"  Kurtosis:                  {result.daily_returns.kurtosis():>12.2f}",
            "",
            "Best/Worst:",
            f"  Best Day:                  {result.daily_returns.max():>12.2%}",
            f"  Worst Day:                 {result.daily_returns.min():>12.2%}",
            f"  Best Month:                {monthly_returns.max():>12.2%}",
            f"  Worst Month:               {monthly_returns.min():>12.2%}",
            "",
        ])

        lines.append("=" * 80)
        lines.append("END OF REPORT")
        lines.append("=" * 80)

        report = "\n".join(lines)

        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            with open(save_path, 'w') as f:
                f.write(report)
            logger.info(f"Saved text report to {save_path}")

        return report

    def generate_html_report(
        self,
        result: BacktestResult,
        strategy_name: str = "Strategy",
        save_path: Optional[Path] = None,
        include_charts: bool = True,
        report_dir: Optional[Path] = None,
    ) -> str:
        """
        Generate HTML report with embedded charts.

        Args:
            result: BacktestResult object
            strategy_name: Name of strategy
            save_path: Path to save report
            include_charts: Include visualization charts
            report_dir: Base directory for report (will create report subdirectory if None)

        Returns:
            HTML string
        """
        metrics = result.performance_metrics

        # Generate charts if requested
        chart_paths = {}
        if include_charts:
            # Create report directory if not provided
            if report_dir is None:
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                report_dir = self.output_dir / f"report_{strategy_name}_{timestamp}"
            else:
                report_dir = Path(report_dir)
            
            report_dir.mkdir(parents=True, exist_ok=True)
            
            # Save charts in report directory for easier relative path referencing
            charts_dir = report_dir / 'charts'
            charts_dir.mkdir(exist_ok=True)

            # Equity curve
            equity_path = charts_dir / 'equity_curve.png'
            self.visualizer.plot_equity_curve(
                result.equity_curve,
                title=f"{strategy_name} - Equity Curve",
                save_path=equity_path
            )
            chart_paths['equity'] = equity_path

            # Drawdown
            dd_path = charts_dir / 'drawdown.png'
            self.visualizer.plot_drawdown(
                result.drawdown_series,
                title=f"{strategy_name} - Drawdown",
                save_path=dd_path
            )
            chart_paths['drawdown'] = dd_path

            # Returns distribution
            returns_path = charts_dir / 'returns_dist.png'
            self.visualizer.plot_returns_distribution(
                result.daily_returns,
                title=f"{strategy_name} - Returns Distribution",
                save_path=returns_path
            )
            chart_paths['returns'] = returns_path

            # Monthly returns
            monthly_path = charts_dir / 'monthly_returns.png'
            self.visualizer.plot_monthly_returns(
                result.daily_returns,
                title=f"{strategy_name} - Monthly Returns",
                save_path=monthly_path
            )
            chart_paths['monthly'] = monthly_path

        # Determine color class for total return
        return_class = "positive" if metrics['total_return'] > 0 else "negative"

        # Build HTML
        html_parts = [
            "<!DOCTYPE html>",
            "<html>",
            "<head>",
            "    <meta charset='utf-8'>",
            f"    <title>Backtest Report - {strategy_name}</title>",
            "    <style>",
            "        body { font-family: Arial, sans-serif; margin: 20px; background-color: #f5f5f5; }",
            "        .container { max-width: 1200px; margin: 0 auto; background-color: white; padding: 30px; box-shadow: 0 0 10px rgba(0,0,0,0.1); }",
            "        h1 { color: #333; border-bottom: 3px solid #4CAF50; padding-bottom: 10px; }",
            "        h2 { color: #555; border-bottom: 2px solid #ddd; padding-bottom: 5px; margin-top: 30px; }",
            "        .metrics { display: grid; grid-template-columns: repeat(3, 1fr); gap: 20px; margin: 20px 0; }",
            "        .metric-card { background: #f9f9f9; padding: 15px; border-radius: 5px; border-left: 4px solid #4CAF50; }",
            "        .metric-label { font-size: 12px; color: #888; text-transform: uppercase; }",
            "        .metric-value { font-size: 24px; font-weight: bold; color: #333; margin-top: 5px; }",
            "        .positive { color: #4CAF50; }",
            "        .negative { color: #f44336; }",
            "        table { width: 100%; border-collapse: collapse; margin: 20px 0; }",
            "        th, td { padding: 12px; text-align: left; border-bottom: 1px solid #ddd; }",
            "        th { background-color: #4CAF50; color: white; }",
            "        tr:hover { background-color: #f5f5f5; }",
            "        .chart { margin: 30px 0; text-align: center; }",
            "        .chart img { max-width: 100%; height: auto; box-shadow: 0 0 5px rgba(0,0,0,0.2); }",
            "        .timestamp { color: #888; font-size: 12px; text-align: right; margin-top: 20px; }",
            "    </style>",
            "</head>",
            "<body>",
            "    <div class='container'>",
            f"        <h1>Backtest Report: {strategy_name}</h1>",
            f"        <p>Period: {result.start_date.strftime('%Y-%m-%d')} to {result.end_date.strftime('%Y-%m-%d')}</p>",
            "",
            "        <h2>Key Metrics</h2>",
            "        <div class='metrics'>",
            f"            <div class='metric-card'>",
            f"                <div class='metric-label'>Total Return</div>",
            f"                <div class='metric-value {return_class}'>{metrics['total_return']:.2%}</div>",
            f"            </div>",
            f"            <div class='metric-card'>",
            f"                <div class='metric-label'>Sharpe Ratio</div>",
            f"                <div class='metric-value'>{metrics['sharpe_ratio']:.2f}</div>",
            f"            </div>",
            f"            <div class='metric-card'>",
            f"                <div class='metric-label'>Max Drawdown</div>",
            f"                <div class='metric-value negative'>{metrics['max_drawdown']:.2%}</div>",
            f"            </div>",
            f"            <div class='metric-card'>",
            f"                <div class='metric-label'>Annualized Return</div>",
            f"                <div class='metric-value'>{metrics['annualized_return']:.2%}</div>",
            f"            </div>",
            f"            <div class='metric-card'>",
            f"                <div class='metric-label'>Win Rate</div>",
            f"                <div class='metric-value'>{metrics['win_rate']:.1%}</div>",
            f"            </div>",
            f"            <div class='metric-card'>",
            f"                <div class='metric-label'>Number of Trades</div>",
            f"                <div class='metric-value'>{metrics['num_trades']}</div>",
            f"            </div>",
            "        </div>",
            "",
        ]

        # Add charts
        if include_charts and chart_paths:
            html_parts.extend([
                "        <h2>Performance Charts</h2>",
                "",
            ])

            for chart_name, chart_path in chart_paths.items():
                html_parts.extend([
                    f"        <div class='chart'>",
                    f"            <img src='charts/{chart_path.name}' alt='{chart_name}'>",
                    f"        </div>",
                ])

        # Add detailed metrics table
        html_parts.extend([
            "        <h2>Detailed Metrics</h2>",
            "        <table>",
            "            <tr><th>Metric</th><th>Value</th></tr>",
            f"            <tr><td>Initial Capital</td><td>${result.initial_capital:,.2f}</td></tr>",
            f"            <tr><td>Final Value</td><td>${result.equity_curve.iloc[-1]:,.2f}</td></tr>",
            f"            <tr><td>Net Profit</td><td>${result.equity_curve.iloc[-1] - result.initial_capital:,.2f}</td></tr>",
            f"            <tr><td>Annualized Volatility</td><td>{metrics['annualized_volatility']:.2%}</td></tr>",
            f"            <tr><td>Sortino Ratio</td><td>{metrics['sortino_ratio']:.2f}</td></tr>",
            f"            <tr><td>Calmar Ratio</td><td>{metrics['calmar_ratio']:.2f}</td></tr>",
            f"            <tr><td>Profit Factor</td><td>{metrics['profit_factor']:.2f}</td></tr>",
            "        </table>",
            "",
        ])

        # Add trades table
        if len(result.trades) > 0:
            html_parts.extend([
                "        <h2>Recent Trades</h2>",
                "        <table>",
                "            <tr><th>Date</th><th>Price</th><th>Size</th><th>Value</th><th>Commission</th></tr>",
            ])

            for idx, row in result.trades.head(20).iterrows():
                html_parts.append(
                    f"            <tr><td>{idx}</td><td>${row['price']:.2f}</td><td>{row['size']:.2f}</td>"
                    f"<td>${row['value']:,.2f}</td><td>${row['commission']:.2f}</td></tr>"
                )

            html_parts.extend([
                "        </table>",
                "",
            ])

        # Footer
        html_parts.extend([
            f"        <div class='timestamp'>Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</div>",
            "    </div>",
            "</body>",
            "</html>",
        ])

        html = "\n".join(html_parts)

        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            with open(save_path, 'w') as f:
                f.write(html)
            logger.info(f"Saved HTML report to {save_path}")

        return html

    def generate_full_report(
        self,
        result: BacktestResult,
        strategy_name: str = "Strategy",
        format: str = 'both',  # 'text', 'html', or 'both'
    ) -> Dict[str, Path]:
        """
        Generate full report in multiple formats.

        Args:
            result: BacktestResult object
            strategy_name: Name of strategy
            format: Output format(s)

        Returns:
            Dictionary of format -> file path
        """
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        report_dir = self.output_dir / f"report_{strategy_name}_{timestamp}"
        report_dir.mkdir(parents=True, exist_ok=True)

        output_paths = {}

        if format in ['text', 'both']:
            text_path = report_dir / 'report.txt'
            self.generate_text_report(result, strategy_name, save_path=text_path)
            output_paths['text'] = text_path

        if format in ['html', 'both']:
            html_path = report_dir / 'report.html'
            self.generate_html_report(result, strategy_name, save_path=html_path, report_dir=report_dir)
            output_paths['html'] = html_path

        logger.info(f"Generated full report in {report_dir}")

        return output_paths

    def _calculate_max_dd_duration(self, drawdown: pd.Series) -> int:
        """Calculate maximum drawdown duration in days."""
        is_dd = drawdown < 0
        dd_periods = is_dd.astype(int).diff().fillna(0)

        current_duration = 0
        max_duration = 0

        for val in is_dd:
            if val:
                current_duration += 1
                max_duration = max(max_duration, current_duration)
            else:
                current_duration = 0

        return max_duration
