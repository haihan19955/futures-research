"""Continuous futures contract construction."""
from datetime import datetime
from typing import List, Optional, Dict
import pandas as pd
import numpy as np

from data.loaders.base_loader import BaseDataLoader
from data.continuous.roll_rules import BaseRollRule, get_roll_rule
from utils import get_logger, parse_contract_symbol, get_expiry_date

logger = get_logger(__name__)


class ContinuousContract:
    """
    Constructs continuous futures contracts from individual contract data.

    Handles rolling between contracts and price adjustments.
    """

    def __init__(
        self,
        data_loader: BaseDataLoader,
        roll_rule: BaseRollRule,
        adjustment_method: str = "panama",
    ):
        """
        Initialize continuous contract builder.

        Args:
            data_loader: Data loader instance
            roll_rule: Roll rule for determining contract switches
            adjustment_method: Price adjustment method
                - 'panama': Panama canal (backward ratio adjustment)
                - 'ratio': Ratio adjustment
                - 'difference': Difference adjustment
                - 'none': No adjustment (perpetual differences)
        """
        self.data_loader = data_loader
        self.roll_rule = roll_rule
        self.adjustment_method = adjustment_method

        if adjustment_method not in ['panama', 'ratio', 'difference', 'none']:
            raise ValueError(f"Unknown adjustment method: {adjustment_method}")

    def build_continuous_series(
        self,
        root_symbol: str,
        start_date: datetime,
        end_date: datetime,
        contract_symbols: List[str],
        resolution: str = "daily",
    ) -> pd.DataFrame:
        """
        Build continuous futures series from individual contracts.

        Args:
            root_symbol: Root symbol (e.g., 'ES')
            start_date: Start date
            end_date: End date
            contract_symbols: List of contract symbols in chronological order
                            (e.g., ['ESH23', 'ESM23', 'ESU23'])
            resolution: Data resolution

        Returns:
            DataFrame with continuous series and roll information
        """
        logger.info(
            f"Building continuous series for {root_symbol} "
            f"from {start_date} to {end_date}"
        )

        # Load all contract data
        contract_data = {}
        for symbol in contract_symbols:
            try:
                df = self.data_loader.load_data(
                    symbol=symbol,
                    start_date=start_date,
                    end_date=end_date,
                    resolution=resolution,
                )
                if not df.empty:
                    contract_data[symbol] = df
            except Exception as e:
                logger.warning(f"Failed to load {symbol}: {e}")

        if not contract_data:
            raise ValueError("No contract data loaded")

        # Build continuous series by stitching contracts
        continuous_df = self._stitch_contracts(
            contract_data=contract_data,
            contract_symbols=contract_symbols,
            start_date=start_date,
            end_date=end_date,
        )

        # Apply price adjustment
        if self.adjustment_method != 'none':
            continuous_df = self._adjust_prices(continuous_df)

        logger.info(
            f"Built continuous series with {len(continuous_df)} rows, "
            f"{continuous_df['active_contract'].nunique()} rolls"
        )

        return continuous_df

    def _stitch_contracts(
        self,
        contract_data: Dict[str, pd.DataFrame],
        contract_symbols: List[str],
        start_date: datetime,
        end_date: datetime,
    ) -> pd.DataFrame:
        """
        Stitch individual contracts together.

        Args:
            contract_data: Dictionary of contract DataFrames
            contract_symbols: List of contract symbols
            start_date: Start date
            end_date: End date

        Returns:
            Stitched DataFrame with 'active_contract' column
        """
        result_rows = []
        current_contract_idx = 0

        # Get all unique dates
        all_dates = set()
        for df in contract_data.values():
            all_dates.update(df.index)
        all_dates = sorted(all_dates)

        # Filter date range
        all_dates = [d for d in all_dates if start_date <= d <= end_date]

        for date in all_dates:
            current_symbol = contract_symbols[current_contract_idx]

            # Check if we should roll to next contract
            if current_contract_idx < len(contract_symbols) - 1:
                next_symbol = contract_symbols[current_contract_idx + 1]

                # Get data up to this date
                current_data = contract_data[current_symbol].loc[:date]
                next_data = contract_data[next_symbol].loc[:date]

                # Parse expiry date
                root, month, year = parse_contract_symbol(current_symbol)
                expiry_date = get_expiry_date(root, year, month) if month and year else date

                # Check roll rule
                if self.roll_rule.should_roll(
                    current_contract_data=current_data,
                    next_contract_data=next_data,
                    current_date=date,
                    expiry_date=expiry_date,
                ):
                    logger.info(
                        f"Rolling from {current_symbol} to {next_symbol} on {date}"
                    )
                    current_contract_idx += 1
                    current_symbol = next_symbol

            # Get data for current active contract
            if date in contract_data[current_symbol].index:
                row = contract_data[current_symbol].loc[date].copy()
                row['active_contract'] = current_symbol
                row['date'] = date
                result_rows.append(row)

        # Create DataFrame
        result_df = pd.DataFrame(result_rows)
        result_df.set_index('date', inplace=True)
        result_df.index.name = 'timestamp'

        return result_df

    def _adjust_prices(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply price adjustments for continuous series.

        Args:
            df: Continuous DataFrame with 'active_contract' column

        Returns:
            Price-adjusted DataFrame
        """
        logger.info(f"Applying {self.adjustment_method} price adjustment")

        df = df.copy()

        # Find roll dates
        roll_dates = df.index[df['active_contract'].ne(df['active_contract'].shift())]

        if len(roll_dates) == 0:
            return df  # No rolls, no adjustment needed

        price_cols = ['open', 'high', 'low', 'close']

        if self.adjustment_method == 'panama':
            # Panama canal: backward ratio adjustment
            adjustment_factor = 1.0

            for i in range(len(roll_dates) - 1, -1, -1):
                roll_date = roll_dates[i]
                roll_idx = df.index.get_loc(roll_date)

                if roll_idx == 0:
                    continue

                # Get prices before and after roll
                prev_close = df[price_cols].iloc[roll_idx - 1]['close']
                roll_open = df[price_cols].iloc[roll_idx]['close']

                # Calculate ratio
                ratio = prev_close / roll_open if roll_open != 0 else 1.0

                # Apply adjustment to all data from roll date onwards
                df.loc[roll_date:, price_cols] *= ratio

        elif self.adjustment_method == 'ratio':
            # Ratio adjustment (forward)
            for i in range(len(roll_dates)):
                if i == 0:
                    continue

                roll_date = roll_dates[i]
                prev_roll_date = roll_dates[i - 1]
                roll_idx = df.index.get_loc(roll_date)

                # Get ratio at roll
                prev_close = df[price_cols].iloc[roll_idx - 1]['close']
                roll_close = df[price_cols].iloc[roll_idx]['close']

                ratio = roll_close / prev_close if prev_close != 0 else 1.0

                # Apply to historical data
                df.loc[:prev_roll_date, price_cols] /= ratio

        elif self.adjustment_method == 'difference':
            # Difference adjustment (backward)
            for i in range(len(roll_dates) - 1, -1, -1):
                roll_date = roll_dates[i]
                roll_idx = df.index.get_loc(roll_date)

                if roll_idx == 0:
                    continue

                # Get price difference at roll
                prev_close = df[price_cols].iloc[roll_idx - 1]['close']
                roll_close = df[price_cols].iloc[roll_idx]['close']

                diff = prev_close - roll_close

                # Apply to all data from roll date onwards
                df.loc[roll_date:, price_cols] += diff

        return df

    def get_roll_schedule(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Extract roll schedule from continuous contract data.

        Args:
            df: Continuous contract DataFrame

        Returns:
            DataFrame with roll information
        """
        roll_dates = df.index[df['active_contract'].ne(df['active_contract'].shift())]

        if len(roll_dates) == 0:
            return pd.DataFrame(columns=['date', 'from_contract', 'to_contract'])

        rolls = []
        for i in range(1, len(roll_dates)):
            prev_date = roll_dates[i - 1]
            roll_date = roll_dates[i]

            from_contract = df.loc[prev_date, 'active_contract']
            to_contract = df.loc[roll_date, 'active_contract']

            rolls.append({
                'date': roll_date,
                'from_contract': from_contract,
                'to_contract': to_contract,
            })

        return pd.DataFrame(rolls)
