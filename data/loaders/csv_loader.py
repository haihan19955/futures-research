"""CSV data loader for custom data formats."""
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict
import pandas as pd

from .base_loader import BaseDataLoader
from ...utils import get_logger

logger = get_logger(__name__)


class CSVDataLoader(BaseDataLoader):
    """
    Generic CSV data loader.

    Loads market data from CSV files with configurable format.
    """

    def __init__(
        self,
        data_directory: str,
        date_column: str = "date",
        date_format: str = "%Y-%m-%d",
        column_mapping: Optional[Dict[str, str]] = None,
    ):
        """
        Initialize CSV data loader.

        Args:
            data_directory: Path to directory containing CSV files
            date_column: Name of date column
            date_format: Date format string
            column_mapping: Optional mapping from CSV columns to standard columns
                           e.g., {'Date': 'date', 'Open': 'open', ...}
        """
        self.data_directory = Path(data_directory)
        self.date_column = date_column
        self.date_format = date_format
        self.column_mapping = column_mapping or {}

        if not self.data_directory.exists():
            logger.warning(f"CSV data directory does not exist: {self.data_directory}")
            self.data_directory.mkdir(parents=True, exist_ok=True)

    def load_data(
        self,
        symbol: str,
        start_date: datetime,
        end_date: datetime,
        resolution: str = "daily",
    ) -> pd.DataFrame:
        """
        Load data from CSV file.

        Args:
            symbol: Symbol (used as filename)
            start_date: Start date
            end_date: End date
            resolution: Resolution (used in filename if available)

        Returns:
            DataFrame with OHLCV data
        """
        logger.info(f"Loading {symbol} from CSV")

        # Construct file path
        csv_file = self.data_directory / f"{symbol}.csv"

        if not csv_file.exists():
            # Try with resolution suffix
            csv_file = self.data_directory / f"{symbol}_{resolution}.csv"

        if not csv_file.exists():
            raise FileNotFoundError(f"CSV file not found: {csv_file}")

        # Load CSV
        df = pd.read_csv(csv_file)

        # Apply column mapping
        if self.column_mapping:
            df = df.rename(columns=self.column_mapping)

        # Standardize column names
        df = self.standardize_columns(df)

        # Parse dates
        if self.date_column in df.columns:
            df[self.date_column] = pd.to_datetime(
                df[self.date_column],
                format=self.date_format,
                errors='coerce'
            )
            df = df.set_index(self.date_column)
        elif 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
            df = df.set_index('timestamp')
        else:
            # Try to parse index
            df.index = pd.to_datetime(df.index, errors='coerce')

        df.index.name = 'timestamp'

        # Filter date range
        df = df[(df.index >= start_date) & (df.index <= end_date)]

        # Sort by date
        df = df.sort_index()

        # Validate
        self.validate_data(df)

        logger.info(f"Loaded {len(df)} rows for {symbol}")

        return df

    def get_available_symbols(self) -> list[str]:
        """
        Get available symbols from CSV directory.

        Returns:
            List of symbols (derived from CSV filenames)
        """
        csv_files = list(self.data_directory.glob("*.csv"))
        symbols = [f.stem.split('_')[0] for f in csv_files]
        return sorted(set(symbols))

    def get_symbol_metadata(self, symbol: str) -> dict:
        """
        Get symbol metadata.

        For CSV loader, metadata is limited.

        Args:
            symbol: Symbol

        Returns:
            Basic metadata dictionary
        """
        return {
            "symbol": symbol,
            "source": "csv",
            "data_directory": str(self.data_directory),
        }

    def save_data(
        self,
        df: pd.DataFrame,
        symbol: str,
        resolution: str = "daily",
    ) -> None:
        """
        Save DataFrame to CSV file.

        Args:
            df: DataFrame to save
            symbol: Symbol name
            resolution: Resolution (for filename)
        """
        csv_file = self.data_directory / f"{symbol}_{resolution}.csv"

        # Ensure index is named
        if df.index.name is None:
            df.index.name = 'timestamp'

        # Save to CSV
        df.to_csv(csv_file)
        logger.info(f"Saved data to {csv_file}")
