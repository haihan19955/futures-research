"""Global settings and configuration management."""
import os
from pathlib import Path
from typing import Any, Dict, Optional
import yaml


class Settings:
    """Global settings manager for the futures research platform."""

    def __init__(self, config_path: Optional[Path] = None):
        """
        Initialize settings.

        Args:
            config_path: Optional path to config directory. Defaults to project config/ directory.
        """
        if config_path is None:
            self.config_path = Path(__file__).parent
        else:
            self.config_path = Path(config_path)

        # Project root
        self.project_root = self.config_path.parent

        # Data directories
        self.data_root = self.project_root / "data"
        self.cache_dir = self.data_root / "cache"
        self.lean_data_dir = os.getenv("LEAN_DATA_DIR", str(self.project_root / "lean_data"))

        # Output directories
        self.output_dir = self.project_root / "output"
        self.reports_dir = self.output_dir / "reports"
        self.backtest_results_dir = self.output_dir / "backtest_results"

        # Ensure directories exist
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        self.backtest_results_dir.mkdir(parents=True, exist_ok=True)

        # Logging settings
        self.log_level = os.getenv("LOG_LEVEL", "INFO")
        self.log_dir = self.project_root / "logs"
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # Random seed for reproducibility
        self.random_seed = int(os.getenv("RANDOM_SEED", "42"))

        # Cache settings
        self.enable_cache = os.getenv("ENABLE_CACHE", "true").lower() == "true"
        self.cache_expiry_days = int(os.getenv("CACHE_EXPIRY_DAYS", "7"))

        # Performance settings
        self.max_workers = int(os.getenv("MAX_WORKERS", "4"))

    def load_yaml(self, filename: str) -> Dict[str, Any]:
        """
        Load a YAML configuration file.

        Args:
            filename: Name of YAML file in config directory

        Returns:
            Dictionary containing configuration

        Raises:
            FileNotFoundError: If config file doesn't exist
        """
        config_file = self.config_path / filename
        if not config_file.exists():
            raise FileNotFoundError(f"Config file not found: {config_file}")

        with open(config_file, 'r') as f:
            return yaml.safe_load(f)

    def load_instrument_config(self) -> Dict[str, Any]:
        """Load instruments configuration."""
        return self.load_yaml("instruments.yaml")

    def load_data_source_config(self) -> Dict[str, Any]:
        """Load data sources configuration."""
        return self.load_yaml("data_sources.yaml")

    def load_strategy_config(self, strategy_name: str) -> Dict[str, Any]:
        """
        Load strategy-specific configuration.

        Args:
            strategy_name: Name of the strategy

        Returns:
            Strategy configuration dictionary
        """
        return self.load_yaml(f"strategies/{strategy_name}.yaml")


# Global settings instance
settings = Settings()
