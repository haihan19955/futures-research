"""Script to create the futures-research project structure."""
import os
from pathlib import Path

# Base directory
base_dir = Path(__file__).parent / "futures-research"

# Define all directories to create
directories = [
    "config",
    "config/strategies",
    "data",
    "data/loaders",
    "data/continuous",
    "data/cleaning",
    "data/cache",
    "indicators",
    "research",
    "research/volatility",
    "research/term_structure",
    "research/regime",
    "research/intraday",
    "signals",
    "strategies",
    "backtest",
    "portfolio",
    "risk",
    "execution",
    "reports",
    "reports/templates",
    "utils",
    "tests",
    "tests/test_data",
    "tests/test_indicators",
    "tests/test_research",
    "tests/test_strategies",
    "tests/test_backtest",
    "tests/test_portfolio",
    "tests/test_risk",
    "tests/test_execution",
    "examples",
]

# Create directories
for directory in directories:
    dir_path = base_dir / directory
    dir_path.mkdir(parents=True, exist_ok=True)
    print(f"Created: {dir_path}")

    # Create __init__.py in each Python package directory
    if not directory.startswith("config") and not directory.startswith("examples"):
        init_file = dir_path / "__init__.py"
        if not init_file.exists():
            init_file.write_text('"""Package initialization."""\n')

print(f"\n✓ Project structure created at: {base_dir}")
