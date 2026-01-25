# Futures Research Platform

A professional-grade quantitative research and analysis platform for futures markets, built on LEAN framework with Python.

## 🎯 Project Overview

This is a production-ready, long-term maintainable platform for futures market research and systematic trading strategy development. It provides:

- **Comprehensive data management** with LEAN integration
- **Continuous futures contract** construction with flexible roll rules
- **Technical indicators** library with composable design
- **Research modules** for volatility, term structure, and regime analysis
- **Backtesting engine** with LEAN Python API
- **Portfolio and risk management** tools
- **Automated reporting** and visualization

## 📁 Project Structure

```
futures-research/
├── config/              # Configuration files (YAML)
├── data/                # Data layer
│   ├── loaders/         # Data loading (LEAN, CSV)
│   ├── continuous/      # Continuous futures construction
│   ├── cleaning/        # Data validation and cleaning
│   └── cache/           # Local caching
├── indicators/          # Technical indicators
├── research/            # Analysis modules
├── signals/             # Signal generation
├── strategies/          # Trading strategies
├── backtest/            # Backtesting engine
├── portfolio/           # Portfolio management
├── risk/                # Risk controls
├── execution/           # Order execution
├── reports/             # Report generation
├── utils/               # Utilities
├── tests/               # Comprehensive test suite
└── examples/            # Usage examples
```

## 🚀 Quick Start

### Installation

```bash
# Clone repository
git clone <repository-url>
cd futures-research

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install in development mode
pip install -e .
```

### Configuration

1. **Set environment variables**:
   ```bash
   export LEAN_DATA_DIR=/path/to/lean/data
   export LOG_LEVEL=INFO
   ```

2. **Configure instruments** in [`config/instruments.yaml`](config/instruments.yaml)

3. **Configure data sources** in [`config/data_sources.yaml`](config/data_sources.yaml)

### Basic Usage

```python
from datetime import datetime
from data.loaders.csv_loader import CSVDataLoader
from indicators import SimpleMovingAverage, RSI, CompositeIndicator

# Load data
loader = CSVDataLoader(data_directory='./data')
data = loader.load_data(
    symbol='ES',
    start_date=datetime(2023, 1, 1),
    end_date=datetime(2023, 12, 31),
)

# Calculate indicators
composite = CompositeIndicator([
    SimpleMovingAverage(period=20),
    RSI(period=14),
])

features = composite.calculate(data)
print(features.tail())
```

## 📖 Examples

Comprehensive examples are provided in the [examples/](examples/) directory:

1. **[01_data_loading.py](examples/01_data_loading.py)**: Data loading with CSV and LEAN loaders
2. **[02_indicators_usage.py](examples/02_indicators_usage.py)**: Technical indicator calculation
3. **[03_data_cleaning.py](examples/03_data_cleaning.py)**: Data validation and cleaning

Run examples:
```bash
python examples/01_data_loading.py
python examples/02_indicators_usage.py
python examples/03_data_cleaning.py
```

## 🧪 Testing

Comprehensive test suite with pytest:

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=. --cov-report=html

# Run specific test module
pytest tests/test_utils.py

# Run with verbose output
pytest -v
```

## 📦 Core Components

### Data Layer

- **Loaders**: Abstract interface for data sources (LEAN, CSV, APIs)
- **Continuous Contracts**: Automatic roll management with volume/OI/calendar rules
- **Data Cleaning**: Missing value handling, outlier removal, resampling
- **Caching**: Local cache with expiration for performance

### Indicators

All indicators inherit from `BaseIndicator` and support:
- Vectorized calculations (NumPy/Pandas)
- Composability via `CompositeIndicator`
- Parameter validation
- Type hints and docstrings

**Available Indicators**:
- **Momentum**: SMA, EMA, RSI, MACD, ROC, Stochastic
- **Volatility**: ATR, Bollinger Bands, Parkinson, Garman-Klass, Keltner Channels
- **Volume**: VWAP, OBV, A/D, CMF, Force Index

### Research Modules

*(To be implemented in Phase 3)*

- Volatility analysis (realized, implied, surfaces)
- Term structure analysis
- Regime detection (HMM, rule-based)
- Intraday pattern analysis

### Backtesting

*(To be implemented in Phase 4)*

- LEAN Python API integration
- Walk-forward analysis
- Parameter optimization
- Performance metrics

## 🔧 Configuration

### Instruments

Edit [`config/instruments.yaml`](config/instruments.yaml) to define futures contracts:

```yaml
ES:
  name: "E-mini S&P 500"
  exchange: "CME"
  multiplier: 50
  tick_size: 0.25
  roll_rule: "volume"
  roll_days_before_expiry: 5
```

### Data Sources

Edit [`config/data_sources.yaml`](config/data_sources.yaml):

```yaml
primary_source:
  type: "lean"
  data_directory: "${LEAN_DATA_DIR}"
  resolution: "minute"

validation:
  check_missing_values: true
  check_price_spikes: true
  spike_threshold_std: 5.0
```

### Strategies

Create strategy-specific configs in `config/strategies/`:

```yaml
strategy:
  name: "example_momentum"
  instruments: [ES, NQ]

  parameters:
    lookback_period: 20
    entry_threshold: 0.02

  risk:
    max_position_size: 2
    volatility_target: 0.15
```

## 🏗️ Architecture Principles

1. **Layered Architecture**: Clear separation between data, indicators, signals, strategies, portfolio, risk, and execution

2. **Unidirectional Dependencies**: Each layer only depends on layers below it

3. **Interface-Based Design**: All major components expose interfaces for easy replacement

4. **Configuration-Driven**: All parameters externalized to YAML configs

5. **Test-First**: Every module has comprehensive unit tests

6. **Type Safety**: Full type hints with mypy validation

7. **Reproducibility**: All experiments can be exactly reproduced

## 📊 Data Flow

```
Raw Data → Validation → Cleaning → Continuous Contracts
    ↓
Indicators → Research Analysis
    ↓
Signals → Strategies
    ↓
Portfolio Allocation → Risk Management
    ↓
Execution → Backtesting
    ↓
Performance Analysis → Reports
```

## 🔄 Development Workflow

1. **Branch**: Create feature branch
2. **Develop**: Write code with tests
3. **Test**: Run `pytest` locally
4. **Lint**: Run `ruff check .` and `mypy .`
5. **Commit**: Clear commit messages
6. **PR**: Submit for review

## 📝 Code Quality Standards

- ✅ 100% runnable code (no TODOs, no placeholders)
- ✅ Comprehensive unit tests
- ✅ Full type hints
- ✅ Complete docstrings
- ✅ Modular, decoupled design
- ✅ Configuration separate from code

## 🚧 Roadmap

### ✅ Phase 1: Architecture (Complete)
- Project structure
- Module design
- Data flow architecture

### ✅ Phase 2: Core Infrastructure (Complete)
- Utils layer (logging, date, math, I/O)
- Data layer (loaders, continuous, cleaning, cache)
- Indicators layer (momentum, volatility, volume)
- Comprehensive tests
- Usage examples

### 🔄 Phase 3: Research & Strategies (Next)
- Volatility analysis
- Term structure analysis
- Regime detection
- Signal generation
- Strategy templates

### 🔄 Phase 4: Backtesting & Portfolio
- LEAN integration
- Backtest engine
- Portfolio management
- Risk controls
- Execution simulation

### 🔄 Phase 5: Reporting & Deployment
- Automated reports
- Visualization dashboards
- Complete documentation
- Deployment scripts

## 🤝 Contributing

This is a production system. All contributions must:
- Include comprehensive tests
- Pass all existing tests
- Follow existing code style
- Include documentation
- Be fully functional (no placeholders)

## 📄 License

Proprietary - All rights reserved

## 🔗 Resources

- [QuantConnect LEAN](https://github.com/QuantConnect/Lean)
- [LEAN Documentation](https://www.quantconnect.com/docs)
- [CME Group - Futures Specs](https://www.cmegroup.com/)

## 📧 Contact

For questions or support, contact the quantitative research team.

---

**Version**: 0.1.0 (Phase 2 Complete)
**Last Updated**: 2026-01-23
