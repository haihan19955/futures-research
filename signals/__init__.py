"""Signal generation modules."""

from .base_signal import BaseSignal
from .trend_signals import (
    MovingAverageCrossover,
    TrendFollowing,
    BreakoutSignal,
)
from .mean_reversion_signals import (
    BollingerBandReversion,
    RSIOversoldOverbought,
    ZScoreReversion,
)
from .composite_signals import CompositeSignal, SignalCombiner

__all__ = [
    # Base
    "BaseSignal",
    # Trend
    "MovingAverageCrossover",
    "TrendFollowing",
    "BreakoutSignal",
    # Mean reversion
    "BollingerBandReversion",
    "RSIOversoldOverbought",
    "ZScoreReversion",
    # Composite
    "CompositeSignal",
    "SignalCombiner",
]
