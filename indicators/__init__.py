"""
NNFX Indicators Package
"""

from .base import (
    Signal,
    BaseIndicator,
    BaselineIndicator,
    ConfirmationIndicator,
    VolumeIndicator,
    ExitIndicator,
    calculate_atr,
    calculate_ema,
    calculate_sma,
    calculate_rsi
)

from .baselines import BASELINES
from .confirmations import CONFIRMATIONS
from .volume import VOLUME_INDICATORS
from .exits import EXIT_INDICATORS


def get_indicator(category: str, name: str, **params):
    """
    Factory function to create indicators by name.

    Args:
        category: 'baseline', 'confirmation', 'volume', or 'exit'
        name: indicator name
        **params: indicator parameters

    Returns:
        Indicator instance
    """
    registries = {
        'baseline': BASELINES,
        'confirmation': CONFIRMATIONS,
        'volume': VOLUME_INDICATORS,
        'exit': EXIT_INDICATORS
    }

    if category not in registries:
        raise ValueError(f"Unknown category: {category}. Use one of {list(registries.keys())}")

    registry = registries[category]

    if name not in registry:
        raise ValueError(f"Unknown {category} indicator: {name}. Available: {list(registry.keys())}")

    return registry[name](**params)


def list_indicators():
    """Print all available indicators"""
    print("\n=== AVAILABLE INDICATORS ===\n")

    print("BASELINES:")
    for name in BASELINES:
        print(f"  - {name}")

    print("\nCONFIRMATIONS (C1/C2):")
    for name in CONFIRMATIONS:
        print(f"  - {name}")

    print("\nVOLUME:")
    for name in VOLUME_INDICATORS:
        print(f"  - {name}")

    print("\nEXIT:")
    for name in EXIT_INDICATORS:
        print(f"  - {name}")
