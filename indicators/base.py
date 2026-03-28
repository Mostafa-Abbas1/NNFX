"""
Base Indicator Classes and Utilities
"""

import pandas as pd
import numpy as np
from abc import ABC, abstractmethod
from typing import Tuple, Optional
from enum import Enum


class Signal(Enum):
    """Trading signal types"""
    LONG = 1
    SHORT = -1
    NEUTRAL = 0


class BaseIndicator(ABC):
    """Base class for all indicators"""

    def __init__(self, name: str, **params):
        self.name = name
        self.params = params

    @abstractmethod
    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate indicator values.
        Returns DataFrame with indicator columns added.
        """
        pass

    @abstractmethod
    def get_signal(self, df: pd.DataFrame, index: int) -> Signal:
        """
        Get trading signal at specific index.
        Returns Signal.LONG, Signal.SHORT, or Signal.NEUTRAL
        """
        pass

    def __repr__(self):
        return f"{self.name}({self.params})"


class BaselineIndicator(BaseIndicator):
    """
    Baseline indicator for trend direction.
    Signal: LONG when price crosses above baseline
            SHORT when price crosses below baseline
    """

    @abstractmethod
    def get_baseline_value(self, df: pd.DataFrame, index: int) -> float:
        """Get the baseline value at index"""
        pass

    def get_signal(self, df: pd.DataFrame, index: int) -> Signal:
        """Check for baseline cross"""
        if index < 1:
            return Signal.NEUTRAL

        baseline_now = self.get_baseline_value(df, index)
        baseline_prev = self.get_baseline_value(df, index - 1)
        close_now = df['close'].iloc[index]
        close_prev = df['close'].iloc[index - 1]

        # Cross above baseline = LONG
        if close_prev <= baseline_prev and close_now > baseline_now:
            return Signal.LONG
        # Cross below baseline = SHORT
        elif close_prev >= baseline_prev and close_now < baseline_now:
            return Signal.SHORT

        return Signal.NEUTRAL

    def get_trend(self, df: pd.DataFrame, index: int) -> Signal:
        """Get current trend direction (price vs baseline)"""
        baseline = self.get_baseline_value(df, index)
        close = df['close'].iloc[index]

        if close > baseline:
            return Signal.LONG
        elif close < baseline:
            return Signal.SHORT
        return Signal.NEUTRAL


class ConfirmationIndicator(BaseIndicator):
    """
    Confirmation indicator (C1 or C2).
    Must confirm the trade direction.
    """
    pass


class VolumeIndicator(BaseIndicator):
    """
    Volume indicator - confirms sufficient market activity.
    """

    @abstractmethod
    def has_volume(self, df: pd.DataFrame, index: int) -> bool:
        """Check if there's sufficient volume/volatility"""
        pass


class ExitIndicator(BaseIndicator):
    """
    Exit indicator - signals early exit from trades.
    """

    @abstractmethod
    def should_exit(self, df: pd.DataFrame, index: int, position: Signal) -> bool:
        """Check if we should exit the current position"""
        pass


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def calculate_rma(series: pd.Series, period: int) -> pd.Series:
    """
    Wilder's Smoothing (RMA) - matches TradingView ta.rma()
    First value = SMA of first 'period' values
    Then: RMA = (prev_RMA * (period-1) + current) / period
    """
    values = series.values
    result = np.full(len(values), np.nan)

    # Find first valid window
    valid_count = 0
    start_idx = 0
    for i in range(len(values)):
        if not np.isnan(values[i]):
            if valid_count == 0:
                start_idx = i
            valid_count += 1
            if valid_count == period:
                # First RMA = SMA of first 'period' valid values
                result[i] = np.mean(values[start_idx:i + 1])
                start_idx = i + 1
                break

    # Subsequent: RMA = (prev * (n-1) + current) / n
    alpha = 1.0 / period
    for i in range(start_idx, len(values)):
        if np.isnan(values[i]):
            result[i] = result[i - 1] if i > 0 and not np.isnan(result[i - 1]) else np.nan
        elif not np.isnan(result[i - 1]):
            result[i] = alpha * values[i] + (1 - alpha) * result[i - 1]

    return pd.Series(result, index=series.index)


def calculate_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """
    Average True Range using Wilder's RMA smoothing.
    Matches TradingView: ta.atr(period)
    """
    high = df['high']
    low = df['low']
    close = df['close']

    tr1 = high - low
    tr2 = abs(high - close.shift(1))
    tr3 = abs(low - close.shift(1))

    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = calculate_rma(tr, period)

    return atr


def calculate_ema(series: pd.Series, period: int) -> pd.Series:
    """Calculate Exponential Moving Average"""
    return series.ewm(span=period, adjust=False).mean()


def calculate_sma(series: pd.Series, period: int) -> pd.Series:
    """Calculate Simple Moving Average"""
    return series.rolling(window=period).mean()


def calculate_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """
    Relative Strength Index using Wilder's RMA smoothing.
    Matches TradingView: ta.rsi(close, period)
    """
    delta = series.diff()
    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)

    avg_gain = calculate_rma(gain, period)
    avg_loss = calculate_rma(loss, period)

    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))

    return rsi
