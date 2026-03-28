"""
C2 Confirmation Indicators for Phase 2 Solo Screening

C2 philosophy: PREVENT bad trades, not find good ones.
Should be SLOWER than C1, from a DIFFERENT indicator family.

New indicators:
- Coral - Trend-following overlay, color-flip signal
- MACD4C - MACD with 4-color histogram (slow setting)
- MetroSlow - Metro with slower periods (C2 version)

Wrappers:
- HalfTrendC2 - HalfTrend exit indicator used as C2
- UF2018Slow - UF2018 with higher period for C2 usage
"""

import pandas as pd
import numpy as np
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from indicators.base import ConfirmationIndicator, Signal, calculate_ema


# =============================================================================
# NEW C2 INDICATORS
# =============================================================================

class Coral(ConfirmationIndicator):
    """
    Coral Trend Indicator - smooth trend-following overlay.
    Based on exponential smoothing with a configurable smoothing factor.

    Uses a modified EMA chain (similar to T3 moving average concept).
    Signal: Price above Coral line = LONG, below = SHORT (color flip)
    """

    def __init__(self, period: int = 21, cd: float = 0.4):
        super().__init__("Coral", period=period, cd=cd)
        self.period = period
        self.cd = cd  # coefficient of decay

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        close = df['close'].values
        n = len(close)

        di = (self.period - 1.0) / 2.0 + 1.0
        c1 = 2.0 / (di + 1.0)
        c2 = 1.0 - c1
        c3 = 3.0 * (self.cd * self.cd + self.cd * self.cd * self.cd)
        c4 = -3.0 * (2.0 * self.cd * self.cd + self.cd + self.cd * self.cd * self.cd)
        c5 = 3.0 * self.cd + 1.0 + self.cd * self.cd * self.cd + 3.0 * self.cd * self.cd

        i1 = np.zeros(n)
        i2 = np.zeros(n)
        i3 = np.zeros(n)
        i4 = np.zeros(n)
        i5 = np.zeros(n)
        i6 = np.zeros(n)
        coral = np.full(n, np.nan)

        for i in range(n):
            i1[i] = c1 * close[i] + c2 * (i1[i - 1] if i > 0 else close[i])
            i2[i] = c1 * i1[i] + c2 * (i2[i - 1] if i > 0 else i1[i])
            i3[i] = c1 * i2[i] + c2 * (i3[i - 1] if i > 0 else i2[i])
            i4[i] = c1 * i3[i] + c2 * (i4[i - 1] if i > 0 else i3[i])
            i5[i] = c1 * i4[i] + c2 * (i5[i - 1] if i > 0 else i4[i])
            i6[i] = c1 * i5[i] + c2 * (i6[i - 1] if i > 0 else i5[i])

            coral[i] = -self.cd * self.cd * self.cd * i6[i] + c3 * i5[i] + c4 * i4[i] + c5 * i3[i]

        df['coral'] = coral
        return df

    def get_signal(self, df: pd.DataFrame, index: int) -> Signal:
        close = df['close'].iloc[index]
        coral = df['coral'].iloc[index]

        if pd.isna(coral):
            return Signal.NEUTRAL

        if close > coral:
            return Signal.LONG
        elif close < coral:
            return Signal.SHORT
        return Signal.NEUTRAL


class MACD4C(ConfirmationIndicator):
    """
    MACD 4-Color Histogram - slow setting for C2 usage.
    4 colors based on histogram direction AND momentum:
    - Dark Green: histogram > 0 and rising
    - Light Green: histogram > 0 and falling
    - Dark Red: histogram < 0 and falling
    - Light Red: histogram < 0 and rising

    Signal (simplified for backtesting):
    - LONG when histogram > 0 (green zone)
    - SHORT when histogram < 0 (red zone)
    """

    def __init__(self, fast: int = 12, slow: int = 26, signal: int = 9):
        super().__init__("MACD4C", fast=fast, slow=slow, signal=signal)
        self.fast = fast
        self.slow = slow
        self.signal_period = signal

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        ema_fast = calculate_ema(df['close'], self.fast)
        ema_slow = calculate_ema(df['close'], self.slow)

        df['macd4c_line'] = ema_fast - ema_slow
        df['macd4c_signal'] = calculate_ema(df['macd4c_line'], self.signal_period)
        df['macd4c_hist'] = df['macd4c_line'] - df['macd4c_signal']

        return df

    def get_signal(self, df: pd.DataFrame, index: int) -> Signal:
        hist = df['macd4c_hist'].iloc[index]

        if pd.isna(hist):
            return Signal.NEUTRAL

        if hist > 0:
            return Signal.LONG
        elif hist < 0:
            return Signal.SHORT
        return Signal.NEUTRAL


class MetroSlow(ConfirmationIndicator):
    """
    Metro Indicator with slower periods - C2 version.
    Same RSI-offset concept but with longer lookback for filtering.

    Signal: Fast RSI offset > Slow RSI offset = LONG, else SHORT
    """

    def __init__(self, fast_period: int = 14, slow_period: int = 28):
        super().__init__("MetroSlow", fast_period=fast_period, slow_period=slow_period)
        self.fast_period = fast_period
        self.slow_period = slow_period

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        from indicators.base import calculate_rma

        close = df['close']
        delta = close.diff()
        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)

        # Fast RSI centered around 0
        avg_gain_fast = calculate_rma(gain, self.fast_period)
        avg_loss_fast = calculate_rma(loss, self.fast_period)
        rs_fast = avg_gain_fast / avg_loss_fast
        rsi_fast = 100 - (100 / (1 + rs_fast))
        df['metro_slow_fast'] = rsi_fast - 50

        # Slow RSI centered around 0
        avg_gain_slow = calculate_rma(gain, self.slow_period)
        avg_loss_slow = calculate_rma(loss, self.slow_period)
        rs_slow = avg_gain_slow / avg_loss_slow
        rsi_slow = 100 - (100 / (1 + rs_slow))
        df['metro_slow_slow'] = rsi_slow - 50

        return df

    def get_signal(self, df: pd.DataFrame, index: int) -> Signal:
        fast = df['metro_slow_fast'].iloc[index]
        slow = df['metro_slow_slow'].iloc[index]

        if pd.isna(fast) or pd.isna(slow):
            return Signal.NEUTRAL

        if fast > slow:
            return Signal.LONG
        elif fast < slow:
            return Signal.SHORT
        return Signal.NEUTRAL


# =============================================================================
# WRAPPERS
# =============================================================================

class HalfTrendC2(ConfirmationIndicator):
    """
    HalfTrend used as C2 confirmation.
    Wraps the exit indicator logic as a confirmation signal.
    """

    def __init__(self, amplitude: int = 2):
        super().__init__("HalfTrend-C2", amplitude=amplitude)
        self.amplitude = amplitude

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        high = df['high']
        low = df['low']
        close = df['close']

        atr = (high - low).rolling(window=100).mean()

        trend = np.zeros(len(df))
        max_low = low.rolling(window=self.amplitude).max()
        min_high = high.rolling(window=self.amplitude).min()

        up = np.zeros(len(df))
        down = np.zeros(len(df))
        up[0] = low.iloc[0]
        down[0] = high.iloc[0]

        for i in range(1, len(df)):
            ml = max_low.iloc[i] if not pd.isna(max_low.iloc[i]) else low.iloc[i]
            mh = min_high.iloc[i] if not pd.isna(min_high.iloc[i]) else high.iloc[i]

            up[i] = max(ml, up[i - 1]) if trend[i - 1] >= 0 else ml
            down[i] = min(mh, down[i - 1]) if trend[i - 1] < 0 else mh

            if trend[i - 1] >= 0 and close.iloc[i] < up[i]:
                trend[i] = -1
            elif trend[i - 1] < 0 and close.iloc[i] > down[i]:
                trend[i] = 1
            else:
                trend[i] = trend[i - 1]

        df['halftrend_c2'] = trend
        return df

    def get_signal(self, df: pd.DataFrame, index: int) -> Signal:
        t = df['halftrend_c2'].iloc[index]
        if t > 0:
            return Signal.LONG
        elif t < 0:
            return Signal.SHORT
        return Signal.NEUTRAL


class UF2018Slow(ConfirmationIndicator):
    """
    UF2018 with higher period for C2 usage (slower version).
    """

    def __init__(self, period: int = 20):
        super().__init__("UF2018-Slow", period=period)
        self.period = period
        self.gamma = 2.0 / (period + 1)

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        close = df['close'].values
        n = len(close)

        L0 = np.zeros(n)
        L1 = np.zeros(n)
        L2 = np.zeros(n)
        L3 = np.zeros(n)
        val = np.zeros(n)

        g = self.gamma

        for i in range(1, n):
            L0[i] = g * close[i] + (1 - g) * L0[i - 1]
            L1[i] = -(1 - g) * L0[i] + L0[i - 1] + (1 - g) * L1[i - 1]
            L2[i] = -(1 - g) * L1[i] + L1[i - 1] + (1 - g) * L2[i - 1]
            L3[i] = -(1 - g) * L2[i] + L2[i - 1] + (1 - g) * L3[i - 1]

            cu = 0.0
            cd = 0.0
            for d in [L0[i] - L1[i], L1[i] - L2[i], L2[i] - L3[i]]:
                if d > 0:
                    cu += d
                else:
                    cd -= d

            if cu + cd != 0:
                val[i] = (cu - cd) / (cu + cd)

        df['uf2018_slow'] = val
        return df

    def get_signal(self, df: pd.DataFrame, index: int) -> Signal:
        val = df['uf2018_slow'].iloc[index]
        if pd.isna(val):
            return Signal.NEUTRAL
        if val > 0:
            return Signal.LONG
        elif val < 0:
            return Signal.SHORT
        return Signal.NEUTRAL
