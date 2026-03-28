"""
C1 Confirmation Indicators for Phase 1 Solo Screening

New indicators not in the existing indicators/ package:
- UF2018 (Uni Filter 2018) - Laguerre-based RSI oscillator
- Metro (Simplified Metro) - Fast/Slow RSI offset
- Reflex - Ehlers' Reflex indicator
- BH Ergodic - True Strength Index variant

Wrappers for existing indicators used as C1:
- KijunSenC1 - Kijun-Sen baseline used as confirmation
- SSLC1 - SSL Channel exit used as confirmation
"""

import pandas as pd
import numpy as np
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from indicators.base import ConfirmationIndicator, Signal, calculate_ema, calculate_rma


# =============================================================================
# NEW C1 INDICATORS
# =============================================================================

class UF2018(ConfirmationIndicator):
    """
    Uni Filter 2018 - Laguerre RSI-based oscillator.
    Uses Laguerre transform for smooth, low-lag filtering.

    Signal: Zero-line cross (value > 0 = LONG, < 0 = SHORT)
    """

    def __init__(self, period: int = 12):
        super().__init__("UF2018", period=period)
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
            diffs = [L0[i] - L1[i], L1[i] - L2[i], L2[i] - L3[i]]
            for d in diffs:
                if d > 0:
                    cu += d
                else:
                    cd -= d  # cd is positive

            if cu + cd != 0:
                val[i] = (cu - cd) / (cu + cd)
            else:
                val[i] = 0.0

        df['uf2018'] = val
        return df

    def get_signal(self, df: pd.DataFrame, index: int) -> Signal:
        val = df['uf2018'].iloc[index]

        if pd.isna(val):
            return Signal.NEUTRAL
        if val > 0:
            return Signal.LONG
        elif val < 0:
            return Signal.SHORT
        return Signal.NEUTRAL


class Metro(ConfirmationIndicator):
    """
    Simplified Metro Indicator - RSI-based momentum.
    Uses fast and slow RSI offsets (centered around 0).

    Signal: Fast RSI offset > Slow RSI offset = LONG, else SHORT
    """

    def __init__(self, fast_period: int = 7, slow_period: int = 14):
        super().__init__("Metro", fast_period=fast_period, slow_period=slow_period)
        self.fast_period = fast_period
        self.slow_period = slow_period

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        close = df['close']

        # RSI centered around 0 (offset by -50)
        delta = close.diff()
        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)

        # Fast RSI
        avg_gain_fast = calculate_rma(gain, self.fast_period)
        avg_loss_fast = calculate_rma(loss, self.fast_period)
        rs_fast = avg_gain_fast / avg_loss_fast
        rsi_fast = 100 - (100 / (1 + rs_fast))
        df['metro_fast'] = rsi_fast - 50

        # Slow RSI
        avg_gain_slow = calculate_rma(gain, self.slow_period)
        avg_loss_slow = calculate_rma(loss, self.slow_period)
        rs_slow = avg_gain_slow / avg_loss_slow
        rsi_slow = 100 - (100 / (1 + rs_slow))
        df['metro_slow'] = rsi_slow - 50

        df['metro_diff'] = df['metro_fast'] - df['metro_slow']

        return df

    def get_signal(self, df: pd.DataFrame, index: int) -> Signal:
        fast = df['metro_fast'].iloc[index]
        slow = df['metro_slow'].iloc[index]

        if pd.isna(fast) or pd.isna(slow):
            return Signal.NEUTRAL

        if fast > slow:
            return Signal.LONG
        elif fast < slow:
            return Signal.SHORT
        return Signal.NEUTRAL


class Reflex(ConfirmationIndicator):
    """
    Ehlers' Reflex Indicator - zero-lag momentum oscillator.
    From John Ehlers' "Cycle Analytics for Traders".

    Uses Super Smoother filter then calculates slope-based momentum.
    Signal: Zero-line cross
    """

    def __init__(self, period: int = 20):
        super().__init__("Reflex", period=period)
        self.period = period

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        close = df['close'].values
        n = len(close)

        # Super Smoother Filter (2-pole)
        a1 = np.exp(-np.sqrt(2) * np.pi / self.period)
        b1 = 2 * a1 * np.cos(np.sqrt(2) * np.pi / self.period)
        c2 = b1
        c3 = -a1 * a1
        c1 = 1 - c2 - c3

        filt = np.zeros(n)
        if n > 2:
            filt[0] = close[0]
            filt[1] = close[1]
            for i in range(2, n):
                filt[i] = c1 * (close[i] + close[i - 1]) / 2 + c2 * filt[i - 1] + c3 * filt[i - 2]

        # Reflex calculation
        reflex = np.zeros(n)
        slope = np.zeros(n)

        for i in range(self.period, n):
            slope_sum = 0.0
            for j in range(1, self.period):
                slope_sum += (filt[i] - filt[i - j]) / j

            slope_sum /= self.period

            # Sum of differences from linear regression
            ms = 0.0
            for j in range(self.period):
                ms += filt[i - j] - (filt[i] - j * slope_sum)
            ms /= self.period

            reflex[i] = ms

        # Normalize with RMS
        rms = np.zeros(n)
        for i in range(self.period, n):
            sq_sum = 0.0
            for j in range(self.period):
                sq_sum += reflex[i - j] ** 2
            rms[i] = np.sqrt(sq_sum / self.period) if sq_sum > 0 else 1.0

        normalized = np.zeros(n)
        for i in range(self.period, n):
            if rms[i] > 0:
                normalized[i] = reflex[i] / rms[i]

        df['reflex'] = normalized
        return df

    def get_signal(self, df: pd.DataFrame, index: int) -> Signal:
        val = df['reflex'].iloc[index]

        if pd.isna(val) or val == 0:
            return Signal.NEUTRAL
        if val > 0:
            return Signal.LONG
        elif val < 0:
            return Signal.SHORT
        return Signal.NEUTRAL


class BHErgodic(ConfirmationIndicator):
    """
    BH Ergodic (Blau's True Strength Index variant).
    Double-smoothed momentum oscillator.

    TSI = 100 * EMA(EMA(momentum, r), s) / EMA(EMA(|momentum|, r), s)
    Signal line = EMA(TSI, signal_period)

    Signal: TSI crosses zero line (zero-line-cross mode)
    """

    def __init__(self, r: int = 25, s: int = 13, signal_period: int = 7):
        super().__init__("BH-Ergodic", r=r, s=s, signal_period=signal_period)
        self.r = r
        self.s = s
        self.signal_period = signal_period

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        close = df['close']
        momentum = close.diff()
        abs_momentum = momentum.abs()

        # Double smoothing
        smooth1 = calculate_ema(momentum, self.r)
        double_smooth = calculate_ema(smooth1, self.s)

        abs_smooth1 = calculate_ema(abs_momentum, self.r)
        abs_double_smooth = calculate_ema(abs_smooth1, self.s)

        # TSI
        tsi = 100 * double_smooth / abs_double_smooth.replace(0, np.nan)
        df['bh_ergodic'] = tsi
        df['bh_signal'] = calculate_ema(tsi, self.signal_period)

        return df

    def get_signal(self, df: pd.DataFrame, index: int) -> Signal:
        val = df['bh_ergodic'].iloc[index]

        if pd.isna(val):
            return Signal.NEUTRAL

        # Zero-line cross mode
        if val > 0:
            return Signal.LONG
        elif val < 0:
            return Signal.SHORT
        return Signal.NEUTRAL


# =============================================================================
# WRAPPERS - Existing indicators adapted as C1
# =============================================================================

class KijunSenC1(ConfirmationIndicator):
    """
    Kijun-Sen used as C1 confirmation.
    Signal: Price above Kijun = LONG, below = SHORT
    """

    def __init__(self, period: int = 24):
        super().__init__("Kijun-C1", period=period)
        self.period = period
        self._col = f"kijun_c1_{period}"

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        high_max = df['high'].rolling(window=self.period).max()
        low_min = df['low'].rolling(window=self.period).min()
        df[self._col] = (high_max + low_min) / 2
        return df

    def get_signal(self, df: pd.DataFrame, index: int) -> Signal:
        if index < 1:
            return Signal.NEUTRAL

        close = df['close'].iloc[index]
        kijun = df[self._col].iloc[index]

        if pd.isna(kijun):
            return Signal.NEUTRAL

        if close > kijun:
            return Signal.LONG
        elif close < kijun:
            return Signal.SHORT
        return Signal.NEUTRAL


class SSLC1(ConfirmationIndicator):
    """
    SSL Channel used as C1 confirmation.
    Signal: SSL direction (close vs high/low MA)
    """

    def __init__(self, period: int = 10):
        super().__init__("SSL-C1", period=period)
        self.period = period

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        high_ma = df['high'].rolling(window=self.period).mean()
        low_ma = df['low'].rolling(window=self.period).mean()

        hlv = np.zeros(len(df))
        for i in range(1, len(df)):
            if df['close'].iloc[i] > high_ma.iloc[i]:
                hlv[i] = 1
            elif df['close'].iloc[i] < low_ma.iloc[i]:
                hlv[i] = -1
            else:
                hlv[i] = hlv[i - 1]

        df['ssl_c1'] = hlv
        return df

    def get_signal(self, df: pd.DataFrame, index: int) -> Signal:
        sig = df['ssl_c1'].iloc[index]

        if sig > 0:
            return Signal.LONG
        elif sig < 0:
            return Signal.SHORT
        return Signal.NEUTRAL


# =============================================================================
# REGISTRY
# =============================================================================

C1_INDICATORS = {
    "cci": ("CCI(20)", lambda: __import__('indicators.confirmations', fromlist=['CCI']).CCI(period=20)),
    "kijun": ("Kijun(24)", lambda: KijunSenC1(period=24)),
    "uf2018": ("UF2018(12)", lambda: UF2018(period=12)),
    "metro": ("Metro(7/14)", lambda: Metro(fast_period=7, slow_period=14)),
    "reflex": ("Reflex(20)", lambda: Reflex(period=20)),
    "bh_ergodic": ("BH-Ergodic(25/13/7)", lambda: BHErgodic(r=25, s=13, signal_period=7)),
    "ssl": ("SSL(10)", lambda: SSLC1(period=10)),
}
