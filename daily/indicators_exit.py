"""
Exit Indicators for Phase 5 Testing

New exit indicators:
- TSI_MA: True Strength Index with MA overlay (cross = exit)
- QQE: Quantitative Qualitative Estimation (two-line cross)
- ChandelierExit: ATR-based dynamic trailing
- HeikenAshiExit: 2 consecutive opposite HA candles
"""

import pandas as pd
import numpy as np
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from indicators.base import ExitIndicator, Signal, calculate_ema, calculate_rma, calculate_atr


class TSI_MA(ExitIndicator):
    """
    True Strength Index with MA overlay.
    Exit when TSI crosses its MA line (NOT zero-line, NOT slope).

    TSI = 100 * EMA(EMA(momentum, r), s) / EMA(EMA(|momentum|, r), s)
    Signal = EMA(TSI, ma_period)
    Exit LONG: TSI crosses below Signal
    Exit SHORT: TSI crosses above Signal
    """

    def __init__(self, r: int = 25, s: int = 13, ma_period: int = 5):
        super().__init__("TSI-MA", r=r, s=s, ma_period=ma_period)
        self.r = r
        self.s = s
        self.ma_period = ma_period

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        close = df['close']
        momentum = close.diff()
        abs_momentum = momentum.abs()

        smooth1 = calculate_ema(momentum, self.r)
        double_smooth = calculate_ema(smooth1, self.s)

        abs_smooth1 = calculate_ema(abs_momentum, self.r)
        abs_double_smooth = calculate_ema(abs_smooth1, self.s)

        tsi = 100 * double_smooth / abs_double_smooth.replace(0, np.nan)
        df['tsi_exit'] = tsi
        df['tsi_exit_ma'] = calculate_ema(tsi, self.ma_period)

        return df

    def get_signal(self, df: pd.DataFrame, index: int) -> Signal:
        tsi = df['tsi_exit'].iloc[index]
        if pd.isna(tsi):
            return Signal.NEUTRAL
        if tsi > 0:
            return Signal.LONG
        elif tsi < 0:
            return Signal.SHORT
        return Signal.NEUTRAL

    def should_exit(self, df: pd.DataFrame, index: int, position: Signal) -> bool:
        if index < 1:
            return False

        tsi = df['tsi_exit'].iloc[index]
        tsi_prev = df['tsi_exit'].iloc[index - 1]
        ma = df['tsi_exit_ma'].iloc[index]
        ma_prev = df['tsi_exit_ma'].iloc[index - 1]

        if pd.isna(tsi) or pd.isna(ma) or pd.isna(tsi_prev) or pd.isna(ma_prev):
            return False

        # Exit LONG: TSI crosses below MA
        if position == Signal.LONG:
            return tsi_prev >= ma_prev and tsi < ma

        # Exit SHORT: TSI crosses above MA
        if position == Signal.SHORT:
            return tsi_prev <= ma_prev and tsi > ma

        return False


class QQE(ExitIndicator):
    """
    Quantitative Qualitative Estimation.
    Two-line system: RSI smoothed line vs trailing line.
    Exit on cross between the two lines.

    QQE uses a smoothed RSI and ATR-like trailing bands around it.
    """

    def __init__(self, rsi_period: int = 14, smooth: int = 5, factor: float = 4.236):
        super().__init__("QQE", rsi_period=rsi_period, smooth=smooth, factor=factor)
        self.rsi_period = rsi_period
        self.smooth = smooth
        self.factor = factor

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        close = df['close']

        # RSI
        delta = close.diff()
        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)
        avg_gain = calculate_rma(gain, self.rsi_period)
        avg_loss = calculate_rma(loss, self.rsi_period)
        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))

        # Smoothed RSI
        rsi_ma = calculate_ema(rsi, self.smooth)

        # ATR of RSI
        rsi_diff = rsi_ma.diff().abs()
        atr_rsi = calculate_rma(rsi_diff, self.rsi_period * 2 - 1)
        dar = atr_rsi * self.factor

        values = rsi_ma.values
        dar_values = dar.values
        n = len(values)

        longband = np.full(n, np.nan)
        shortband = np.full(n, np.nan)
        trend = np.zeros(n)

        for i in range(1, n):
            if pd.isna(values[i]) or pd.isna(dar_values[i]):
                continue

            new_short = values[i] + dar_values[i]
            new_long = values[i] - dar_values[i]

            if not pd.isna(longband[i - 1]):
                if values[i - 1] > longband[i - 1] and values[i] > longband[i - 1]:
                    longband[i] = max(longband[i - 1], new_long)
                else:
                    longband[i] = new_long
            else:
                longband[i] = new_long

            if not pd.isna(shortband[i - 1]):
                if values[i - 1] < shortband[i - 1] and values[i] < shortband[i - 1]:
                    shortband[i] = min(shortband[i - 1], new_short)
                else:
                    shortband[i] = new_short
            else:
                shortband[i] = new_short

            if trend[i - 1] == 1:
                if values[i] < longband[i]:
                    trend[i] = -1
                else:
                    trend[i] = 1
            elif trend[i - 1] == -1:
                if values[i] > shortband[i]:
                    trend[i] = 1
                else:
                    trend[i] = -1
            else:
                trend[i] = 1 if values[i] > 50 else -1

        df['qqe_rsi'] = rsi_ma
        df['qqe_trend'] = trend

        return df

    def get_signal(self, df: pd.DataFrame, index: int) -> Signal:
        t = df['qqe_trend'].iloc[index]
        if t > 0:
            return Signal.LONG
        elif t < 0:
            return Signal.SHORT
        return Signal.NEUTRAL

    def should_exit(self, df: pd.DataFrame, index: int, position: Signal) -> bool:
        if index < 1:
            return False

        t = df['qqe_trend'].iloc[index]
        t_prev = df['qqe_trend'].iloc[index - 1]

        # Exit LONG: QQE flips to short
        if position == Signal.LONG:
            return t_prev >= 0 and t < 0

        # Exit SHORT: QQE flips to long
        if position == Signal.SHORT:
            return t_prev <= 0 and t > 0

        return False


class ChandelierExit(ExitIndicator):
    """
    Chandelier Exit - ATR-based dynamic trailing stop.
    Tracks highest high / lowest low and trails by ATR multiple.

    Exit LONG: close < highest_high - atr_mult * ATR
    Exit SHORT: close > lowest_low + atr_mult * ATR
    """

    def __init__(self, period: int = 22, atr_mult: float = 3.0, atr_period: int = 14):
        super().__init__("Chandelier", period=period, atr_mult=atr_mult)
        self.period = period
        self.atr_mult = atr_mult
        self.atr_period = atr_period

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        atr = calculate_atr(df, self.atr_period)
        highest = df['high'].rolling(window=self.period).max()
        lowest = df['low'].rolling(window=self.period).min()

        df['chand_long_stop'] = highest - self.atr_mult * atr   # trail for longs
        df['chand_short_stop'] = lowest + self.atr_mult * atr   # trail for shorts

        # Determine direction
        direction = np.zeros(len(df))
        for i in range(1, len(df)):
            ls = df['chand_long_stop'].iloc[i]
            ss = df['chand_short_stop'].iloc[i]
            c = df['close'].iloc[i]
            if pd.isna(ls) or pd.isna(ss):
                direction[i] = direction[i - 1]
                continue
            if direction[i - 1] >= 0:
                if c < ls:
                    direction[i] = -1
                else:
                    direction[i] = 1
            else:
                if c > ss:
                    direction[i] = 1
                else:
                    direction[i] = -1

        df['chand_dir'] = direction
        return df

    def get_signal(self, df: pd.DataFrame, index: int) -> Signal:
        d = df['chand_dir'].iloc[index]
        if d > 0:
            return Signal.LONG
        elif d < 0:
            return Signal.SHORT
        return Signal.NEUTRAL

    def should_exit(self, df: pd.DataFrame, index: int, position: Signal) -> bool:
        if index < 1:
            return False

        d = df['chand_dir'].iloc[index]
        d_prev = df['chand_dir'].iloc[index - 1]

        if position == Signal.LONG:
            return d_prev >= 0 and d < 0
        if position == Signal.SHORT:
            return d_prev <= 0 and d > 0
        return False


class HeikenAshiExit(ExitIndicator):
    """
    Heiken Ashi Exit - VP's default recommendation.
    Exit after 2 consecutive opposite HA candles.

    HA Close = (O+H+L+C)/4
    HA Open = (prev_HA_Open + prev_HA_Close)/2
    HA candle bearish if HA_Close < HA_Open, bullish if HA_Close > HA_Open.

    Exit LONG: 2 consecutive bearish HA candles
    Exit SHORT: 2 consecutive bullish HA candles
    """

    def __init__(self, consecutive: int = 2):
        super().__init__("HeikenAshi", consecutive=consecutive)
        self.consecutive = consecutive

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        o = df['open'].values
        h = df['high'].values
        l = df['low'].values
        c = df['close'].values
        n = len(df)

        ha_close = (o + h + l + c) / 4.0
        ha_open = np.zeros(n)
        ha_open[0] = (o[0] + c[0]) / 2.0

        for i in range(1, n):
            ha_open[i] = (ha_open[i - 1] + ha_close[i - 1]) / 2.0

        # HA direction: 1 = bullish, -1 = bearish
        ha_dir = np.where(ha_close > ha_open, 1, -1)

        # Count consecutive
        consec = np.zeros(n)
        for i in range(1, n):
            if ha_dir[i] == ha_dir[i - 1]:
                consec[i] = consec[i - 1] + 1
            else:
                consec[i] = 1

        df['ha_dir'] = ha_dir
        df['ha_consec'] = consec

        return df

    def get_signal(self, df: pd.DataFrame, index: int) -> Signal:
        d = df['ha_dir'].iloc[index]
        if d > 0:
            return Signal.LONG
        elif d < 0:
            return Signal.SHORT
        return Signal.NEUTRAL

    def should_exit(self, df: pd.DataFrame, index: int, position: Signal) -> bool:
        d = df['ha_dir'].iloc[index]
        consec = df['ha_consec'].iloc[index]

        # Exit LONG: N consecutive bearish HA
        if position == Signal.LONG:
            return d < 0 and consec >= self.consecutive

        # Exit SHORT: N consecutive bullish HA
        if position == Signal.SHORT:
            return d > 0 and consec >= self.consecutive

        return False
