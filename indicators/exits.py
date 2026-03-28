"""
Exit Indicators for NNFX Algorithm
"""

import pandas as pd
import numpy as np
from .base import ExitIndicator, Signal, calculate_ema, calculate_rsi


class RexOscillator(ExitIndicator):
    """
    Rex Oscillator
    True Value Oscillator - measures buying/selling pressure
    """

    def __init__(self, period: int = 14, signal_period: int = 14):
        super().__init__("Rex", period=period, signal_period=signal_period)
        self.period = period
        self.signal_period = signal_period

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        # True Value = 3 * Close - Open - High - Low
        tv = 3 * df['close'] - df['open'] - df['high'] - df['low']
        df['rex'] = calculate_ema(tv, self.period)
        df['rex_signal'] = calculate_ema(df['rex'], self.signal_period)

        return df

    def get_signal(self, df: pd.DataFrame, index: int) -> Signal:
        rex = df['rex'].iloc[index]
        signal = df['rex_signal'].iloc[index]

        if pd.isna(rex) or pd.isna(signal):
            return Signal.NEUTRAL

        if rex > signal:
            return Signal.LONG
        elif rex < signal:
            return Signal.SHORT

        return Signal.NEUTRAL

    def should_exit(self, df: pd.DataFrame, index: int, position: Signal) -> bool:
        if index < 1:
            return False

        rex = df['rex'].iloc[index]
        rex_prev = df['rex'].iloc[index - 1]
        signal = df['rex_signal'].iloc[index]
        signal_prev = df['rex_signal'].iloc[index - 1]

        if pd.isna(rex) or pd.isna(signal):
            return False

        # Exit long if Rex crosses below signal
        if position == Signal.LONG:
            return rex_prev >= signal_prev and rex < signal

        # Exit short if Rex crosses above signal
        if position == Signal.SHORT:
            return rex_prev <= signal_prev and rex > signal

        return False


class ASH(ExitIndicator):
    """
    Absolute Strength Histogram
    """

    def __init__(self, period: int = 9, smooth: int = 2):
        super().__init__("ASH", period=period, smooth=smooth)
        self.period = period
        self.smooth = smooth

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        close = df['close']

        # Bulls and Bears power
        bulls = 0.5 * (abs(close - close.shift(1)) + (close - close.shift(1)))
        bears = 0.5 * (abs(close - close.shift(1)) - (close - close.shift(1)))

        # Average
        avg_bulls = bulls.rolling(window=self.period).mean()
        avg_bears = bears.rolling(window=self.period).mean()

        # Smooth
        smooth_bulls = calculate_ema(avg_bulls, self.smooth)
        smooth_bears = calculate_ema(avg_bears, self.smooth)

        df['ash_bulls'] = smooth_bulls
        df['ash_bears'] = smooth_bears
        df['ash'] = smooth_bulls - smooth_bears

        return df

    def get_signal(self, df: pd.DataFrame, index: int) -> Signal:
        ash = df['ash'].iloc[index]

        if pd.isna(ash):
            return Signal.NEUTRAL

        if ash > 0:
            return Signal.LONG
        elif ash < 0:
            return Signal.SHORT

        return Signal.NEUTRAL

    def should_exit(self, df: pd.DataFrame, index: int, position: Signal) -> bool:
        if index < 1:
            return False

        ash = df['ash'].iloc[index]
        ash_prev = df['ash'].iloc[index - 1]

        if pd.isna(ash) or pd.isna(ash_prev):
            return False

        # Exit long if ASH crosses below zero
        if position == Signal.LONG:
            return ash_prev >= 0 and ash < 0

        # Exit short if ASH crosses above zero
        if position == Signal.SHORT:
            return ash_prev <= 0 and ash > 0

        return False


class SSL(ExitIndicator):
    """
    SSL Channel (Semaphore Signal Level)
    Popular NNFX exit indicator
    """

    def __init__(self, period: int = 10):
        super().__init__("SSL", period=period)
        self.period = period

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        high_ma = df['high'].rolling(window=self.period).mean()
        low_ma = df['low'].rolling(window=self.period).mean()

        # Determine which line to use
        ssl_up = pd.Series(index=df.index, dtype=float)
        ssl_down = pd.Series(index=df.index, dtype=float)

        hlv = pd.Series(index=df.index, dtype=float)
        hlv.iloc[0] = 0

        for i in range(1, len(df)):
            if df['close'].iloc[i] > high_ma.iloc[i]:
                hlv.iloc[i] = 1
            elif df['close'].iloc[i] < low_ma.iloc[i]:
                hlv.iloc[i] = -1
            else:
                hlv.iloc[i] = hlv.iloc[i - 1]

            if hlv.iloc[i] < 0:
                ssl_down.iloc[i] = high_ma.iloc[i]
                ssl_up.iloc[i] = low_ma.iloc[i]
            else:
                ssl_down.iloc[i] = low_ma.iloc[i]
                ssl_up.iloc[i] = high_ma.iloc[i]

        df['ssl_up'] = ssl_up
        df['ssl_down'] = ssl_down
        df['ssl_signal'] = hlv

        return df

    def get_signal(self, df: pd.DataFrame, index: int) -> Signal:
        sig = df['ssl_signal'].iloc[index]

        if pd.isna(sig):
            return Signal.NEUTRAL

        if sig > 0:
            return Signal.LONG
        elif sig < 0:
            return Signal.SHORT

        return Signal.NEUTRAL

    def should_exit(self, df: pd.DataFrame, index: int, position: Signal) -> bool:
        if index < 1:
            return False

        sig = df['ssl_signal'].iloc[index]
        sig_prev = df['ssl_signal'].iloc[index - 1]

        if pd.isna(sig) or pd.isna(sig_prev):
            return False

        # Exit long if SSL flips to short
        if position == Signal.LONG:
            return sig_prev > 0 and sig < 0

        # Exit short if SSL flips to long
        if position == Signal.SHORT:
            return sig_prev < 0 and sig > 0

        return False


class HalfTrend(ExitIndicator):
    """
    Half Trend Indicator
    Trend following exit indicator
    """

    def __init__(self, amplitude: int = 2, channel_deviation: float = 2.0):
        super().__init__("HalfTrend", amplitude=amplitude, channel_deviation=channel_deviation)
        self.amplitude = amplitude
        self.channel_deviation = channel_deviation

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        high = df['high']
        low = df['low']
        close = df['close']

        # ATR for channel
        atr = (high - low).rolling(window=100).mean()

        trend = pd.Series(index=df.index, dtype=float)
        trend.iloc[0] = 0

        max_low = low.rolling(window=self.amplitude).max()
        min_high = high.rolling(window=self.amplitude).min()

        up = pd.Series(index=df.index, dtype=float)
        down = pd.Series(index=df.index, dtype=float)

        up.iloc[0] = low.iloc[0]
        down.iloc[0] = high.iloc[0]

        for i in range(1, len(df)):
            up.iloc[i] = max(max_low.iloc[i], up.iloc[i - 1]) if trend.iloc[i - 1] >= 0 else max_low.iloc[i]
            down.iloc[i] = min(min_high.iloc[i], down.iloc[i - 1]) if trend.iloc[i - 1] < 0 else min_high.iloc[i]

            if trend.iloc[i - 1] >= 0 and close.iloc[i] < up.iloc[i]:
                trend.iloc[i] = -1
            elif trend.iloc[i - 1] < 0 and close.iloc[i] > down.iloc[i]:
                trend.iloc[i] = 1
            else:
                trend.iloc[i] = trend.iloc[i - 1]

        df['halftrend'] = trend
        df['halftrend_up'] = up
        df['halftrend_down'] = down

        return df

    def get_signal(self, df: pd.DataFrame, index: int) -> Signal:
        trend = df['halftrend'].iloc[index]

        if pd.isna(trend):
            return Signal.NEUTRAL

        if trend > 0:
            return Signal.LONG
        elif trend < 0:
            return Signal.SHORT

        return Signal.NEUTRAL

    def should_exit(self, df: pd.DataFrame, index: int, position: Signal) -> bool:
        if index < 1:
            return False

        trend = df['halftrend'].iloc[index]
        trend_prev = df['halftrend'].iloc[index - 1]

        if pd.isna(trend) or pd.isna(trend_prev):
            return False

        # Exit on trend flip
        if position == Signal.LONG:
            return trend_prev > 0 and trend < 0

        if position == Signal.SHORT:
            return trend_prev < 0 and trend > 0

        return False


class TSIExit(ExitIndicator):
    """
    True Strength Index with MA Overlay as Exit.
    TSI = EMA(EMA(momentum, long), short) / EMA(EMA(abs(momentum), long), short) * 100
    Signal line = EMA over TSI.
    Exit when TSI crosses its signal line against position direction.
    Community recommendation: NOT zero-cross, but line-cross for fewer false exits.
    """

    def __init__(self, long_period: int = 25, short_period: int = 13, signal_period: int = 7):
        super().__init__("TSI", long_period=long_period, short_period=short_period,
                         signal_period=signal_period)
        self.long_period = long_period
        self.short_period = short_period
        self.signal_period = signal_period
        self._tsi_col = f"tsi_{long_period}_{short_period}"
        self._sig_col = f"tsi_sig_{signal_period}"

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        close = df['close']
        momentum = close - close.shift(1)

        # Double smoothed momentum
        ema1_mom = calculate_ema(momentum, self.long_period)
        ema2_mom = calculate_ema(ema1_mom, self.short_period)

        # Double smoothed absolute momentum
        abs_mom = momentum.abs()
        ema1_abs = calculate_ema(abs_mom, self.long_period)
        ema2_abs = calculate_ema(ema1_abs, self.short_period)

        # TSI = 100 * double_smoothed_mom / double_smoothed_abs_mom
        tsi = 100 * ema2_mom / ema2_abs.replace(0, np.nan)
        df[self._tsi_col] = tsi

        # Signal line = EMA of TSI
        df[self._sig_col] = calculate_ema(tsi, self.signal_period)
        return df

    def get_signal(self, df: pd.DataFrame, index: int) -> Signal:
        tsi = df[self._tsi_col].iloc[index]
        sig = df[self._sig_col].iloc[index]
        if pd.isna(tsi) or pd.isna(sig):
            return Signal.NEUTRAL
        if tsi > sig:
            return Signal.LONG
        elif tsi < sig:
            return Signal.SHORT
        return Signal.NEUTRAL

    def should_exit(self, df: pd.DataFrame, index: int, position: Signal) -> bool:
        if index < 1:
            return False
        tsi = df[self._tsi_col].iloc[index]
        tsi_prev = df[self._tsi_col].iloc[index - 1]
        sig = df[self._sig_col].iloc[index]
        sig_prev = df[self._sig_col].iloc[index - 1]
        if pd.isna(tsi) or pd.isna(sig) or pd.isna(tsi_prev) or pd.isna(sig_prev):
            return False

        # Exit LONG when TSI crosses below signal line
        if position == Signal.LONG:
            return tsi_prev >= sig_prev and tsi < sig
        # Exit SHORT when TSI crosses above signal line
        if position == Signal.SHORT:
            return tsi_prev <= sig_prev and tsi > sig
        return False


class QQE(ExitIndicator):
    """
    Quantitative Qualitative Estimation (QQE) Exit.
    Based on smoothed RSI with dynamic volatility bands.
    Two lines: QQE fast line and QQE slow line (trailing).
    Exit on cross of fast vs slow line.
    """

    def __init__(self, rsi_period: int = 14, smooth_factor: float = 4.236, ema_period: int = 5):
        super().__init__("QQE", rsi_period=rsi_period, smooth_factor=smooth_factor)
        self.rsi_period = rsi_period
        self.smooth_factor = smooth_factor
        self.ema_period = ema_period
        self._fast_col = "qqe_fast"
        self._slow_col = "qqe_slow"

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        close = df['close']
        rsi = calculate_rsi(close, self.rsi_period)

        # Smooth RSI with EMA
        rsi_ma = calculate_ema(rsi, self.ema_period)

        # ATR of RSI (absolute change of smoothed RSI)
        atr_rsi = (rsi_ma - rsi_ma.shift(1)).abs()
        atr_rsi_ma = calculate_ema(atr_rsi, 2 * self.rsi_period)

        dar = atr_rsi_ma * self.smooth_factor

        # Build trailing bands
        n = len(df)
        rsi_vals = rsi_ma.values
        dar_vals = dar.values
        longband = np.full(n, np.nan)
        shortband = np.full(n, np.nan)
        trend = np.zeros(n)

        for i in range(1, n):
            if pd.isna(rsi_vals[i]) or pd.isna(dar_vals[i]):
                longband[i] = longband[i - 1] if not np.isnan(longband[i - 1]) else 0
                shortband[i] = shortband[i - 1] if not np.isnan(shortband[i - 1]) else 100
                trend[i] = trend[i - 1]
                continue

            nl = rsi_vals[i] - dar_vals[i]
            ns = rsi_vals[i] + dar_vals[i]

            prev_lb = longband[i - 1] if not np.isnan(longband[i - 1]) else 0
            prev_sb = shortband[i - 1] if not np.isnan(shortband[i - 1]) else 100

            longband[i] = nl if (rsi_vals[i - 1] if not pd.isna(rsi_vals[i - 1]) else 0) > prev_lb else max(nl, prev_lb)
            shortband[i] = ns if (rsi_vals[i - 1] if not pd.isna(rsi_vals[i - 1]) else 100) < prev_sb else min(ns, prev_sb)

            # Trend detection
            if trend[i - 1] == 1:
                if rsi_vals[i] < longband[i]:
                    trend[i] = -1
                else:
                    trend[i] = 1
            else:
                if rsi_vals[i] > shortband[i]:
                    trend[i] = 1
                else:
                    trend[i] = -1

        # QQE fast = smoothed RSI, QQE slow = trailing band
        df[self._fast_col] = rsi_ma
        trail = np.where(trend == 1, longband, shortband)
        df[self._slow_col] = trail
        return df

    def get_signal(self, df: pd.DataFrame, index: int) -> Signal:
        fast = df[self._fast_col].iloc[index]
        slow = df[self._slow_col].iloc[index]
        if pd.isna(fast) or pd.isna(slow):
            return Signal.NEUTRAL
        if fast > slow:
            return Signal.LONG
        elif fast < slow:
            return Signal.SHORT
        return Signal.NEUTRAL

    def should_exit(self, df: pd.DataFrame, index: int, position: Signal) -> bool:
        if index < 1:
            return False
        fast = df[self._fast_col].iloc[index]
        fast_prev = df[self._fast_col].iloc[index - 1]
        slow = df[self._slow_col].iloc[index]
        slow_prev = df[self._slow_col].iloc[index - 1]
        if pd.isna(fast) or pd.isna(slow) or pd.isna(fast_prev) or pd.isna(slow_prev):
            return False

        # Exit LONG when QQE fast crosses below slow
        if position == Signal.LONG:
            return fast_prev >= slow_prev and fast < slow
        # Exit SHORT when QQE fast crosses above slow
        if position == Signal.SHORT:
            return fast_prev <= slow_prev and fast > slow
        return False


class ChandelierExit(ExitIndicator):
    """
    Chandelier Exit - ATR-based dynamic trailing exit.
    Long exit = Highest High(n) - mult * ATR(n)
    Short exit = Lowest Low(n) + mult * ATR(n)
    Exit when price crosses the chandelier level.
    """

    def __init__(self, period: int = 22, atr_mult: float = 3.0):
        super().__init__("Chandelier", period=period, atr_mult=atr_mult)
        self.period = period
        self.atr_mult = atr_mult
        self._long_col = f"chand_long_{period}_{atr_mult}"
        self._short_col = f"chand_short_{period}_{atr_mult}"

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        high = df['high']
        low = df['low']
        close = df['close']

        # ATR (Wilder's)
        tr = pd.concat([
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs()
        ], axis=1).max(axis=1)

        atr = tr.ewm(alpha=1.0 / self.period, min_periods=self.period, adjust=False).mean()

        hh = high.rolling(window=self.period).max()
        ll = low.rolling(window=self.period).min()

        df[self._long_col] = hh - self.atr_mult * atr   # Long chandelier (exit below)
        df[self._short_col] = ll + self.atr_mult * atr   # Short chandelier (exit above)
        return df

    def get_signal(self, df: pd.DataFrame, index: int) -> Signal:
        close = df['close'].iloc[index]
        long_exit = df[self._long_col].iloc[index]
        short_exit = df[self._short_col].iloc[index]
        if pd.isna(long_exit) or pd.isna(short_exit):
            return Signal.NEUTRAL
        if close > short_exit:
            return Signal.LONG
        elif close < long_exit:
            return Signal.SHORT
        return Signal.NEUTRAL

    def should_exit(self, df: pd.DataFrame, index: int, position: Signal) -> bool:
        if index < 1:
            return False
        close = df['close'].iloc[index]
        close_prev = df['close'].iloc[index - 1]

        if position == Signal.LONG:
            lvl = df[self._long_col].iloc[index]
            lvl_prev = df[self._long_col].iloc[index - 1]
            if pd.isna(lvl) or pd.isna(lvl_prev):
                return False
            return close_prev >= lvl_prev and close < lvl
        if position == Signal.SHORT:
            lvl = df[self._short_col].iloc[index]
            lvl_prev = df[self._short_col].iloc[index - 1]
            if pd.isna(lvl) or pd.isna(lvl_prev):
                return False
            return close_prev <= lvl_prev and close > lvl
        return False


class HeikenAshiExit(ExitIndicator):
    """
    Heiken Ashi Exit - VP's default recommendation.
    Exit when N consecutive opposite HA candles appear.
    HA Close = (O+H+L+C)/4, HA Open = (prev_HA_O + prev_HA_C)/2
    HA bullish = HA_Close > HA_Open, bearish = HA_Close < HA_Open
    Community: 2 consecutive opposite candles as exit signal.
    """

    def __init__(self, consecutive: int = 2):
        super().__init__("HeikenAshi", consecutive=consecutive)
        self.consecutive = consecutive
        self._ha_dir_col = f"ha_dir_{consecutive}"

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        o = df['open'].values
        h = df['high'].values
        l = df['low'].values
        c = df['close'].values
        n = len(df)

        ha_close = (o + h + l + c) / 4.0
        ha_open = np.full(n, np.nan)
        ha_open[0] = o[0]
        for i in range(1, n):
            ha_open[i] = (ha_open[i - 1] + ha_close[i - 1]) / 2.0

        # Direction: 1=bullish, -1=bearish
        ha_dir = np.where(ha_close > ha_open, 1, -1)

        # Count consecutive same direction
        consec = np.zeros(n, dtype=int)
        consec[0] = 1
        for i in range(1, n):
            if ha_dir[i] == ha_dir[i - 1]:
                consec[i] = consec[i - 1] + 1
            else:
                consec[i] = 1

        df[self._ha_dir_col] = ha_dir
        df['ha_consec'] = consec
        return df

    def get_signal(self, df: pd.DataFrame, index: int) -> Signal:
        d = df[self._ha_dir_col].iloc[index]
        if d > 0:
            return Signal.LONG
        elif d < 0:
            return Signal.SHORT
        return Signal.NEUTRAL

    def should_exit(self, df: pd.DataFrame, index: int, position: Signal) -> bool:
        if index < self.consecutive:
            return False
        d = df[self._ha_dir_col].iloc[index]
        consec = df['ha_consec'].iloc[index]

        # Exit LONG when N consecutive bearish HA candles
        if position == Signal.LONG:
            return d < 0 and consec >= self.consecutive
        # Exit SHORT when N consecutive bullish HA candles
        if position == Signal.SHORT:
            return d > 0 and consec >= self.consecutive
        return False


class CCIFlipExit(ExitIndicator):
    """
    CCI Flip as Exit - use C1 (CCI) as exit indicator.
    Exit when CCI crosses zero against position direction.
    Community consensus: "many traders use C1 flip as exit"
    """

    def __init__(self, period: int = 20):
        super().__init__("CCI-Flip", period=period)
        self.period = period
        self._col = f"cci_exit_{period}"

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        close = df['close']
        typical = (df['high'] + df['low'] + close) / 3
        sma = typical.rolling(window=self.period).mean()
        mad = typical.rolling(window=self.period).apply(
            lambda x: np.mean(np.abs(x - np.mean(x))), raw=True
        )
        df[self._col] = (typical - sma) / (0.015 * mad)
        return df

    def get_signal(self, df: pd.DataFrame, index: int) -> Signal:
        val = df[self._col].iloc[index]
        if pd.isna(val):
            return Signal.NEUTRAL
        if val > 0:
            return Signal.LONG
        elif val < 0:
            return Signal.SHORT
        return Signal.NEUTRAL

    def should_exit(self, df: pd.DataFrame, index: int, position: Signal) -> bool:
        if index < 1:
            return False
        val = df[self._col].iloc[index]
        val_prev = df[self._col].iloc[index - 1]
        if pd.isna(val) or pd.isna(val_prev):
            return False

        # Exit LONG when CCI crosses below zero
        if position == Signal.LONG:
            return val_prev >= 0 and val < 0
        # Exit SHORT when CCI crosses above zero
        if position == Signal.SHORT:
            return val_prev <= 0 and val > 0
        return False


# Registry of all exit indicators
EXIT_INDICATORS = {
    "rex": RexOscillator,
    "ash": ASH,
    "ssl": SSL,
    "halftrend": HalfTrend,
    "tsi": TSIExit,
    "qqe": QQE,
    "chandelier": ChandelierExit,
    "heiken_ashi": HeikenAshiExit,
    "cci_flip": CCIFlipExit,
}
