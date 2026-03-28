"""
Confirmation Indicators (C1 and C2) for NNFX Algorithm
"""

import pandas as pd
import numpy as np
from .base import ConfirmationIndicator, Signal, calculate_ema, calculate_rsi, calculate_rma


class MACD(ConfirmationIndicator):
    """
    Moving Average Convergence Divergence
    Signal: LONG when MACD > Signal line, SHORT when MACD < Signal line
    """

    def __init__(self, fast: int = 12, slow: int = 26, signal: int = 9):
        super().__init__("MACD", fast=fast, slow=slow, signal=signal)
        self.fast = fast
        self.slow = slow
        self.signal_period = signal

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        ema_fast = calculate_ema(df['close'], self.fast)
        ema_slow = calculate_ema(df['close'], self.slow)

        df['macd_line'] = ema_fast - ema_slow
        df['macd_signal'] = calculate_ema(df['macd_line'], self.signal_period)
        df['macd_hist'] = df['macd_line'] - df['macd_signal']

        return df

    def get_signal(self, df: pd.DataFrame, index: int) -> Signal:
        if index < 1:
            return Signal.NEUTRAL

        hist_now = df['macd_hist'].iloc[index]
        hist_prev = df['macd_hist'].iloc[index - 1]

        # Cross above zero line
        if hist_prev <= 0 and hist_now > 0:
            return Signal.LONG
        # Cross below zero line
        elif hist_prev >= 0 and hist_now < 0:
            return Signal.SHORT

        # Already in trend
        if hist_now > 0:
            return Signal.LONG
        elif hist_now < 0:
            return Signal.SHORT

        return Signal.NEUTRAL


class RSI(ConfirmationIndicator):
    """
    Relative Strength Index
    Signal: LONG when RSI > 50 (bullish), SHORT when RSI < 50 (bearish)
    """

    def __init__(self, period: int = 14, overbought: int = 70, oversold: int = 30):
        super().__init__("RSI", period=period, overbought=overbought, oversold=oversold)
        self.period = period
        self.overbought = overbought
        self.oversold = oversold

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        df['rsi'] = calculate_rsi(df['close'], self.period)
        return df

    def get_signal(self, df: pd.DataFrame, index: int) -> Signal:
        rsi = df['rsi'].iloc[index]

        if pd.isna(rsi):
            return Signal.NEUTRAL

        # Use 50 as neutral line for trend confirmation
        if rsi > 50:
            return Signal.LONG
        elif rsi < 50:
            return Signal.SHORT

        return Signal.NEUTRAL


class Stochastic(ConfirmationIndicator):
    """
    Stochastic Oscillator - Crossover Style
    Signal based on K and D line relationship:
    - LONG when K > D and K > 20 (bullish momentum, not oversold)
    - SHORT when K < D and K < 80 (bearish momentum, not overbought)
    """

    def __init__(self, k_period: int = 14, d_period: int = 3, smooth: int = 3):
        super().__init__("Stochastic", k_period=k_period, d_period=d_period, smooth=smooth)
        self.k_period = k_period
        self.d_period = d_period
        self.smooth = smooth

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        low_min = df['low'].rolling(window=self.k_period).min()
        high_max = df['high'].rolling(window=self.k_period).max()

        stoch_k = 100 * (df['close'] - low_min) / (high_max - low_min)
        df['stoch_k'] = stoch_k.rolling(window=self.smooth).mean()
        df['stoch_d'] = df['stoch_k'].rolling(window=self.d_period).mean()

        return df

    def get_signal(self, df: pd.DataFrame, index: int) -> Signal:
        if index < 1:
            return Signal.NEUTRAL

        k = df['stoch_k'].iloc[index]
        d = df['stoch_d'].iloc[index]

        if pd.isna(k) or pd.isna(d):
            return Signal.NEUTRAL

        # Crossover Style: K vs D relationship
        if k > d and k > 20:  # Bullish: K above D, not oversold
            return Signal.LONG
        elif k < d and k < 80:  # Bearish: K below D, not overbought
            return Signal.SHORT

        return Signal.NEUTRAL


class CCI(ConfirmationIndicator):
    """
    Commodity Channel Index
    Signal: LONG when CCI > 0, SHORT when CCI < 0
    """

    def __init__(self, period: int = 20):
        super().__init__("CCI", period=period)
        self.period = period

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        tp = (df['high'] + df['low'] + df['close']) / 3
        sma_tp = tp.rolling(window=self.period).mean()
        mad = tp.rolling(window=self.period).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)

        df['cci'] = (tp - sma_tp) / (0.015 * mad)
        return df

    def get_signal(self, df: pd.DataFrame, index: int) -> Signal:
        cci = df['cci'].iloc[index]

        if pd.isna(cci):
            return Signal.NEUTRAL

        if cci > 0:
            return Signal.LONG
        elif cci < 0:
            return Signal.SHORT

        return Signal.NEUTRAL


class ADX(ConfirmationIndicator):
    """
    Average Directional Index with DI+/DI-
    Signal: LONG when DI+ > DI-, SHORT when DI- > DI+
    Also provides trend strength (ADX value)
    """

    def __init__(self, period: int = 14, threshold: int = 25):
        super().__init__("ADX", period=period, threshold=threshold)
        self.period = period
        self.threshold = threshold

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        high = df['high']
        low = df['low']
        close = df['close']

        # Calculate +DM and -DM
        plus_dm = high.diff()
        minus_dm = -low.diff()

        plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0)
        minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0)

        # True Range
        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

        # Smoothed values using Wilder's RMA (matches TradingView)
        atr = calculate_rma(tr, self.period)
        plus_di = 100 * (calculate_rma(plus_dm, self.period) / atr)
        minus_di = 100 * (calculate_rma(minus_dm, self.period) / atr)

        # ADX using Wilder's RMA
        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di)
        adx = calculate_rma(dx, self.period)

        df['adx'] = adx
        df['plus_di'] = plus_di
        df['minus_di'] = minus_di

        return df

    def get_signal(self, df: pd.DataFrame, index: int) -> Signal:
        adx = df['adx'].iloc[index]
        plus_di = df['plus_di'].iloc[index]
        minus_di = df['minus_di'].iloc[index]

        if pd.isna(adx) or pd.isna(plus_di):
            return Signal.NEUTRAL

        # Only signal if trend is strong enough
        if adx < self.threshold:
            return Signal.NEUTRAL

        if plus_di > minus_di:
            return Signal.LONG
        elif minus_di > plus_di:
            return Signal.SHORT

        return Signal.NEUTRAL


class FisherTransform(ConfirmationIndicator):
    """
    Fisher Transform Indicator
    Converts price data into a Gaussian normal distribution for clearer turning points.
    Signal: Crossover between Fisher line and its trigger (shifted by 1).
    - LONG when Fisher crosses above trigger
    - SHORT when Fisher crosses below trigger
    """

    def __init__(self, period: int = 10):
        super().__init__("FisherTransform", period=period)
        self.period = period

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        median_price = (df['high'] + df['low']) / 2

        lowest = median_price.rolling(window=self.period).min()
        highest = median_price.rolling(window=self.period).max()

        # Normalize to -1 / +1 range
        raw = 2 * ((median_price - lowest) / (highest - lowest)) - 1
        raw = raw.fillna(0)

        # Smoothed value with clamping
        value = np.zeros(len(df))
        for i in range(1, len(df)):
            r = raw.iloc[i]
            if pd.isna(r):
                r = 0
            value[i] = 0.33 * 2 * r + 0.67 * value[i - 1]
            value[i] = np.clip(value[i], -0.999, 0.999)

        value_series = pd.Series(value, index=df.index)

        # Fisher Transform
        df['fisher'] = 0.5 * np.log((1 + value_series) / (1 - value_series))
        df['fisher_trigger'] = df['fisher'].shift(1)

        return df

    def get_signal(self, df: pd.DataFrame, index: int) -> Signal:
        if index < 2:
            return Signal.NEUTRAL

        fisher = df['fisher'].iloc[index]
        fisher_prev = df['fisher'].iloc[index - 1]
        trigger = df['fisher_trigger'].iloc[index]
        trigger_prev = df['fisher_trigger'].iloc[index - 1]

        if pd.isna(fisher) or pd.isna(trigger) or pd.isna(trigger_prev):
            return Signal.NEUTRAL

        # Bullish crossover: Fisher crosses above trigger
        if fisher > trigger and fisher_prev <= trigger_prev:
            return Signal.LONG
        # Bearish crossover: Fisher crosses below trigger
        elif fisher < trigger and fisher_prev >= trigger_prev:
            return Signal.SHORT

        return Signal.NEUTRAL


class AO(ConfirmationIndicator):
    """
    Awesome Oscillator (Bill Williams)
    Signal: LONG when AO > 0, SHORT when AO < 0
    """

    def __init__(self, fast: int = 5, slow: int = 34):
        super().__init__("AO", fast=fast, slow=slow)
        self.fast = fast
        self.slow = slow

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        median_price = (df['high'] + df['low']) / 2
        df['ao'] = median_price.rolling(window=self.fast).mean() - median_price.rolling(window=self.slow).mean()
        return df

    def get_signal(self, df: pd.DataFrame, index: int) -> Signal:
        ao = df['ao'].iloc[index]

        if pd.isna(ao):
            return Signal.NEUTRAL

        if ao > 0:
            return Signal.LONG
        elif ao < 0:
            return Signal.SHORT

        return Signal.NEUTRAL


# Registry of all confirmation indicators
CONFIRMATIONS = {
    "macd": MACD,
    "rsi": RSI,
    "stochastic": Stochastic,
    "cci": CCI,
    "adx": ADX,
    "ao": AO,
    "fisher": FisherTransform,
}
