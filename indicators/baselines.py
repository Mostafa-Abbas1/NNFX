"""
Baseline Indicators for NNFX Algorithm
"""

import pandas as pd
import numpy as np
from .base import BaselineIndicator, Signal, calculate_ema, calculate_sma


class KijunSen(BaselineIndicator):
    """
    Kijun-Sen (Base Line) from Ichimoku Cloud
    Formula: (Highest High + Lowest Low) / 2 over period
    """

    def __init__(self, period: int = 26):
        super().__init__("Kijun-Sen", period=period)
        self.period = period
        self._col_name = f"kijun_{period}"

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        high_max = df['high'].rolling(window=self.period).max()
        low_min = df['low'].rolling(window=self.period).min()
        df[self._col_name] = (high_max + low_min) / 2
        return df

    def get_baseline_value(self, df: pd.DataFrame, index: int) -> float:
        return df[self._col_name].iloc[index]


class McGinleyDynamic(BaselineIndicator):
    """
    McGinley Dynamic - adaptive moving average
    Adjusts speed based on price movement
    """

    def __init__(self, period: int = 14):
        super().__init__("McGinley Dynamic", period=period)
        self.period = period
        self._col_name = f"mcginley_{period}"

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        close = df['close']
        md = pd.Series(index=df.index, dtype=float)
        md.iloc[0] = close.iloc[0]

        for i in range(1, len(close)):
            prev_md = md.iloc[i - 1]
            curr_close = close.iloc[i]
            # McGinley formula
            md.iloc[i] = prev_md + (curr_close - prev_md) / (self.period * (curr_close / prev_md) ** 4)

        df[self._col_name] = md
        return df

    def get_baseline_value(self, df: pd.DataFrame, index: int) -> float:
        return df[self._col_name].iloc[index]


class EMA(BaselineIndicator):
    """Exponential Moving Average as Baseline"""

    def __init__(self, period: int = 50):
        super().__init__("EMA", period=period)
        self.period = period
        self._col_name = f"ema_{period}"

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        df[self._col_name] = calculate_ema(df['close'], self.period)
        return df

    def get_baseline_value(self, df: pd.DataFrame, index: int) -> float:
        return df[self._col_name].iloc[index]


class SMA(BaselineIndicator):
    """Simple Moving Average as Baseline"""

    def __init__(self, period: int = 50):
        super().__init__("SMA", period=period)
        self.period = period
        self._col_name = f"sma_{period}"

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        df[self._col_name] = calculate_sma(df['close'], self.period)
        return df

    def get_baseline_value(self, df: pd.DataFrame, index: int) -> float:
        return df[self._col_name].iloc[index]


class ALMA(BaselineIndicator):
    """
    Arnaud Legoux Moving Average
    Low lag, smooth moving average
    """

    def __init__(self, period: int = 50, offset: float = 0.85, sigma: float = 6):
        super().__init__("ALMA", period=period, offset=offset, sigma=sigma)
        self.period = period
        self.offset = offset
        self.sigma = sigma
        self._col_name = f"alma_{period}"

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        close = df['close']
        m = self.offset * (self.period - 1)
        s = self.period / self.sigma

        weights = np.array([np.exp(-((i - m) ** 2) / (2 * s * s)) for i in range(self.period)])
        weights = weights / weights.sum()

        alma = close.rolling(window=self.period).apply(
            lambda x: np.sum(x * weights), raw=True
        )
        df[self._col_name] = alma
        return df

    def get_baseline_value(self, df: pd.DataFrame, index: int) -> float:
        return df[self._col_name].iloc[index]


class KAMA(BaselineIndicator):
    """
    Kaufman Adaptive Moving Average
    Adapts speed based on market efficiency (trending vs ranging)
    ER = |close - close[n]| / sum(|close[i] - close[i-1]|)
    SC = (ER * (fast_sc - slow_sc) + slow_sc)^2
    KAMA = KAMA[-1] + SC * (close - KAMA[-1])
    """

    def __init__(self, period: int = 10, fast_period: int = 2, slow_period: int = 30):
        super().__init__("KAMA", period=period, fast_period=fast_period, slow_period=slow_period)
        self.period = period
        self.fast_sc = 2.0 / (fast_period + 1)
        self.slow_sc = 2.0 / (slow_period + 1)
        self._col_name = f"kama_{period}"

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        close = df['close'].values
        n = len(close)
        kama = np.full(n, np.nan)

        # First KAMA value = close at period index
        if n > self.period:
            kama[self.period] = close[self.period]

            for i in range(self.period + 1, n):
                # Efficiency Ratio
                direction = abs(close[i] - close[i - self.period])
                volatility = sum(abs(close[j] - close[j - 1]) for j in range(i - self.period + 1, i + 1))
                er = direction / volatility if volatility > 0 else 0

                # Smoothing Constant
                sc = (er * (self.fast_sc - self.slow_sc) + self.slow_sc) ** 2

                # KAMA
                kama[i] = kama[i - 1] + sc * (close[i] - kama[i - 1])

        df[self._col_name] = kama
        return df

    def get_baseline_value(self, df: pd.DataFrame, index: int) -> float:
        return df[self._col_name].iloc[index]


class HMA(BaselineIndicator):
    """
    Hull Moving Average
    Fast and smooth, reduced lag
    """

    def __init__(self, period: int = 20):
        super().__init__("HMA", period=period)
        self.period = period
        self._col_name = f"hma_{period}"

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        close = df['close']
        half_period = int(self.period / 2)
        sqrt_period = int(np.sqrt(self.period))

        wma_half = close.rolling(window=half_period).apply(
            lambda x: np.sum(x * np.arange(1, half_period + 1)) / np.sum(np.arange(1, half_period + 1)),
            raw=True
        )
        wma_full = close.rolling(window=self.period).apply(
            lambda x: np.sum(x * np.arange(1, self.period + 1)) / np.sum(np.arange(1, self.period + 1)),
            raw=True
        )

        raw_hma = 2 * wma_half - wma_full
        hma = raw_hma.rolling(window=sqrt_period).apply(
            lambda x: np.sum(x * np.arange(1, sqrt_period + 1)) / np.sum(np.arange(1, sqrt_period + 1)),
            raw=True
        )

        df[self._col_name] = hma
        return df

    def get_baseline_value(self, df: pd.DataFrame, index: int) -> float:
        return df[self._col_name].iloc[index]


class TenkanSen(BaselineIndicator):
    """
    Tenkan-Sen (Conversion Line) from Ichimoku Cloud
    Formula: (Highest High + Lowest Low) / 2 over period (default 9)
    Faster than Kijun-Sen, generates more signals.
    """

    def __init__(self, period: int = 9):
        super().__init__("Tenkan-Sen", period=period)
        self.period = period
        self._col_name = f"tenkan_{period}"

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        high_max = df['high'].rolling(window=self.period).max()
        low_min = df['low'].rolling(window=self.period).min()
        df[self._col_name] = (high_max + low_min) / 2
        return df

    def get_baseline_value(self, df: pd.DataFrame, index: int) -> float:
        return df[self._col_name].iloc[index]


class TenkanKijunCross(BaselineIndicator):
    """
    Tenkan/Kijun Cross (TK Cross)
    Signal: LONG when Tenkan crosses above Kijun, SHORT when below.
    Baseline value = Kijun-Sen (for MaxDist and Pending checks).
    """

    def __init__(self, tenkan_period: int = 9, kijun_period: int = 26):
        super().__init__("TK-Cross", tenkan_period=tenkan_period, kijun_period=kijun_period)
        self.tenkan_period = tenkan_period
        self.kijun_period = kijun_period
        self._tenkan_col = f"tk_tenkan_{tenkan_period}"
        self._kijun_col = f"tk_kijun_{kijun_period}"

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        high_t = df['high'].rolling(window=self.tenkan_period).max()
        low_t = df['low'].rolling(window=self.tenkan_period).min()
        df[self._tenkan_col] = (high_t + low_t) / 2

        high_k = df['high'].rolling(window=self.kijun_period).max()
        low_k = df['low'].rolling(window=self.kijun_period).min()
        df[self._kijun_col] = (high_k + low_k) / 2
        return df

    def get_baseline_value(self, df: pd.DataFrame, index: int) -> float:
        return df[self._kijun_col].iloc[index]

    def get_signal(self, df: pd.DataFrame, index: int) -> Signal:
        if index < 1:
            return Signal.NEUTRAL
        tenkan_now = df[self._tenkan_col].iloc[index]
        tenkan_prev = df[self._tenkan_col].iloc[index - 1]
        kijun_now = df[self._kijun_col].iloc[index]
        kijun_prev = df[self._kijun_col].iloc[index - 1]

        if pd.isna(tenkan_now) or pd.isna(kijun_now) or pd.isna(tenkan_prev) or pd.isna(kijun_prev):
            return Signal.NEUTRAL

        # Tenkan crosses above Kijun = LONG
        if tenkan_prev <= kijun_prev and tenkan_now > kijun_now:
            return Signal.LONG
        # Tenkan crosses below Kijun = SHORT
        elif tenkan_prev >= kijun_prev and tenkan_now < kijun_now:
            return Signal.SHORT
        return Signal.NEUTRAL


class KumoBreakout(BaselineIndicator):
    """
    Kumo (Cloud) Breakout
    Signal: LONG when price crosses above Cloud top, SHORT when below Cloud bottom.
    Cloud = area between Senkou Span A and Senkou Span B.
    Senkou A = (Tenkan + Kijun) / 2, shifted 26 ahead (we use unshifted for current signal).
    Senkou B = (HH + LL) / 2 over 52, shifted 26 ahead (we use unshifted).
    Baseline value = midpoint of cloud.
    """

    def __init__(self, tenkan_period: int = 9, kijun_period: int = 26, senkou_b_period: int = 52):
        super().__init__("Kumo-Breakout", tenkan_period=tenkan_period,
                         kijun_period=kijun_period, senkou_b_period=senkou_b_period)
        self.tenkan_period = tenkan_period
        self.kijun_period = kijun_period
        self.senkou_b_period = senkou_b_period
        self._span_a_col = "kumo_span_a"
        self._span_b_col = "kumo_span_b"
        self._cloud_top_col = "kumo_top"
        self._cloud_bot_col = "kumo_bot"
        self._mid_col = "kumo_mid"

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        high_t = df['high'].rolling(window=self.tenkan_period).max()
        low_t = df['low'].rolling(window=self.tenkan_period).min()
        tenkan = (high_t + low_t) / 2

        high_k = df['high'].rolling(window=self.kijun_period).max()
        low_k = df['low'].rolling(window=self.kijun_period).min()
        kijun = (high_k + low_k) / 2

        # Senkou Span A (unshifted - current cloud)
        df[self._span_a_col] = (tenkan + kijun) / 2

        # Senkou Span B (unshifted - current cloud)
        high_b = df['high'].rolling(window=self.senkou_b_period).max()
        low_b = df['low'].rolling(window=self.senkou_b_period).min()
        df[self._span_b_col] = (high_b + low_b) / 2

        df[self._cloud_top_col] = df[[self._span_a_col, self._span_b_col]].max(axis=1)
        df[self._cloud_bot_col] = df[[self._span_a_col, self._span_b_col]].min(axis=1)
        df[self._mid_col] = (df[self._cloud_top_col] + df[self._cloud_bot_col]) / 2
        return df

    def get_baseline_value(self, df: pd.DataFrame, index: int) -> float:
        return df[self._mid_col].iloc[index]

    def get_signal(self, df: pd.DataFrame, index: int) -> Signal:
        if index < 1:
            return Signal.NEUTRAL
        close_now = df['close'].iloc[index]
        close_prev = df['close'].iloc[index - 1]
        top_now = df[self._cloud_top_col].iloc[index]
        top_prev = df[self._cloud_top_col].iloc[index - 1]
        bot_now = df[self._cloud_bot_col].iloc[index]
        bot_prev = df[self._cloud_bot_col].iloc[index - 1]

        if pd.isna(top_now) or pd.isna(bot_now) or pd.isna(top_prev) or pd.isna(bot_prev):
            return Signal.NEUTRAL

        # Price crosses above cloud top = LONG
        if close_prev <= top_prev and close_now > top_now:
            return Signal.LONG
        # Price crosses below cloud bottom = SHORT
        elif close_prev >= bot_prev and close_now < bot_now:
            return Signal.SHORT
        return Signal.NEUTRAL


class KumoChikouBreakout(BaselineIndicator):
    """
    Kumo Breakout + Chikou Span confirmation.
    Signal: Same as Kumo Breakout, but only if Chikou Span confirms direction.
    Chikou = current close placed 26 bars back. Confirm = Chikou > price 26 bars ago (LONG).
    Baseline value = cloud midpoint.
    """

    def __init__(self, tenkan_period: int = 9, kijun_period: int = 26,
                 senkou_b_period: int = 52, chikou_period: int = 26):
        super().__init__("Kumo-Chikou", tenkan_period=tenkan_period,
                         kijun_period=kijun_period, senkou_b_period=senkou_b_period,
                         chikou_period=chikou_period)
        self.tenkan_period = tenkan_period
        self.kijun_period = kijun_period
        self.senkou_b_period = senkou_b_period
        self.chikou_period = chikou_period
        self._span_a_col = "kc_span_a"
        self._span_b_col = "kc_span_b"
        self._cloud_top_col = "kc_top"
        self._cloud_bot_col = "kc_bot"
        self._mid_col = "kc_mid"

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        high_t = df['high'].rolling(window=self.tenkan_period).max()
        low_t = df['low'].rolling(window=self.tenkan_period).min()
        tenkan = (high_t + low_t) / 2

        high_k = df['high'].rolling(window=self.kijun_period).max()
        low_k = df['low'].rolling(window=self.kijun_period).min()
        kijun = (high_k + low_k) / 2

        df[self._span_a_col] = (tenkan + kijun) / 2

        high_b = df['high'].rolling(window=self.senkou_b_period).max()
        low_b = df['low'].rolling(window=self.senkou_b_period).min()
        df[self._span_b_col] = (high_b + low_b) / 2

        df[self._cloud_top_col] = df[[self._span_a_col, self._span_b_col]].max(axis=1)
        df[self._cloud_bot_col] = df[[self._span_a_col, self._span_b_col]].min(axis=1)
        df[self._mid_col] = (df[self._cloud_top_col] + df[self._cloud_bot_col]) / 2
        return df

    def get_baseline_value(self, df: pd.DataFrame, index: int) -> float:
        return df[self._mid_col].iloc[index]

    def get_signal(self, df: pd.DataFrame, index: int) -> Signal:
        if index < 1 or index < self.chikou_period:
            return Signal.NEUTRAL
        close_now = df['close'].iloc[index]
        close_prev = df['close'].iloc[index - 1]
        top_now = df[self._cloud_top_col].iloc[index]
        top_prev = df[self._cloud_top_col].iloc[index - 1]
        bot_now = df[self._cloud_bot_col].iloc[index]
        bot_prev = df[self._cloud_bot_col].iloc[index - 1]

        if pd.isna(top_now) or pd.isna(bot_now) or pd.isna(top_prev) or pd.isna(bot_prev):
            return Signal.NEUTRAL

        # Chikou check: current close vs close 26 bars ago
        close_past = df['close'].iloc[index - self.chikou_period]

        # Price crosses above cloud top + Chikou confirms
        if close_prev <= top_prev and close_now > top_now:
            if close_now > close_past:  # Chikou above past price
                return Signal.LONG
        # Price crosses below cloud bottom + Chikou confirms
        elif close_prev >= bot_prev and close_now < bot_now:
            if close_now < close_past:  # Chikou below past price
                return Signal.SHORT
        return Signal.NEUTRAL


class EhlersSuperSmoother(BaselineIndicator):
    """
    Ehlers 2-Pole Super Smoother Filter
    DSP-based filter with minimal lag and no repainting.
    From John Ehlers' "Cybernetic Analysis for Stocks and Futures".

    Formula:
    a1 = exp(-sqrt(2) * pi / period)
    b1 = 2 * a1 * cos(sqrt(2) * pi / period)
    c2 = b1, c3 = -a1^2, c1 = 1 - c2 - c3
    filt[i] = c1 * (price[i] + price[i-1]) / 2 + c2 * filt[i-1] + c3 * filt[i-2]
    """

    def __init__(self, period: int = 70):
        super().__init__("Ehlers-SS", period=period)
        self.period = period
        self._col_name = f"ehlers_ss_{period}"

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        close = df['close'].values
        n = len(close)
        filt = np.full(n, np.nan)

        a1 = np.exp(-np.sqrt(2) * np.pi / self.period)
        b1 = 2 * a1 * np.cos(np.sqrt(2) * np.pi / self.period)
        c2 = b1
        c3 = -a1 * a1
        c1 = 1 - c2 - c3

        # Initialize first values
        if n > 1:
            filt[0] = close[0]
            filt[1] = close[1]

            for i in range(2, n):
                filt[i] = c1 * (close[i] + close[i - 1]) / 2 + c2 * filt[i - 1] + c3 * filt[i - 2]

        df[self._col_name] = filt
        return df

    def get_baseline_value(self, df: pd.DataFrame, index: int) -> float:
        return df[self._col_name].iloc[index]


class EhlersSuperSmootherBands(BaselineIndicator):
    """
    Ehlers 2-Pole Super Smoother with ATR Bands.
    Signal: LONG when price crosses above upper band, SHORT when below lower band.
    Baseline value = center line (for MaxDist and trend checks).
    Bands = center +/- atr_mult * ATR(14).
    """

    def __init__(self, period: int = 50, atr_mult: float = 1.0, atr_period: int = 14):
        super().__init__("Ehlers-SS-Band", period=period, atr_mult=atr_mult)
        self.period = period
        self.atr_mult = atr_mult
        self.atr_period = atr_period
        self._center_col = f"essb_center_{period}_{atr_mult}"
        self._upper_col = f"essb_upper_{period}_{atr_mult}"
        self._lower_col = f"essb_lower_{period}_{atr_mult}"

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        close = df['close'].values
        n = len(close)
        filt = np.full(n, np.nan)

        a1 = np.exp(-np.sqrt(2) * np.pi / self.period)
        b1 = 2 * a1 * np.cos(np.sqrt(2) * np.pi / self.period)
        c2 = b1
        c3 = -a1 * a1
        c1 = 1 - c2 - c3

        if n > 1:
            filt[0] = close[0]
            filt[1] = close[1]
            for i in range(2, n):
                filt[i] = c1 * (close[i] + close[i - 1]) / 2 + c2 * filt[i - 1] + c3 * filt[i - 2]

        df[self._center_col] = filt

        # ATR berechnen (Wilder's RMA)
        high = df['high'].values
        low = df['low'].values
        tr = np.maximum(high - low,
                        np.maximum(np.abs(high - np.roll(close, 1)),
                                   np.abs(low - np.roll(close, 1))))
        tr[0] = high[0] - low[0]
        atr = np.full(n, np.nan)
        if n > self.atr_period:
            atr[self.atr_period] = np.mean(tr[1:self.atr_period + 1])
            for i in range(self.atr_period + 1, n):
                atr[i] = (atr[i - 1] * (self.atr_period - 1) + tr[i]) / self.atr_period

        df[self._upper_col] = filt + self.atr_mult * atr
        df[self._lower_col] = filt - self.atr_mult * atr
        return df

    def get_baseline_value(self, df: pd.DataFrame, index: int) -> float:
        return df[self._center_col].iloc[index]

    def get_signal(self, df: pd.DataFrame, index: int) -> Signal:
        if index < 1:
            return Signal.NEUTRAL
        close_now = df['close'].iloc[index]
        close_prev = df['close'].iloc[index - 1]
        upper_now = df[self._upper_col].iloc[index]
        upper_prev = df[self._upper_col].iloc[index - 1]
        lower_now = df[self._lower_col].iloc[index]
        lower_prev = df[self._lower_col].iloc[index - 1]

        if pd.isna(upper_now) or pd.isna(lower_now) or pd.isna(upper_prev) or pd.isna(lower_prev):
            return Signal.NEUTRAL

        # Price crosses above upper band = LONG
        if close_prev <= upper_prev and close_now > upper_now:
            return Signal.LONG
        # Price crosses below lower band = SHORT
        elif close_prev >= lower_prev and close_now < lower_now:
            return Signal.SHORT
        return Signal.NEUTRAL


class KijunCloudFilter(BaselineIndicator):
    """
    Kijun-Sen as baseline with Cloud filter.
    Signal: Price crosses Kijun (like standard KijunSen), but only if price
    is on the correct side of the Cloud (above cloud for LONG, below for SHORT).
    Baseline value = Kijun-Sen.
    """

    def __init__(self, tenkan_period: int = 9, kijun_period: int = 26, senkou_b_period: int = 52):
        super().__init__("Kijun-Cloud", tenkan_period=tenkan_period,
                         kijun_period=kijun_period, senkou_b_period=senkou_b_period)
        self.tenkan_period = tenkan_period
        self.kijun_period = kijun_period
        self.senkou_b_period = senkou_b_period
        self._kijun_col = "kcf_kijun"
        self._cloud_top_col = "kcf_top"
        self._cloud_bot_col = "kcf_bot"

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        high_k = df['high'].rolling(window=self.kijun_period).max()
        low_k = df['low'].rolling(window=self.kijun_period).min()
        df[self._kijun_col] = (high_k + low_k) / 2

        high_t = df['high'].rolling(window=self.tenkan_period).max()
        low_t = df['low'].rolling(window=self.tenkan_period).min()
        tenkan = (high_t + low_t) / 2

        span_a = (tenkan + df[self._kijun_col]) / 2

        high_b = df['high'].rolling(window=self.senkou_b_period).max()
        low_b = df['low'].rolling(window=self.senkou_b_period).min()
        span_b = (high_b + low_b) / 2

        df[self._cloud_top_col] = pd.concat([span_a, span_b], axis=1).max(axis=1)
        df[self._cloud_bot_col] = pd.concat([span_a, span_b], axis=1).min(axis=1)
        return df

    def get_baseline_value(self, df: pd.DataFrame, index: int) -> float:
        return df[self._kijun_col].iloc[index]

    def get_signal(self, df: pd.DataFrame, index: int) -> Signal:
        if index < 1:
            return Signal.NEUTRAL
        close_now = df['close'].iloc[index]
        close_prev = df['close'].iloc[index - 1]
        kijun_now = df[self._kijun_col].iloc[index]
        kijun_prev = df[self._kijun_col].iloc[index - 1]
        cloud_top = df[self._cloud_top_col].iloc[index]
        cloud_bot = df[self._cloud_bot_col].iloc[index]

        if pd.isna(kijun_now) or pd.isna(cloud_top) or pd.isna(cloud_bot):
            return Signal.NEUTRAL

        # Cross above Kijun + price above cloud
        if close_prev <= kijun_prev and close_now > kijun_now:
            if close_now > cloud_top:
                return Signal.LONG
        # Cross below Kijun + price below cloud
        elif close_prev >= kijun_prev and close_now < kijun_now:
            if close_now < cloud_bot:
                return Signal.SHORT
        return Signal.NEUTRAL


# Registry of all baseline indicators
BASELINES = {
    "kijun_sen": KijunSen,
    "mcginley": McGinleyDynamic,
    "ema": EMA,
    "sma": SMA,
    "alma": ALMA,
    "kama": KAMA,
    "hma": HMA,
    "tenkan_sen": TenkanSen,
    "tk_cross": TenkanKijunCross,
    "kumo_breakout": KumoBreakout,
    "kumo_chikou": KumoChikouBreakout,
    "kijun_cloud": KijunCloudFilter,
    "ehlers_ss": EhlersSuperSmoother,
    "ehlers_ss_bands": EhlersSuperSmootherBands,
}
