"""
Volume/Volatility Indicators for NNFX Algorithm
"""

import pandas as pd
import numpy as np
from .base import VolumeIndicator, Signal, calculate_atr, calculate_ema


class WAE(VolumeIndicator):
    """
    Waddah Attar Explosion
    Measures volatility explosion using MACD and Bollinger Bands
    """

    def __init__(self, fast: int = 20, slow: int = 40, bb_period: int = 20, bb_mult: float = 2.0, sensitivity: int = 150):
        super().__init__("WAE", fast=fast, slow=slow, bb_period=bb_period, bb_mult=bb_mult, sensitivity=sensitivity)
        self.fast = fast
        self.slow = slow
        self.bb_period = bb_period
        self.bb_mult = bb_mult
        self.sensitivity = sensitivity

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        close = df['close']

        # MACD calculation
        ema_fast = calculate_ema(close, self.fast)
        ema_slow = calculate_ema(close, self.slow)
        macd = ema_fast - ema_slow
        macd_prev = macd.shift(1)

        # Trend direction
        df['wae_trend'] = np.where(macd > macd_prev, 1, -1)

        # Explosion line (MACD histogram * sensitivity)
        df['wae_explosion'] = abs(macd - macd_prev) * self.sensitivity

        # Dead zone (Bollinger Band width)
        sma = close.rolling(window=self.bb_period).mean()
        std = close.rolling(window=self.bb_period).std()
        bb_upper = sma + self.bb_mult * std
        bb_lower = sma - self.bb_mult * std
        df['wae_dead_zone'] = bb_upper - bb_lower

        return df

    def get_signal(self, df: pd.DataFrame, index: int) -> Signal:
        """WAE signal based on trend direction"""
        trend = df['wae_trend'].iloc[index]

        if pd.isna(trend):
            return Signal.NEUTRAL

        return Signal.LONG if trend > 0 else Signal.SHORT

    def has_volume(self, df: pd.DataFrame, index: int) -> bool:
        """Check if explosion line is above dead zone"""
        explosion = df['wae_explosion'].iloc[index]
        dead_zone = df['wae_dead_zone'].iloc[index]

        if pd.isna(explosion) or pd.isna(dead_zone):
            return False

        return explosion > dead_zone


class TDFI(VolumeIndicator):
    """
    Trend Direction Force Index
    Measures buying/selling pressure
    """

    def __init__(self, period: int = 13, threshold: float = 0.05):
        super().__init__("TDFI", period=period, threshold=threshold)
        self.period = period
        self.threshold = threshold

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        close = df['close']

        # MMA (Modified Moving Average)
        mma = close.ewm(span=self.period, adjust=False).mean()
        mma_diff = mma.diff()

        # Smooth the difference
        smoothed = mma_diff.ewm(span=self.period, adjust=False).mean()

        # Normalize
        abs_sum = abs(mma_diff).rolling(window=self.period).sum()
        df['tdfi'] = smoothed / (abs_sum / self.period + 1e-10)

        return df

    def get_signal(self, df: pd.DataFrame, index: int) -> Signal:
        tdfi = df['tdfi'].iloc[index]

        if pd.isna(tdfi):
            return Signal.NEUTRAL

        if tdfi > self.threshold:
            return Signal.LONG
        elif tdfi < -self.threshold:
            return Signal.SHORT

        return Signal.NEUTRAL

    def has_volume(self, df: pd.DataFrame, index: int) -> bool:
        tdfi = df['tdfi'].iloc[index]

        if pd.isna(tdfi):
            return False

        return abs(tdfi) > self.threshold


class NormalizedVolume(VolumeIndicator):
    """
    Simple Normalized Volume
    Compares current volume to average
    """

    def __init__(self, period: int = 20, threshold: float = 1.5):
        super().__init__("NormVolume", period=period, threshold=threshold)
        self.period = period
        self.threshold = threshold

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        if 'volume' not in df.columns or df['volume'].sum() == 0:
            # Use ATR as proxy if no volume data
            df['norm_volume'] = calculate_atr(df, self.period) / calculate_atr(df, self.period).rolling(self.period).mean()
        else:
            avg_vol = df['volume'].rolling(window=self.period).mean()
            df['norm_volume'] = df['volume'] / avg_vol

        return df

    def get_signal(self, df: pd.DataFrame, index: int) -> Signal:
        # Volume doesn't give direction, only confirmation
        return Signal.NEUTRAL

    def has_volume(self, df: pd.DataFrame, index: int) -> bool:
        norm_vol = df['norm_volume'].iloc[index]

        if pd.isna(norm_vol):
            return True  # Default to true if no data

        return norm_vol >= self.threshold


class ATRVolatility(VolumeIndicator):
    """
    ATR-based volatility check
    Ensures sufficient volatility for trading
    """

    def __init__(self, period: int = 14, threshold_mult: float = 0.5):
        super().__init__("ATRVol", period=period, threshold_mult=threshold_mult)
        self.period = period
        self.threshold_mult = threshold_mult

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        df['atr'] = calculate_atr(df, self.period)
        df['atr_avg'] = df['atr'].rolling(window=self.period * 2).mean()
        return df

    def get_signal(self, df: pd.DataFrame, index: int) -> Signal:
        return Signal.NEUTRAL

    def has_volume(self, df: pd.DataFrame, index: int) -> bool:
        atr = df['atr'].iloc[index]
        atr_avg = df['atr_avg'].iloc[index]

        if pd.isna(atr) or pd.isna(atr_avg):
            return True

        return atr >= atr_avg * self.threshold_mult


# Registry of all volume indicators
VOLUME_INDICATORS = {
    "wae": WAE,
    "tdfi": TDFI,
    "norm_volume": NormalizedVolume,
    "atr_volatility": ATRVolatility,
}
