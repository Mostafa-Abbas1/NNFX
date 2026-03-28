"""
NEUE STRATEGIE: Ichimoku + Absolute Strength + Chaikin Volatility
==================================================================

Entry Regeln LONG:
1. ENTWEDER: Absolute Strength Histogram grün/blau ODER Close > Kijun
2. UND: Ichimoku Cloud ist grün UND unter dem Preis UND unter dem Baseline (Kijun)
3. UND: Chaikin Volatility > 0
4. UND: Distanz Close zu Kijun <= 1x ATR

Entry Regeln SHORT: Umgekehrt

Risk Management:
- SL: 1.5x ATR
- Partial TP: 1x ATR (50% Position)
- Nach Partial: SL auf Breakeven
- Trailing SL: 1.5 ATR Distanz (basiert auf Close, bewegt sich nur in Gewinnrichtung)
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from dataclasses import dataclass
from enum import Enum

from data.loader import load_all_pairs, filter_date_range
from indicators.base import calculate_atr
import config


# Excluded pairs (same as standard strategy)
EXCLUDED_PAIRS = [
    'USDJPY', 'USDCAD', 'GBPUSD', 'EURCAD', 'AUDCAD',
    'EURUSD', 'GBPCAD', 'CHFJPY', 'EURGBP'
]

# Strategy Parameters - will be set per test
RISK_PER_TRADE = 0.015  # 1.5%
SL_ATR = 1.5
# These will be varied in testing:
# PARTIAL_TP_ATR = 1.0 or 2.0
# TRAILING_ATR = 1.5 or 2.0
MAX_BASELINE_DISTANCE_ATR = 1.0

# Indicator Parameters
KIJUN_PERIOD = 21
TENKAN_PERIOD = 9
SENKOU_B_PERIOD = 52
CLOUD_DISPLACEMENT = 26
ASH_LENGTH = 6
CHAIKIN_PERIOD = 10
CHAIKIN_ROC_PERIOD = 10


class Signal(Enum):
    LONG = 1
    SHORT = -1
    NEUTRAL = 0


class TradeState(Enum):
    OPEN = 1
    PARTIAL = 2
    CLOSED = 3


@dataclass
class Trade:
    pair: str
    entry_date: pd.Timestamp
    entry_price: float
    direction: Signal
    initial_sl: float
    atr_at_entry: float
    state: TradeState = TradeState.OPEN
    current_sl: float = 0.0
    exit_date: Optional[pd.Timestamp] = None
    exit_price: Optional[float] = None
    exit_reason: Optional[str] = None
    partial_pnl_percent: float = 0.0
    total_pnl_percent: float = 0.0
    r_multiple: float = 0.0
    holding_days: int = 0

    def __post_init__(self):
        self.current_sl = self.initial_sl


# ============================================================================
# INDICATOR IMPLEMENTATIONS
# ============================================================================

def calculate_ichimoku(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate Ichimoku components:
    - Kijun-sen (Base Line): (Highest High + Lowest Low) / 2 over KIJUN_PERIOD
    - Tenkan-sen (Conversion Line): (Highest High + Lowest Low) / 2 over TENKAN_PERIOD
    - Senkou Span A: (Tenkan + Kijun) / 2
    - Senkou Span B: (Highest High + Lowest Low) / 2 over SENKOU_B_PERIOD
    """
    high = df['high']
    low = df['low']

    # Kijun-sen (Base Line) - Period 21
    kijun_high = high.rolling(window=KIJUN_PERIOD).max()
    kijun_low = low.rolling(window=KIJUN_PERIOD).min()
    df['kijun'] = (kijun_high + kijun_low) / 2

    # Tenkan-sen (Conversion Line) - Period 9
    tenkan_high = high.rolling(window=TENKAN_PERIOD).max()
    tenkan_low = low.rolling(window=TENKAN_PERIOD).min()
    df['tenkan'] = (tenkan_high + tenkan_low) / 2

    # Senkou Span A = (Tenkan + Kijun) / 2
    df['senkou_a'] = (df['tenkan'] + df['kijun']) / 2

    # Senkou Span B = (Highest High + Lowest Low) / 2 over SENKOU_B_PERIOD
    senkou_b_high = high.rolling(window=SENKOU_B_PERIOD).max()
    senkou_b_low = low.rolling(window=SENKOU_B_PERIOD).min()
    df['senkou_b'] = (senkou_b_high + senkou_b_low) / 2

    # Cloud color: Green if Senkou A > Senkou B
    df['cloud_green'] = df['senkou_a'] > df['senkou_b']

    return df


def calculate_absolute_strength_histogram(df: pd.DataFrame, length: int = 6) -> pd.DataFrame:
    """
    Absolute Strength Histogram (ASH)
    Based on the bulls/bears power concept.

    Bulls = Close - Low (buying pressure)
    Bears = High - Close (selling pressure)

    Smoothed with EMA, then histogram = Bulls - Bears
    Green/Blue = Bullish (histogram > 0 and rising or positive)
    Red = Bearish (histogram < 0 and falling or negative)
    """
    close = df['close']
    high = df['high']
    low = df['low']

    # Bulls power: how much buyers pushed price up from low
    bulls = close - low

    # Bears power: how much sellers pushed price down from high
    bears = high - close

    # Smooth with EMA
    bulls_smooth = bulls.ewm(span=length, adjust=False).mean()
    bears_smooth = bears.ewm(span=length, adjust=False).mean()

    # Histogram value
    df['ash_histogram'] = bulls_smooth - bears_smooth

    # Signal: Green/Blue if histogram > 0, Red if histogram < 0
    df['ash_bullish'] = df['ash_histogram'] > 0
    df['ash_bearish'] = df['ash_histogram'] < 0

    return df


def calculate_chaikin_volatility(df: pd.DataFrame, ema_period: int = 10, roc_period: int = 10) -> pd.DataFrame:
    """
    Chaikin Volatility
    1. Calculate High - Low range
    2. Apply EMA to the range
    3. Calculate Rate of Change (ROC) of the EMA

    Signal: > 0 means volatility is increasing (good for trading)
    """
    # High-Low range
    hl_range = df['high'] - df['low']

    # EMA of the range
    ema_range = hl_range.ewm(span=ema_period, adjust=False).mean()

    # Rate of Change: (current - previous) / previous * 100
    df['chaikin_volatility'] = ((ema_range - ema_range.shift(roc_period)) / ema_range.shift(roc_period)) * 100

    # Signal: > 0 means increasing volatility
    df['chaikin_above_zero'] = df['chaikin_volatility'] > 0

    return df


def check_entry_conditions(df: pd.DataFrame, idx: int) -> Signal:
    """
    Check all entry conditions and return signal.

    LONG conditions:
    1. EITHER: ASH bullish (green) OR Close > Kijun
    2. AND: Cloud is green AND below price AND below Kijun
    3. AND: Chaikin Volatility > 0
    4. AND: Distance Close to Kijun <= 1x ATR

    SHORT conditions: Opposite
    """
    close = df['close'].iloc[idx]
    kijun = df['kijun'].iloc[idx]
    senkou_a = df['senkou_a'].iloc[idx]
    senkou_b = df['senkou_b'].iloc[idx]
    cloud_green = df['cloud_green'].iloc[idx]
    ash_bullish = df['ash_bullish'].iloc[idx]
    ash_bearish = df['ash_bearish'].iloc[idx]
    chaikin_above = df['chaikin_above_zero'].iloc[idx]
    atr = df['atr'].iloc[idx]

    # Check for NaN values
    if pd.isna(kijun) or pd.isna(senkou_a) or pd.isna(senkou_b) or pd.isna(atr) or atr <= 0:
        return Signal.NEUTRAL

    # Distance filter
    distance = abs(close - kijun)
    if distance > MAX_BASELINE_DISTANCE_ATR * atr:
        return Signal.NEUTRAL

    # Cloud top and bottom
    cloud_top = max(senkou_a, senkou_b)
    cloud_bottom = min(senkou_a, senkou_b)

    # ============ LONG CONDITIONS ============
    # Condition 1: EITHER ASH bullish OR Close > Kijun
    long_c1 = ash_bullish or (close > kijun)

    # Condition 2: Cloud green AND cloud below price AND cloud below Kijun
    cloud_below_price = cloud_top < close
    cloud_below_kijun = cloud_top < kijun
    long_c2 = cloud_green and cloud_below_price and cloud_below_kijun

    # Condition 3: Chaikin > 0
    long_c3 = chaikin_above

    # All conditions met for LONG
    if long_c1 and long_c2 and long_c3:
        return Signal.LONG

    # ============ SHORT CONDITIONS ============
    # Condition 1: EITHER ASH bearish OR Close < Kijun
    short_c1 = ash_bearish or (close < kijun)

    # Condition 2: Cloud red (not green) AND cloud above price AND cloud above Kijun
    cloud_above_price = cloud_bottom > close
    cloud_above_kijun = cloud_bottom > kijun
    short_c2 = (not cloud_green) and cloud_above_price and cloud_above_kijun

    # Condition 3: Chaikin > 0
    short_c3 = chaikin_above

    # All conditions met for SHORT
    if short_c1 and short_c2 and short_c3:
        return Signal.SHORT

    return Signal.NEUTRAL


# ============================================================================
# BACKTEST ENGINE
# ============================================================================

def run_backtest(pairs_data: Dict[str, pd.DataFrame]) -> tuple:
    """Run backtest with the new strategy"""

    initial_capital = config.INITIAL_CAPITAL
    partial_close_pct = 0.5

    # Prepare data with indicators
    prepared_data = {}
    for pair, df in pairs_data.items():
        df = df.copy()
        df['atr'] = calculate_atr(df, config.ATR_PERIOD)
        df = calculate_ichimoku(df)
        df = calculate_absolute_strength_histogram(df, ASH_LENGTH)
        df = calculate_chaikin_volatility(df, CHAIKIN_PERIOD, CHAIKIN_ROC_PERIOD)
        prepared_data[pair] = df

    trades: List[Trade] = []
    equity_curve = []
    capital = initial_capital

    all_dates = sorted(set().union(*[set(df.index.tolist()) for df in prepared_data.values()]))
    open_trades: Dict[str, Trade] = {}

    for date in all_dates:
        # Process open trades
        for pair in list(open_trades.keys()):
            if pair not in prepared_data:
                continue
            df = prepared_data[pair]
            if date not in df.index:
                continue

            idx = df.index.get_loc(date)
            trade = open_trades[pair]
            high = df['high'].iloc[idx]
            low = df['low'].iloc[idx]
            close = df['close'].iloc[idx]
            current_atr = df['atr'].iloc[idx] if not pd.isna(df['atr'].iloc[idx]) else trade.atr_at_entry

            if trade.state == TradeState.OPEN:
                if trade.direction == Signal.LONG:
                    # Check SL
                    if low <= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, "stop_loss")
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue

                    # Check Partial TP
                    tp_level = trade.entry_price + (trade.atr_at_entry * PARTIAL_TP_ATR)
                    if high >= tp_level:
                        sl_dist = abs(trade.entry_price - trade.initial_sl)
                        profit_dist = tp_level - trade.entry_price
                        r_mult = profit_dist / sl_dist if sl_dist > 0 else 0
                        trade.partial_pnl_percent = (RISK_PER_TRADE * r_mult) * partial_close_pct
                        trade.current_sl = trade.entry_price  # Breakeven
                        trade.state = TradeState.PARTIAL

                        # Start trailing
                        new_trailing_sl = close - (current_atr * TRAILING_ATR)
                        if new_trailing_sl > trade.current_sl:
                            trade.current_sl = new_trailing_sl

                else:  # SHORT
                    # Check SL
                    if high >= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, "stop_loss")
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue

                    # Check Partial TP
                    tp_level = trade.entry_price - (trade.atr_at_entry * PARTIAL_TP_ATR)
                    if low <= tp_level:
                        sl_dist = abs(trade.entry_price - trade.initial_sl)
                        profit_dist = trade.entry_price - tp_level
                        r_mult = profit_dist / sl_dist if sl_dist > 0 else 0
                        trade.partial_pnl_percent = (RISK_PER_TRADE * r_mult) * partial_close_pct
                        trade.current_sl = trade.entry_price  # Breakeven
                        trade.state = TradeState.PARTIAL

                        # Start trailing
                        new_trailing_sl = close + (current_atr * TRAILING_ATR)
                        if new_trailing_sl < trade.current_sl:
                            trade.current_sl = new_trailing_sl

            elif trade.state == TradeState.PARTIAL:
                if trade.direction == Signal.LONG:
                    # Check trailing SL
                    if low <= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, "trailing_stop", partial_close_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue

                    # Update trailing SL (only moves up)
                    new_trailing_sl = close - (current_atr * TRAILING_ATR)
                    if new_trailing_sl > trade.current_sl:
                        trade.current_sl = new_trailing_sl

                else:  # SHORT
                    # Check trailing SL
                    if high >= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, "trailing_stop", partial_close_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue

                    # Update trailing SL (only moves down)
                    new_trailing_sl = close + (current_atr * TRAILING_ATR)
                    if new_trailing_sl < trade.current_sl:
                        trade.current_sl = new_trailing_sl

        # Check for new signals
        for pair, df in prepared_data.items():
            if pair in open_trades:
                continue
            if date not in df.index:
                continue

            idx = df.index.get_loc(date)
            if idx < SENKOU_B_PERIOD + CHAIKIN_ROC_PERIOD:  # Need enough data
                continue

            signal = check_entry_conditions(df, idx)
            if signal == Signal.NEUTRAL:
                continue

            close_price = df['close'].iloc[idx]
            atr = df['atr'].iloc[idx]
            if pd.isna(atr) or atr <= 0:
                continue

            if signal == Signal.LONG:
                sl = close_price - (atr * SL_ATR)
            else:
                sl = close_price + (atr * SL_ATR)

            open_trades[pair] = Trade(
                pair=pair,
                entry_date=date,
                entry_price=close_price,
                direction=signal,
                initial_sl=sl,
                atr_at_entry=atr
            )

        equity_curve.append({'date': date, 'equity': capital})

    # Close remaining trades
    for pair, trade in open_trades.items():
        df = prepared_data[pair]
        final_price = df['close'].iloc[-1]
        final_date = df.index[-1]
        if trade.state == TradeState.OPEN:
            _close_trade(trade, final_date, final_price, "end_of_data")
        else:
            _close_remaining(trade, final_date, final_price, "end_of_data", 0.5)
        capital += capital * trade.total_pnl_percent
        trades.append(trade)

    return trades, equity_curve, capital


def _close_trade(trade, date, price, reason):
    trade.exit_date = date
    trade.exit_price = price
    trade.exit_reason = reason
    trade.state = TradeState.CLOSED
    sl_dist = abs(trade.entry_price - trade.initial_sl)
    price_dist = (price - trade.entry_price) if trade.direction == Signal.LONG else (trade.entry_price - price)
    r_mult = price_dist / sl_dist if sl_dist > 0 else 0
    trade.r_multiple = r_mult
    trade.total_pnl_percent = RISK_PER_TRADE * r_mult
    trade.holding_days = (date - trade.entry_date).days


def _close_remaining(trade, date, price, reason, partial_pct):
    trade.exit_date = date
    trade.exit_price = price
    trade.exit_reason = reason
    trade.state = TradeState.CLOSED
    sl_dist = abs(trade.entry_price - trade.initial_sl)
    price_dist = (price - trade.entry_price) if trade.direction == Signal.LONG else (trade.entry_price - price)
    r_mult = price_dist / sl_dist if sl_dist > 0 else 0
    trade.r_multiple = r_mult
    remaining_risk = RISK_PER_TRADE * (1 - partial_pct)
    remaining_pnl = remaining_risk * r_mult
    trade.total_pnl_percent = trade.partial_pnl_percent + remaining_pnl
    trade.holding_days = (date - trade.entry_date).days


def calculate_stats(trades, equity_curve, initial_capital):
    if len(trades) == 0:
        return None

    trades_df = pd.DataFrame([{
        'pair': t.pair,
        'direction': t.direction.name,
        'pnl': t.total_pnl_percent * 100,
        'r': t.r_multiple,
        'exit_reason': t.exit_reason,
        'holding_days': t.holding_days
    } for t in trades])

    total = len(trades_df)
    wins = len(trades_df[trades_df['pnl'] > 0])
    win_rate = wins / total * 100

    equity_df = pd.DataFrame(equity_curve)
    final = equity_df['equity'].iloc[-1]
    ret = (final - initial_capital) / initial_capital * 100

    equity_df['peak'] = equity_df['equity'].cummax()
    equity_df['dd'] = (equity_df['equity'] - equity_df['peak']) / equity_df['peak'] * 100
    max_dd = equity_df['dd'].min()

    neg_dds = equity_df['dd'][equity_df['dd'] < 0]
    median_dd = neg_dds.median() if len(neg_dds) > 0 else 0

    years = (equity_df['date'].iloc[-1] - equity_df['date'].iloc[0]).days / 365.25
    cagr = ((final / initial_capital) ** (1 / years) - 1) * 100 if years > 0 else 0

    gross_profit = trades_df[trades_df['pnl'] > 0]['pnl'].sum()
    gross_loss = abs(trades_df[trades_df['pnl'] < 0]['pnl'].sum())
    pf = gross_profit / gross_loss if gross_loss > 0 else float('inf')

    avg_win = trades_df[trades_df['pnl'] > 0]['pnl'].mean() if wins > 0 else 0
    avg_loss = trades_df[trades_df['pnl'] < 0]['pnl'].mean() if (total - wins) > 0 else 0

    return {
        'trades': total,
        'wins': wins,
        'losses': total - wins,
        'win_rate': win_rate,
        'avg_win': avg_win,
        'avg_loss': avg_loss,
        'return': ret,
        'cagr': cagr,
        'max_dd': max_dd,
        'median_dd': median_dd,
        'profit_factor': pf,
        'avg_r': trades_df['r'].mean(),
        'avg_holding': trades_df['holding_days'].mean(),
        'final_equity': final
    }


def main():
    print("\n" + "=" * 80)
    print("  NEUE STRATEGIE: Ichimoku + Absolute Strength + Chaikin Volatility")
    print("=" * 80)

    print("\n  KONFIGURATION:")
    print("  " + "-" * 60)
    print(f"  Baseline:         Ichimoku Kijun-sen (Period: {KIJUN_PERIOD})")
    print(f"  C1:               Absolute Strength Histogram (Length: {ASH_LENGTH})")
    print(f"  Volatility:       Chaikin Volatility (EMA: {CHAIKIN_PERIOD}, ROC: {CHAIKIN_ROC_PERIOD})")
    print(f"  Cloud:            Ichimoku Cloud (Tenkan: {TENKAN_PERIOD}, Senkou B: {SENKOU_B_PERIOD})")
    print()
    print(f"  Max Baseline-Distanz: {MAX_BASELINE_DISTANCE_ATR} ATR")
    print(f"  SL:               {SL_ATR} ATR")
    print(f"  Partial TP:       {PARTIAL_TP_ATR} ATR")
    print(f"  Trailing SL:      {TRAILING_ATR} ATR")
    print(f"  Risk per Trade:   {RISK_PER_TRADE*100:.1f}%")

    print("\n  ENTRY REGELN (LONG):")
    print("  1. ENTWEDER: ASH gruen ODER Close > Kijun")
    print("  2. UND: Cloud gruen UND unter Preis UND unter Kijun")
    print("  3. UND: Chaikin Volatility > 0")
    print("  4. UND: Distanz <= 1 ATR")

    # Load data
    print("\n" + "-" * 80)
    print("  BACKTEST")
    print("-" * 80)

    print("\n  Lade Daten...")
    pairs_data = load_all_pairs('data')

    fx_pairs = {k: v for k, v in pairs_data.items()
                if k not in ['BTCUSD', 'ETHUSD', 'BRENTCMDUSD']
                and k not in EXCLUDED_PAIRS}

    for pair in fx_pairs:
        fx_pairs[pair] = filter_date_range(fx_pairs[pair], '2010-01-01', '2025-12-31')

    print(f"  {len(fx_pairs)} Paare geladen")

    # Run backtest
    print("  Fuehre Backtest durch...")
    trades, equity_curve, final_capital = run_backtest(fx_pairs)

    stats = calculate_stats(trades, equity_curve, config.INITIAL_CAPITAL)

    if stats is None:
        print("  Keine Trades generiert!")
        return

    # Results
    print("\n" + "-" * 80)
    print("  ERGEBNISSE")
    print("-" * 80)

    print(f"\n  PERFORMANCE:")
    print(f"    Startkapital:         ${config.INITIAL_CAPITAL:,.0f}")
    print(f"    Endkapital:           ${stats['final_equity']:,.0f}")
    print(f"    Total Return:         {stats['return']:,.1f}%")
    print(f"    CAGR:                 {stats['cagr']:.1f}%")
    print(f"    Max Drawdown:         {stats['max_dd']:.1f}%")
    print(f"    Median Drawdown:      {stats['median_dd']:.1f}%")
    print(f"    Profit Factor:        {stats['profit_factor']:.2f}")

    print(f"\n  TRADES:")
    print(f"    Total Trades:         {stats['trades']}")
    print(f"    Gewinner:             {stats['wins']} ({stats['win_rate']:.1f}%)")
    print(f"    Verlierer:            {stats['losses']}")
    print(f"    Avg Win:              {stats['avg_win']:.2f}%")
    print(f"    Avg Loss:             {stats['avg_loss']:.2f}%")
    print(f"    Avg R:                {stats['avg_r']:.2f}")
    print(f"    Avg Holding Days:     {stats['avg_holding']:.1f}")

    # Compare to standard strategy
    print("\n" + "-" * 80)
    print("  VERGLEICH ZU STANDARD STRATEGIE")
    print("-" * 80)

    # Standard strategy results (from previous test)
    std_return = 15336
    std_cagr = 37.0
    std_max_dd = -57.4
    std_trades = 4002
    std_win_rate = 47.2

    print(f"\n  {'Metrik':<25} {'Standard':>15} {'Neu':>15} {'Diff':>15}")
    print(f"  {'-'*25} {'-'*15} {'-'*15} {'-'*15}")
    print(f"  {'Return %':<25} {std_return:>14,.0f}% {stats['return']:>14,.0f}% {stats['return']-std_return:>+14,.0f}%")
    print(f"  {'CAGR %':<25} {std_cagr:>14.1f}% {stats['cagr']:>14.1f}% {stats['cagr']-std_cagr:>+14.1f}%")
    print(f"  {'Max DD %':<25} {std_max_dd:>14.1f}% {stats['max_dd']:>14.1f}% {stats['max_dd']-std_max_dd:>+14.1f}%")
    print(f"  {'Trades':<25} {std_trades:>15} {stats['trades']:>15} {stats['trades']-std_trades:>+15}")
    print(f"  {'Win Rate %':<25} {std_win_rate:>14.1f}% {stats['win_rate']:>14.1f}% {stats['win_rate']-std_win_rate:>+14.1f}%")

    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()
