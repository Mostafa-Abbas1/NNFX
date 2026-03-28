"""
ICHIMOKU STRATEGIE - TEST MIT VERSCHIEDENEN TP/SL EINSTELLUNGEN
================================================================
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


EXCLUDED_PAIRS = [
    'USDJPY', 'USDCAD', 'GBPUSD', 'EURCAD', 'AUDCAD',
    'EURUSD', 'GBPCAD', 'CHFJPY', 'EURGBP'
]

RISK_PER_TRADE = 0.015
SL_ATR = 1.5
MAX_BASELINE_DISTANCE_ATR = 1.0

# Indicator Parameters
KIJUN_PERIOD = 21
TENKAN_PERIOD = 9
SENKOU_B_PERIOD = 52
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


def calculate_ichimoku(df: pd.DataFrame) -> pd.DataFrame:
    high = df['high']
    low = df['low']

    kijun_high = high.rolling(window=KIJUN_PERIOD).max()
    kijun_low = low.rolling(window=KIJUN_PERIOD).min()
    df['kijun'] = (kijun_high + kijun_low) / 2

    tenkan_high = high.rolling(window=TENKAN_PERIOD).max()
    tenkan_low = low.rolling(window=TENKAN_PERIOD).min()
    df['tenkan'] = (tenkan_high + tenkan_low) / 2

    df['senkou_a'] = (df['tenkan'] + df['kijun']) / 2

    senkou_b_high = high.rolling(window=SENKOU_B_PERIOD).max()
    senkou_b_low = low.rolling(window=SENKOU_B_PERIOD).min()
    df['senkou_b'] = (senkou_b_high + senkou_b_low) / 2

    df['cloud_green'] = df['senkou_a'] > df['senkou_b']

    return df


def calculate_absolute_strength_histogram(df: pd.DataFrame, length: int = 6) -> pd.DataFrame:
    close = df['close']
    high = df['high']
    low = df['low']

    bulls = close - low
    bears = high - close

    bulls_smooth = bulls.ewm(span=length, adjust=False).mean()
    bears_smooth = bears.ewm(span=length, adjust=False).mean()

    df['ash_histogram'] = bulls_smooth - bears_smooth
    df['ash_bullish'] = df['ash_histogram'] > 0
    df['ash_bearish'] = df['ash_histogram'] < 0

    return df


def calculate_chaikin_volatility(df: pd.DataFrame, ema_period: int = 10, roc_period: int = 10) -> pd.DataFrame:
    hl_range = df['high'] - df['low']
    ema_range = hl_range.ewm(span=ema_period, adjust=False).mean()
    df['chaikin_volatility'] = ((ema_range - ema_range.shift(roc_period)) / ema_range.shift(roc_period)) * 100
    df['chaikin_above_zero'] = df['chaikin_volatility'] > 0
    return df


def check_entry_conditions(df: pd.DataFrame, idx: int) -> Signal:
    close = df['close'].iloc[idx]
    kijun = df['kijun'].iloc[idx]
    senkou_a = df['senkou_a'].iloc[idx]
    senkou_b = df['senkou_b'].iloc[idx]
    cloud_green = df['cloud_green'].iloc[idx]
    ash_bullish = df['ash_bullish'].iloc[idx]
    ash_bearish = df['ash_bearish'].iloc[idx]
    chaikin_above = df['chaikin_above_zero'].iloc[idx]
    atr = df['atr'].iloc[idx]

    if pd.isna(kijun) or pd.isna(senkou_a) or pd.isna(senkou_b) or pd.isna(atr) or atr <= 0:
        return Signal.NEUTRAL

    distance = abs(close - kijun)
    if distance > MAX_BASELINE_DISTANCE_ATR * atr:
        return Signal.NEUTRAL

    cloud_top = max(senkou_a, senkou_b)
    cloud_bottom = min(senkou_a, senkou_b)

    # LONG
    long_c1 = ash_bullish or (close > kijun)
    cloud_below_price = cloud_top < close
    cloud_below_kijun = cloud_top < kijun
    long_c2 = cloud_green and cloud_below_price and cloud_below_kijun
    long_c3 = chaikin_above

    if long_c1 and long_c2 and long_c3:
        return Signal.LONG

    # SHORT
    short_c1 = ash_bearish or (close < kijun)
    cloud_above_price = cloud_bottom > close
    cloud_above_kijun = cloud_bottom > kijun
    short_c2 = (not cloud_green) and cloud_above_price and cloud_above_kijun
    short_c3 = chaikin_above

    if short_c1 and short_c2 and short_c3:
        return Signal.SHORT

    return Signal.NEUTRAL


def run_backtest(prepared_data: dict, partial_tp_atr: float, trailing_atr: float) -> tuple:
    """Run backtest with specified TP/SL settings"""

    initial_capital = config.INITIAL_CAPITAL
    partial_close_pct = 0.5

    trades: List[Trade] = []
    equity_curve = []
    capital = initial_capital

    all_dates = sorted(set().union(*[set(df.index.tolist()) for df in prepared_data.values()]))
    open_trades: Dict[str, Trade] = {}

    for date in all_dates:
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
                    if low <= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, "stop_loss")
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue

                    tp_level = trade.entry_price + (trade.atr_at_entry * partial_tp_atr)
                    if high >= tp_level:
                        sl_dist = abs(trade.entry_price - trade.initial_sl)
                        profit_dist = tp_level - trade.entry_price
                        r_mult = profit_dist / sl_dist if sl_dist > 0 else 0
                        trade.partial_pnl_percent = (RISK_PER_TRADE * r_mult) * partial_close_pct
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL

                        new_trailing_sl = close - (current_atr * trailing_atr)
                        if new_trailing_sl > trade.current_sl:
                            trade.current_sl = new_trailing_sl

                else:
                    if high >= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, "stop_loss")
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue

                    tp_level = trade.entry_price - (trade.atr_at_entry * partial_tp_atr)
                    if low <= tp_level:
                        sl_dist = abs(trade.entry_price - trade.initial_sl)
                        profit_dist = trade.entry_price - tp_level
                        r_mult = profit_dist / sl_dist if sl_dist > 0 else 0
                        trade.partial_pnl_percent = (RISK_PER_TRADE * r_mult) * partial_close_pct
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL

                        new_trailing_sl = close + (current_atr * trailing_atr)
                        if new_trailing_sl < trade.current_sl:
                            trade.current_sl = new_trailing_sl

            elif trade.state == TradeState.PARTIAL:
                if trade.direction == Signal.LONG:
                    if low <= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, "trailing_stop", partial_close_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue

                    new_trailing_sl = close - (current_atr * trailing_atr)
                    if new_trailing_sl > trade.current_sl:
                        trade.current_sl = new_trailing_sl

                else:
                    if high >= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, "trailing_stop", partial_close_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue

                    new_trailing_sl = close + (current_atr * trailing_atr)
                    if new_trailing_sl < trade.current_sl:
                        trade.current_sl = new_trailing_sl

        for pair, df in prepared_data.items():
            if pair in open_trades:
                continue
            if date not in df.index:
                continue

            idx = df.index.get_loc(date)
            if idx < SENKOU_B_PERIOD + CHAIKIN_ROC_PERIOD:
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
        'pnl': t.total_pnl_percent * 100,
        'r': t.r_multiple,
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

    return {
        'trades': total,
        'win_rate': win_rate,
        'return': ret,
        'cagr': cagr,
        'max_dd': max_dd,
        'median_dd': median_dd,
        'profit_factor': pf,
        'avg_r': trades_df['r'].mean(),
    }


def main():
    print("\n" + "=" * 90)
    print("  ICHIMOKU STRATEGIE - TEST MIT VERSCHIEDENEN TP/SL EINSTELLUNGEN")
    print("=" * 90)

    print("\n  Lade Daten...")
    pairs_data = load_all_pairs('data')

    fx_pairs = {k: v for k, v in pairs_data.items()
                if k not in ['BTCUSD', 'ETHUSD', 'BRENTCMDUSD']
                and k not in EXCLUDED_PAIRS}

    for pair in fx_pairs:
        fx_pairs[pair] = filter_date_range(fx_pairs[pair], '2010-01-01', '2025-12-31')

    print(f"  {len(fx_pairs)} Paare geladen")

    # Prepare data once
    print("  Bereite Indikatoren vor...")
    prepared_data = {}
    for pair, df in fx_pairs.items():
        df = df.copy()
        df['atr'] = calculate_atr(df, config.ATR_PERIOD)
        df = calculate_ichimoku(df)
        df = calculate_absolute_strength_histogram(df, ASH_LENGTH)
        df = calculate_chaikin_volatility(df, CHAIKIN_PERIOD, CHAIKIN_ROC_PERIOD)
        prepared_data[pair] = df

    # Test configurations
    configs = [
        {'name': 'Original (P:1, T:1.5)', 'partial': 1.0, 'trail': 1.5},
        {'name': 'Standard (P:2, T:2)', 'partial': 2.0, 'trail': 2.0},
        {'name': 'Var (P:1.5, T:1.5)', 'partial': 1.5, 'trail': 1.5},
        {'name': 'Var (P:1.5, T:2)', 'partial': 1.5, 'trail': 2.0},
        {'name': 'Var (P:2, T:2.5)', 'partial': 2.0, 'trail': 2.5},
        {'name': 'Var (P:2.5, T:2.5)', 'partial': 2.5, 'trail': 2.5},
    ]

    print("\n  Teste verschiedene Konfigurationen...")
    results = []

    for cfg in configs:
        print(f"    -> {cfg['name']}...", end=" ")

        trades, equity, capital = run_backtest(
            prepared_data,
            partial_tp_atr=cfg['partial'],
            trailing_atr=cfg['trail']
        )

        stats = calculate_stats(trades, equity, config.INITIAL_CAPITAL)

        if stats:
            results.append({'config': cfg, 'stats': stats})
            print(f"Return: {stats['return']:,.0f}%, DD: {stats['max_dd']:.1f}%")
        else:
            print("Keine Trades")

    # Results
    print("\n" + "=" * 90)
    print("  ERGEBNISSE")
    print("=" * 90)

    print(f"\n  {'Konfiguration':<25} {'Trades':>7} {'Win%':>7} {'Return':>12} {'CAGR':>7} {'MaxDD':>8} {'PF':>6}")
    print(f"  {'-'*25} {'-'*7} {'-'*7} {'-'*12} {'-'*7} {'-'*8} {'-'*6}")

    for r in results:
        c = r['config']
        s = r['stats']
        print(f"  {c['name']:<25} {s['trades']:>7} {s['win_rate']:>6.1f}% {s['return']:>11,.0f}% {s['cagr']:>6.1f}% {s['max_dd']:>7.1f}% {s['profit_factor']:>6.2f}")

    # Find best
    best_return = max(results, key=lambda x: x['stats']['return'])
    best_dd = max(results, key=lambda x: x['stats']['max_dd'])

    print("\n" + "-" * 90)
    print(f"  Bester Return: {best_return['config']['name']}")
    print(f"                 Return: {best_return['stats']['return']:,.0f}%, DD: {best_return['stats']['max_dd']:.1f}%")

    print(f"\n  Bester Max DD: {best_dd['config']['name']}")
    print(f"                 Return: {best_dd['stats']['return']:,.0f}%, DD: {best_dd['stats']['max_dd']:.1f}%")

    # Compare best to standard NNFX strategy
    print("\n" + "=" * 90)
    print("  VERGLEICH ZU STANDARD NNFX STRATEGIE")
    print("=" * 90)

    std_return = 15336
    std_cagr = 37.0
    std_max_dd = -57.4

    best = best_return['stats']
    print(f"\n  {'Metrik':<20} {'Standard NNFX':>15} {'Beste Ichimoku':>15} {'Differenz':>15}")
    print(f"  {'-'*20} {'-'*15} {'-'*15} {'-'*15}")
    print(f"  {'Return %':<20} {std_return:>14,.0f}% {best['return']:>14,.0f}% {best['return']-std_return:>+14,.0f}%")
    print(f"  {'CAGR %':<20} {std_cagr:>14.1f}% {best['cagr']:>14.1f}% {best['cagr']-std_cagr:>+14.1f}%")
    print(f"  {'Max DD %':<20} {std_max_dd:>14.1f}% {best['max_dd']:>14.1f}% {best['max_dd']-std_max_dd:>+14.1f}%")

    print("\n" + "=" * 90)


if __name__ == "__main__":
    main()
