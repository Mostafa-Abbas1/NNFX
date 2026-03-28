"""
BASELINE-DISTANZ-FILTER OPTIMIERUNG
===================================
Teste verschiedene Max-Distanz-Werte um den optimalen zu finden
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from dataclasses import dataclass
from enum import Enum

from data.loader import load_all_pairs, filter_date_range
from indicators.base import Signal, calculate_atr
from indicators.baselines import BASELINES
from indicators.confirmations import CONFIRMATIONS
from indicators.volume import VOLUME_INDICATORS
import config


EXCLUDED_PAIRS = [
    'USDJPY', 'USDCAD', 'GBPUSD', 'EURCAD', 'AUDCAD',
    'EURUSD', 'GBPCAD', 'CHFJPY', 'EURGBP'
]

RISK_PER_TRADE = 0.015


class TradeState(Enum):
    OPEN = 1
    PARTIAL_TODAY = 2
    PARTIAL = 3
    CLOSED = 4


@dataclass
class Trade:
    pair: str
    entry_date: pd.Timestamp
    entry_price: float
    direction: Signal
    initial_sl: float
    atr_at_entry: float
    baseline_distance_atr: float = 0.0
    state: TradeState = TradeState.OPEN
    current_sl: float = 0.0
    highest_price: float = 0.0
    lowest_price: float = float('inf')
    partial_close_date: Optional[pd.Timestamp] = None
    partial_pnl_percent: float = 0.0
    exit_date: Optional[pd.Timestamp] = None
    exit_price: Optional[float] = None
    exit_reason: Optional[str] = None
    remaining_pnl_percent: float = 0.0
    total_pnl_percent: float = 0.0
    r_multiple: float = 0.0
    holding_days: int = 0

    def __post_init__(self):
        self.current_sl = self.initial_sl
        self.highest_price = self.entry_price
        self.lowest_price = self.entry_price


def run_backtest(prepared_data: dict, baseline, c1, volume, max_distance_atr: float) -> tuple:
    """Run backtest with given max distance filter"""

    sl_atr_mult = 1.5
    partial_trigger_atr = 2.0
    trailing_atr_mult = 2.5
    partial_close_pct = 0.5
    risk_per_trade = RISK_PER_TRADE
    initial_capital = config.INITIAL_CAPITAL

    trades: List[Trade] = []
    equity_curve = []
    capital = initial_capital
    signals_total = 0
    signals_filtered = 0

    all_dates = sorted(set().union(*[set(df.index.tolist()) for df in prepared_data.values()]))
    open_trades: Dict[str, Trade] = {}

    for date in all_dates:
        for pair, trade in open_trades.items():
            if trade.state == TradeState.PARTIAL_TODAY:
                trade.state = TradeState.PARTIAL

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
                        _close_trade(trade, date, trade.current_sl, "stop_loss", risk_per_trade)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue

                    tp_level = trade.entry_price + (trade.atr_at_entry * partial_trigger_atr)
                    if high >= tp_level:
                        trade.state = TradeState.PARTIAL_TODAY
                        trade.partial_close_date = date
                        trade.highest_price = high
                        sl_dist = abs(trade.entry_price - trade.initial_sl)
                        profit_dist = tp_level - trade.entry_price
                        r_mult = profit_dist / sl_dist if sl_dist > 0 else 0
                        trade.partial_pnl_percent = (risk_per_trade * r_mult) * partial_close_pct
                        trade.current_sl = trade.entry_price
                else:
                    if high >= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, "stop_loss", risk_per_trade)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue

                    tp_level = trade.entry_price - (trade.atr_at_entry * partial_trigger_atr)
                    if low <= tp_level:
                        trade.state = TradeState.PARTIAL_TODAY
                        trade.partial_close_date = date
                        trade.lowest_price = low
                        sl_dist = abs(trade.entry_price - trade.initial_sl)
                        profit_dist = trade.entry_price - tp_level
                        r_mult = profit_dist / sl_dist if sl_dist > 0 else 0
                        trade.partial_pnl_percent = (risk_per_trade * r_mult) * partial_close_pct
                        trade.current_sl = trade.entry_price

            elif trade.state == TradeState.PARTIAL:
                if trade.direction == Signal.LONG:
                    if high > trade.highest_price:
                        trade.highest_price = high
                    new_trailing_sl = trade.highest_price - (current_atr * trailing_atr_mult)
                    if new_trailing_sl > trade.current_sl:
                        trade.current_sl = new_trailing_sl

                    if low <= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, "trailing_stop", risk_per_trade, partial_close_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue
                else:
                    if low < trade.lowest_price:
                        trade.lowest_price = low
                    new_trailing_sl = trade.lowest_price + (current_atr * trailing_atr_mult)
                    if new_trailing_sl < trade.current_sl:
                        trade.current_sl = new_trailing_sl

                    if high >= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, "trailing_stop", risk_per_trade, partial_close_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue

        for pair, df in prepared_data.items():
            if pair in open_trades:
                continue
            if date not in df.index:
                continue

            idx = df.index.get_loc(date)
            if idx < 50:
                continue

            baseline_signal = baseline.get_signal(df, idx)
            if baseline_signal == Signal.NEUTRAL:
                continue

            c1_signal = c1.get_signal(df, idx)
            if c1_signal != baseline_signal:
                continue

            if not volume.has_volume(df, idx):
                continue

            close_price = df['close'].iloc[idx]
            atr = df['atr'].iloc[idx]
            if pd.isna(atr) or atr <= 0:
                continue

            baseline_value = baseline.get_baseline_value(df, idx)
            if pd.isna(baseline_value):
                continue

            distance = abs(close_price - baseline_value)
            distance_atr = distance / atr

            signals_total += 1

            if distance_atr > max_distance_atr:
                signals_filtered += 1
                continue

            if baseline_signal == Signal.LONG:
                sl = close_price - (atr * sl_atr_mult)
            else:
                sl = close_price + (atr * sl_atr_mult)

            open_trades[pair] = Trade(
                pair=pair,
                entry_date=date,
                entry_price=close_price,
                direction=baseline_signal,
                initial_sl=sl,
                atr_at_entry=atr,
                baseline_distance_atr=distance_atr
            )

        equity_curve.append({'date': date, 'equity': capital})

    for pair, trade in open_trades.items():
        df = prepared_data[pair]
        final_price = df['close'].iloc[-1]
        final_date = df.index[-1]
        if trade.state == TradeState.OPEN:
            _close_trade(trade, final_date, final_price, "end_of_data", risk_per_trade)
        else:
            _close_remaining(trade, final_date, final_price, "end_of_data", risk_per_trade, partial_close_pct)
        capital += capital * trade.total_pnl_percent
        trades.append(trade)

    return trades, equity_curve, capital, signals_total, signals_filtered


def _close_trade(trade, date, price, reason, risk_per_trade):
    trade.exit_date = date
    trade.exit_price = price
    trade.exit_reason = reason
    trade.state = TradeState.CLOSED
    sl_dist = abs(trade.entry_price - trade.initial_sl)
    price_dist = (price - trade.entry_price) if trade.direction == Signal.LONG else (trade.entry_price - price)
    r_mult = price_dist / sl_dist if sl_dist > 0 else 0
    trade.r_multiple = r_mult
    trade.total_pnl_percent = risk_per_trade * r_mult
    trade.holding_days = (date - trade.entry_date).days


def _close_remaining(trade, date, price, reason, risk_per_trade, partial_pct):
    trade.exit_date = date
    trade.exit_price = price
    trade.exit_reason = reason
    trade.state = TradeState.CLOSED
    sl_dist = abs(trade.entry_price - trade.initial_sl)
    price_dist = (price - trade.entry_price) if trade.direction == Signal.LONG else (trade.entry_price - price)
    r_mult = price_dist / sl_dist if sl_dist > 0 else 0
    trade.r_multiple = r_mult
    remaining_risk = risk_per_trade * (1 - partial_pct)
    trade.remaining_pnl_percent = remaining_risk * r_mult
    trade.total_pnl_percent = trade.partial_pnl_percent + trade.remaining_pnl_percent
    trade.holding_days = (date - trade.entry_date).days


def calculate_stats(trades, equity_curve, initial_capital):
    if len(trades) == 0:
        return None

    trades_df = pd.DataFrame([{
        'pnl': t.total_pnl_percent * 100,
        'r': t.r_multiple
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
        'avg_r': trades_df['r'].mean()
    }


def main():
    print("\n" + "=" * 90)
    print("  BASELINE-DISTANZ-FILTER OPTIMIERUNG")
    print("=" * 90)

    # Load data
    print("\n[1/2] Lade Daten...")
    pairs_data = load_all_pairs('data')

    fx_pairs = {k: v for k, v in pairs_data.items()
                if k not in ['BTCUSD', 'ETHUSD', 'BRENTCMDUSD']
                and k not in EXCLUDED_PAIRS}

    for pair in fx_pairs:
        fx_pairs[pair] = filter_date_range(fx_pairs[pair], '2010-01-01', '2025-12-31')

    print(f"    {len(fx_pairs)} Paare geladen")

    # Prepare data
    baseline = BASELINES['alma'](period=50)
    c1 = CONFIRMATIONS['stochastic'](k_period=14, d_period=3)
    volume = VOLUME_INDICATORS['wae']()

    prepared_data = {}
    for pair, df in fx_pairs.items():
        df = df.copy()
        df['atr'] = calculate_atr(df, config.ATR_PERIOD)
        df = baseline.calculate(df)
        df = c1.calculate(df)
        df = volume.calculate(df)
        prepared_data[pair] = df

    # Test different distance thresholds
    print("\n[2/2] Teste verschiedene Distanz-Schwellenwerte...")

    # Test values from 0.25 ATR to 3.0 ATR
    test_values = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, float('inf')]

    results = []

    for max_dist in test_values:
        dist_label = f"{max_dist:.2f}" if max_dist != float('inf') else "None"
        print(f"    Testing Max Distance: {dist_label} ATR...", end=" ")

        trades, equity, capital, sig_total, sig_filtered = run_backtest(
            prepared_data, baseline, c1, volume, max_dist
        )

        stats = calculate_stats(trades, equity, config.INITIAL_CAPITAL)

        if stats:
            filter_rate = sig_filtered / sig_total * 100 if sig_total > 0 else 0
            results.append({
                'max_dist': max_dist,
                'filter_rate': filter_rate,
                **stats
            })
            print(f"Return: {stats['return']:,.0f}%, Max DD: {stats['max_dd']:.1f}%")
        else:
            print("No trades")

    # Display results
    print("\n" + "=" * 90)
    print("  ERGEBNISSE")
    print("=" * 90)

    print(f"\n  {'Max Dist':<10} {'Filter%':>8} {'Trades':>8} {'Win%':>7} {'Return%':>12} {'CAGR%':>7} {'MaxDD%':>8} {'MedDD%':>8} {'PF':>6}")
    print(f"  {'-'*10} {'-'*8} {'-'*8} {'-'*7} {'-'*12} {'-'*7} {'-'*8} {'-'*8} {'-'*6}")

    for r in results:
        dist_label = f"{r['max_dist']:.2f}" if r['max_dist'] != float('inf') else "None"
        print(f"  {dist_label:<10} {r['filter_rate']:>7.1f}% {r['trades']:>8} {r['win_rate']:>6.1f}% {r['return']:>11,.0f}% {r['cagr']:>6.1f}% {r['max_dd']:>7.1f}% {r['median_dd']:>7.1f}% {r['profit_factor']:>6.2f}")

    # Find best by different criteria
    print("\n" + "=" * 90)
    print("  BESTE KONFIGURATION")
    print("=" * 90)

    # Best by return
    best_return = max(results, key=lambda x: x['return'])
    print(f"\n  Bester Return:     Max Dist = {best_return['max_dist'] if best_return['max_dist'] != float('inf') else 'None'} ATR -> {best_return['return']:,.0f}%")

    # Best by max DD (least negative)
    best_dd = max(results, key=lambda x: x['max_dd'])
    print(f"  Bester Max DD:     Max Dist = {best_dd['max_dist'] if best_dd['max_dist'] != float('inf') else 'None'} ATR -> {best_dd['max_dd']:.1f}%")

    # Best by return/DD ratio
    for r in results:
        r['return_dd_ratio'] = abs(r['return'] / r['max_dd']) if r['max_dd'] != 0 else 0

    best_ratio = max(results, key=lambda x: x['return_dd_ratio'])
    print(f"  Bestes Return/DD:  Max Dist = {best_ratio['max_dist'] if best_ratio['max_dist'] != float('inf') else 'None'} ATR -> Ratio {best_ratio['return_dd_ratio']:.1f}")

    # Summary
    print("\n" + "=" * 90)
    print("  FAZIT")
    print("=" * 90)

    baseline_result = [r for r in results if r['max_dist'] == float('inf')][0]

    # Check if any filter improves things
    better_dd = [r for r in results if r['max_dd'] > baseline_result['max_dd'] and r['max_dist'] != float('inf')]
    better_return = [r for r in results if r['return'] > baseline_result['return'] and r['max_dist'] != float('inf')]

    if not better_dd and not better_return:
        print("\n  KEIN Distanz-Filter verbessert die Strategie.")
        print("  Empfehlung: Keinen Baseline-Distanz-Filter verwenden.")
    else:
        if better_dd:
            print(f"\n  Filter mit besserem DD: {[r['max_dist'] for r in better_dd]}")
        if better_return:
            print(f"  Filter mit besserem Return: {[r['max_dist'] for r in better_return]}")
    print()


if __name__ == "__main__":
    main()
