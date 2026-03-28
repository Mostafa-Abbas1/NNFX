"""
TEST: Neue TP/Trailing Einstellungen
====================================
Änderungen:
1. Baseline-Distanz-Filter: 2.5 ATR (neuer Standard)
2. Partial TP: 1 ATR statt 2 ATR
3. Trailing SL: 1.5 ATR statt 2.5 ATR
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


def run_backtest(prepared_data: dict, baseline, c1, volume,
                 max_distance_atr: float,
                 sl_atr_mult: float,
                 partial_trigger_atr: float,
                 trailing_atr_mult: float) -> tuple:
    """Run backtest with configurable parameters"""

    partial_close_pct = 0.5
    risk_per_trade = RISK_PER_TRADE
    initial_capital = config.INITIAL_CAPITAL

    trades: List[Trade] = []
    equity_curve = []
    capital = initial_capital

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
                        _close_trade(trade, date, trade.current_sl, "stop_loss", risk_per_trade, sl_atr_mult)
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
                        _close_trade(trade, date, trade.current_sl, "stop_loss", risk_per_trade, sl_atr_mult)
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
                        _close_remaining(trade, date, trade.current_sl, "trailing_stop", risk_per_trade, partial_close_pct, sl_atr_mult)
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
                        _close_remaining(trade, date, trade.current_sl, "trailing_stop", risk_per_trade, partial_close_pct, sl_atr_mult)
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

            if distance_atr > max_distance_atr:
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
                atr_at_entry=atr
            )

        equity_curve.append({'date': date, 'equity': capital})

    for pair, trade in open_trades.items():
        df = prepared_data[pair]
        final_price = df['close'].iloc[-1]
        final_date = df.index[-1]
        if trade.state == TradeState.OPEN:
            _close_trade(trade, final_date, final_price, "end_of_data", risk_per_trade, sl_atr_mult)
        else:
            _close_remaining(trade, final_date, final_price, "end_of_data", risk_per_trade, partial_close_pct, sl_atr_mult)
        capital += capital * trade.total_pnl_percent
        trades.append(trade)

    return trades, equity_curve, capital


def _close_trade(trade, date, price, reason, risk_per_trade, sl_atr_mult):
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


def _close_remaining(trade, date, price, reason, risk_per_trade, partial_pct, sl_atr_mult):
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
        'r': t.r_multiple,
        'exit_reason': t.exit_reason,
        'holding_days': t.holding_days,
        'partial': t.partial_close_date is not None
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

    partial_trades = len(trades_df[trades_df['partial'] == True])
    partial_rate = partial_trades / total * 100

    avg_holding = trades_df['holding_days'].mean()

    return {
        'trades': total,
        'win_rate': win_rate,
        'avg_win': avg_win,
        'avg_loss': avg_loss,
        'return': ret,
        'cagr': cagr,
        'max_dd': max_dd,
        'median_dd': median_dd,
        'profit_factor': pf,
        'avg_r': trades_df['r'].mean(),
        'partial_rate': partial_rate,
        'avg_holding': avg_holding,
        'final_equity': final
    }


def main():
    print("\n" + "=" * 90)
    print("  TEST: Neue TP/Trailing Einstellungen")
    print("=" * 90)

    # Load data
    print("\n[1/3] Lade Daten...")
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

    # Define configurations to test
    configs = [
        {
            'name': 'BISHERIG (ohne Distanz-Filter)',
            'max_distance': float('inf'),
            'sl_atr': 1.5,
            'partial_atr': 2.0,
            'trail_atr': 2.5
        },
        {
            'name': 'NEU: Distanz 2.5 ATR (aktueller Standard)',
            'max_distance': 2.5,
            'sl_atr': 1.5,
            'partial_atr': 2.0,
            'trail_atr': 2.5
        },
        {
            'name': 'NEU: + Partial 1 ATR, Trail 1.5 ATR',
            'max_distance': 2.5,
            'sl_atr': 1.5,
            'partial_atr': 1.0,
            'trail_atr': 1.5
        },
    ]

    # Run tests
    print("\n[2/3] Fuehre Backtests durch...")
    results = []

    for cfg in configs:
        print(f"    -> {cfg['name']}...")
        start_time = time.time()

        trades, equity, capital = run_backtest(
            prepared_data, baseline, c1, volume,
            max_distance_atr=cfg['max_distance'],
            sl_atr_mult=cfg['sl_atr'],
            partial_trigger_atr=cfg['partial_atr'],
            trailing_atr_mult=cfg['trail_atr']
        )

        stats = calculate_stats(trades, equity, config.INITIAL_CAPITAL)
        elapsed = time.time() - start_time

        results.append({
            'config': cfg,
            'stats': stats,
            'time': elapsed
        })

        print(f"       {stats['trades']} Trades, Return: {stats['return']:,.0f}%, Max DD: {stats['max_dd']:.1f}%")

    # Display results
    print("\n[3/3] Ergebnisse...")

    print("\n" + "=" * 90)
    print("  KONFIGURATIONEN")
    print("=" * 90)

    for i, r in enumerate(results, 1):
        cfg = r['config']
        print(f"\n  [{i}] {cfg['name']}")
        print(f"      SL: {cfg['sl_atr']} ATR | Partial TP: {cfg['partial_atr']} ATR | Trail: {cfg['trail_atr']} ATR | Max Dist: {cfg['max_distance'] if cfg['max_distance'] != float('inf') else 'None'}")

    print("\n" + "=" * 90)
    print("  VERGLEICH")
    print("=" * 90)

    print(f"\n  {'Metrik':<25}", end="")
    for r in results:
        name_short = r['config']['name'][:25]
        print(f" {name_short:>25}", end="")
    print()

    print(f"  {'-'*25}", end="")
    for _ in results:
        print(f" {'-'*25}", end="")
    print()

    metrics = [
        ('Trades', 'trades', '', 0),
        ('Win Rate %', 'win_rate', '%', 1),
        ('Avg Win %', 'avg_win', '%', 2),
        ('Avg Loss %', 'avg_loss', '%', 2),
        ('Avg R-Multiple', 'avg_r', '', 2),
        ('Profit Factor', 'profit_factor', '', 2),
        ('Partial TP Rate %', 'partial_rate', '%', 1),
        ('Avg Holding Days', 'avg_holding', '', 1),
        ('Total Return %', 'return', '%', 0),
        ('CAGR %', 'cagr', '%', 1),
        ('Max Drawdown %', 'max_dd', '%', 1),
        ('Median Drawdown %', 'median_dd', '%', 1),
        ('Final Equity $', 'final_equity', '', 0),
    ]

    for name, key, suffix, decimals in metrics:
        print(f"  {name:<25}", end="")
        for r in results:
            val = r['stats'].get(key, 0)
            if key == 'final_equity':
                print(f" {val:>24,.0f}", end="")
            elif decimals == 0:
                print(f" {val:>24,.0f}{suffix}", end="")
            else:
                print(f" {val:>24.{decimals}f}{suffix}", end="")
        print()

    # Calculate differences
    print("\n" + "=" * 90)
    print("  AENDERUNGEN")
    print("=" * 90)

    base = results[0]['stats']
    new_std = results[1]['stats']
    new_tp = results[2]['stats']

    print("\n  Neuer Standard (Distanz 2.5 ATR) vs Bisherig:")
    print(f"    Return:    {base['return']:,.0f}% -> {new_std['return']:,.0f}% ({new_std['return'] - base['return']:+,.0f}%)")
    print(f"    Max DD:    {base['max_dd']:.1f}% -> {new_std['max_dd']:.1f}% ({new_std['max_dd'] - base['max_dd']:+.1f}%)")
    print(f"    CAGR:      {base['cagr']:.1f}% -> {new_std['cagr']:.1f}% ({new_std['cagr'] - base['cagr']:+.1f}%)")

    print("\n  Neue TP/Trail Einstellungen vs Neuer Standard:")
    print(f"    Return:    {new_std['return']:,.0f}% -> {new_tp['return']:,.0f}% ({new_tp['return'] - new_std['return']:+,.0f}%)")
    print(f"    Max DD:    {new_std['max_dd']:.1f}% -> {new_tp['max_dd']:.1f}% ({new_tp['max_dd'] - new_std['max_dd']:+.1f}%)")
    print(f"    CAGR:      {new_std['cagr']:.1f}% -> {new_tp['cagr']:.1f}% ({new_tp['cagr'] - new_std['cagr']:+.1f}%)")
    print(f"    Partial %: {new_std['partial_rate']:.1f}% -> {new_tp['partial_rate']:.1f}% ({new_tp['partial_rate'] - new_std['partial_rate']:+.1f}%)")
    print(f"    Avg Hold:  {new_std['avg_holding']:.1f} -> {new_tp['avg_holding']:.1f} Tage ({new_tp['avg_holding'] - new_std['avg_holding']:+.1f})")

    print("\n" + "=" * 90)
    print("  FAZIT")
    print("=" * 90)

    # Compare new TP settings vs new standard
    if new_tp['return'] > new_std['return'] and new_tp['max_dd'] > new_std['max_dd']:
        print("\n  Die neuen TP/Trail-Einstellungen (Partial 1 ATR, Trail 1.5 ATR)")
        print("  VERBESSERN sowohl Return als auch Drawdown!")
        print("  -> EMPFOHLEN als neuer Standard")
    elif new_tp['max_dd'] > new_std['max_dd']:
        dd_improve = new_tp['max_dd'] - new_std['max_dd']
        ret_change = new_tp['return'] - new_std['return']
        print(f"\n  Die neuen TP/Trail-Einstellungen:")
        print(f"    + Max DD verbessert um {dd_improve:+.1f}%")
        print(f"    - Return aendert sich um {ret_change:+,.0f}%")
        if abs(dd_improve) > abs(ret_change / 100):
            print("  -> Kann als Trade-off akzeptiert werden")
    else:
        print("\n  Die neuen TP/Trail-Einstellungen verschlechtern die Ergebnisse.")
        print("  -> NICHT EMPFOHLEN")

    print()


if __name__ == "__main__":
    main()
