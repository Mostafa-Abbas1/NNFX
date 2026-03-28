"""
TEST: Trailing SL basiert auf CLOSE - Bestätigte Logik
=======================================================
- Nach Partial TP: SL geht auf Breakeven
- Danach: Trailing SL = Close - X ATR (für Longs)
- SL bewegt sich NUR nach oben (für Longs), NIE zurück
- Täglich nach Kerzenschluss aktualisiert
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
    remaining_pnl_percent: float = 0.0
    total_pnl_percent: float = 0.0
    r_multiple: float = 0.0
    holding_days: int = 0

    def __post_init__(self):
        self.current_sl = self.initial_sl


def run_backtest(prepared_data: dict, baseline, c1, volume,
                 max_distance_atr: float,
                 sl_atr_mult: float,
                 partial_trigger_atr: float,
                 trailing_atr_mult: float) -> tuple:
    """
    Backtest mit Trailing SL basierend auf CLOSE Preis.
    SL bewegt sich nur in Gewinnrichtung, nie zurück.
    """

    partial_close_pct = 0.5
    risk_per_trade = RISK_PER_TRADE
    initial_capital = config.INITIAL_CAPITAL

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
                # Check stop loss first
                if trade.direction == Signal.LONG:
                    if low <= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, "stop_loss", risk_per_trade)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue

                    # Check partial TP
                    tp_level = trade.entry_price + (trade.atr_at_entry * partial_trigger_atr)
                    if high >= tp_level:
                        # Partial close
                        sl_dist = abs(trade.entry_price - trade.initial_sl)
                        profit_dist = tp_level - trade.entry_price
                        r_mult = profit_dist / sl_dist if sl_dist > 0 else 0
                        trade.partial_pnl_percent = (risk_per_trade * r_mult) * partial_close_pct

                        # Move SL to breakeven
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL

                        # Immediately calculate trailing SL based on close
                        new_trailing_sl = close - (current_atr * trailing_atr_mult)
                        if new_trailing_sl > trade.current_sl:
                            trade.current_sl = new_trailing_sl

                else:  # SHORT
                    if high >= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, "stop_loss", risk_per_trade)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue

                    # Check partial TP
                    tp_level = trade.entry_price - (trade.atr_at_entry * partial_trigger_atr)
                    if low <= tp_level:
                        # Partial close
                        sl_dist = abs(trade.entry_price - trade.initial_sl)
                        profit_dist = trade.entry_price - tp_level
                        r_mult = profit_dist / sl_dist if sl_dist > 0 else 0
                        trade.partial_pnl_percent = (risk_per_trade * r_mult) * partial_close_pct

                        # Move SL to breakeven
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL

                        # Immediately calculate trailing SL based on close
                        new_trailing_sl = close + (current_atr * trailing_atr_mult)
                        if new_trailing_sl < trade.current_sl:
                            trade.current_sl = new_trailing_sl

            elif trade.state == TradeState.PARTIAL:
                if trade.direction == Signal.LONG:
                    # Check if SL hit
                    if low <= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, "trailing_stop", risk_per_trade, partial_close_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue

                    # Update trailing SL based on CLOSE
                    new_trailing_sl = close - (current_atr * trailing_atr_mult)
                    # Only move UP, never down
                    if new_trailing_sl > trade.current_sl:
                        trade.current_sl = new_trailing_sl

                else:  # SHORT
                    # Check if SL hit
                    if high >= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, "trailing_stop", risk_per_trade, partial_close_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue

                    # Update trailing SL based on CLOSE
                    new_trailing_sl = close + (current_atr * trailing_atr_mult)
                    # Only move DOWN, never up
                    if new_trailing_sl < trade.current_sl:
                        trade.current_sl = new_trailing_sl

        # Check for new signals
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

    # Close remaining trades at end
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

    return trades, equity_curve, capital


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
        'r': t.r_multiple,
        'exit_reason': t.exit_reason,
        'holding_days': t.holding_days,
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

    avg_holding = trades_df['holding_days'].mean()

    return {
        'trades': total,
        'win_rate': win_rate,
        'return': ret,
        'cagr': cagr,
        'max_dd': max_dd,
        'median_dd': median_dd,
        'profit_factor': pf,
        'avg_r': trades_df['r'].mean(),
        'avg_holding': avg_holding,
    }


def main():
    print("\n" + "=" * 90)
    print("  TRAILING SL TEST - Basiert auf CLOSE")
    print("=" * 90)
    print("\n  Logik:")
    print("  1. Nach Partial TP -> SL auf Breakeven")
    print("  2. Trailing SL = Close - X ATR (Long) / Close + X ATR (Short)")
    print("  3. SL bewegt sich NUR in Gewinnrichtung, NIE zurueck")
    print("  4. Update taeglich nach Kerzenschluss")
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

    # Test configurations - verschiedene Partial TP und Trailing Kombinationen
    configs = [
        # Baseline zum Vergleich
        {'name': 'Bisherig: P:2.0, T:2.5', 'partial': 2.0, 'trail': 2.5},

        # Deine vorgeschlagene Änderung
        {'name': 'Neu: P:1.0, T:1.5', 'partial': 1.0, 'trail': 1.5},

        # Weitere Varianten
        {'name': 'Var: P:1.0, T:1.0', 'partial': 1.0, 'trail': 1.0},
        {'name': 'Var: P:1.0, T:2.0', 'partial': 1.0, 'trail': 2.0},
        {'name': 'Var: P:1.5, T:1.5', 'partial': 1.5, 'trail': 1.5},
        {'name': 'Var: P:1.5, T:2.0', 'partial': 1.5, 'trail': 2.0},
        {'name': 'Var: P:2.0, T:2.0', 'partial': 2.0, 'trail': 2.0},
    ]

    # Run tests
    print("\n[2/3] Fuehre Backtests durch...")
    results = []

    for cfg in configs:
        print(f"    -> {cfg['name']}...", end=" ")

        trades, equity, capital = run_backtest(
            prepared_data, baseline, c1, volume,
            max_distance_atr=2.5,  # Neuer Standard
            sl_atr_mult=1.5,
            partial_trigger_atr=cfg['partial'],
            trailing_atr_mult=cfg['trail']
        )

        stats = calculate_stats(trades, equity, config.INITIAL_CAPITAL)
        results.append({'config': cfg, 'stats': stats})

        print(f"Return: {stats['return']:,.0f}%, DD: {stats['max_dd']:.1f}%")

    # Display results
    print("\n" + "=" * 90)
    print("  ERGEBNISSE")
    print("=" * 90)

    print(f"\n  {'Konfiguration':<25} {'Trades':>7} {'Win%':>7} {'AvgR':>7} {'Return':>12} {'CAGR':>7} {'MaxDD':>8} {'MedDD':>8}")
    print(f"  {'-'*25} {'-'*7} {'-'*7} {'-'*7} {'-'*12} {'-'*7} {'-'*8} {'-'*8}")

    for r in results:
        c = r['config']
        s = r['stats']
        print(f"  {c['name']:<25} {s['trades']:>7} {s['win_rate']:>6.1f}% {s['avg_r']:>6.2f} {s['return']:>11,.0f}% {s['cagr']:>6.1f}% {s['max_dd']:>7.1f}% {s['median_dd']:>7.1f}%")

    # Compare to baseline
    print("\n" + "=" * 90)
    print("  VERGLEICH ZU BISHERIG (P:2.0, T:2.5)")
    print("=" * 90)

    base = results[0]['stats']

    print(f"\n  {'Konfiguration':<25} {'Return Diff':>15} {'DD Diff':>12} {'Bewertung':<20}")
    print(f"  {'-'*25} {'-'*15} {'-'*12} {'-'*20}")

    for r in results[1:]:
        c = r['config']
        s = r['stats']
        ret_diff = s['return'] - base['return']
        dd_diff = s['max_dd'] - base['max_dd']

        if ret_diff > 0 and dd_diff > 0:
            bewertung = "BESSER (beide)"
        elif ret_diff > 0:
            bewertung = "Mehr Return"
        elif dd_diff > 0:
            bewertung = "Besserer DD"
        else:
            bewertung = "Schlechter"

        print(f"  {c['name']:<25} {ret_diff:>+14,.0f}% {dd_diff:>+11.1f}% {bewertung:<20}")

    # Find best
    best_return = max(results, key=lambda x: x['stats']['return'])
    best_dd = max(results, key=lambda x: x['stats']['max_dd'])

    # Best risk-adjusted (return / abs(dd))
    for r in results:
        r['risk_adj'] = r['stats']['return'] / abs(r['stats']['max_dd']) if r['stats']['max_dd'] != 0 else 0
    best_risk_adj = max(results, key=lambda x: x['risk_adj'])

    print("\n" + "=" * 90)
    print("  BESTE KONFIGURATIONEN")
    print("=" * 90)
    print(f"\n  Bester Return:       {best_return['config']['name']}")
    print(f"                       Return: {best_return['stats']['return']:,.0f}%, DD: {best_return['stats']['max_dd']:.1f}%")

    print(f"\n  Bester Max DD:       {best_dd['config']['name']}")
    print(f"                       Return: {best_dd['stats']['return']:,.0f}%, DD: {best_dd['stats']['max_dd']:.1f}%")

    print(f"\n  Bestes Return/DD:    {best_risk_adj['config']['name']}")
    print(f"                       Return: {best_risk_adj['stats']['return']:,.0f}%, DD: {best_risk_adj['stats']['max_dd']:.1f}%")
    print(f"                       Ratio: {best_risk_adj['risk_adj']:.1f}")

    print("\n" + "=" * 90)
    print("  FAZIT")
    print("=" * 90)

    # Check the user's proposed config (P:1.0, T:1.5)
    user_config = results[1]
    print(f"\n  Deine vorgeschlagene Konfiguration (P:1.0, T:1.5):")
    print(f"  Return: {base['return']:,.0f}% -> {user_config['stats']['return']:,.0f}% ({user_config['stats']['return'] - base['return']:+,.0f}%)")
    print(f"  Max DD: {base['max_dd']:.1f}% -> {user_config['stats']['max_dd']:.1f}% ({user_config['stats']['max_dd'] - base['max_dd']:+.1f}%)")

    if user_config['stats']['return'] > base['return'] and user_config['stats']['max_dd'] > base['max_dd']:
        print("\n  -> EMPFOHLEN: Verbessert beide Metriken!")
    elif user_config['stats']['max_dd'] > base['max_dd']:
        print(f"\n  -> DD verbessert, aber Return sinkt um {base['return'] - user_config['stats']['return']:,.0f}%")
    else:
        print("\n  -> Nicht empfohlen")

    print()


if __name__ == "__main__":
    main()
