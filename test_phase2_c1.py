"""
Phase 2: Test C1 (Confirmation 1) Indikatoren
Baseline: ALMA (fixiert)
Trailing: Partial@2ATR + Trail@2.5ATR (fixiert)
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
from typing import Dict, List, Optional
from dataclasses import dataclass
from enum import Enum

from data.loader import load_all_pairs, filter_date_range
from indicators.base import Signal, calculate_atr
from indicators.baselines import BASELINES
from indicators.confirmations import CONFIRMATIONS
from results.analyzer import calculate_detailed_stats, print_comparison, save_comparison, save_results
import config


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

    def __post_init__(self):
        self.current_sl = self.initial_sl
        self.highest_price = self.entry_price
        self.lowest_price = self.entry_price


def run_phase2_backtest(
    pairs_data: Dict[str, pd.DataFrame],
    baseline,
    c1_indicator,
    algorithm_name: str
) -> Dict:
    """
    Backtest mit Baseline + C1 + Trailing (Partial@2ATR + Trail@2.5ATR)
    """

    # Fixierte Parameter
    sl_atr_mult = 1.5
    partial_trigger_atr = 2.0
    trailing_atr_mult = 2.5
    partial_close_pct = 0.5
    risk_per_trade = config.RISK_PER_TRADE
    initial_capital = config.INITIAL_CAPITAL

    trades: List[Trade] = []
    equity_curve = []
    capital = initial_capital

    # Daten vorbereiten
    prepared_data = {}
    for pair, df in pairs_data.items():
        df = df.copy()
        df['atr'] = calculate_atr(df, config.ATR_PERIOD)
        df = baseline.calculate(df)
        df = c1_indicator.calculate(df)
        prepared_data[pair] = df

    all_dates = sorted(set().union(*[set(df.index.tolist()) for df in prepared_data.values()]))
    open_trades: Dict[str, Trade] = {}

    for date in all_dates:
        # State update: PARTIAL_TODAY -> PARTIAL
        for pair, trade in open_trades.items():
            if trade.state == TradeState.PARTIAL_TODAY:
                trade.state = TradeState.PARTIAL

        # 1. Bestehende Trades pruefen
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

                else:  # SHORT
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

        # 2. Neue Entries (Baseline + C1)
        for pair, df in prepared_data.items():
            if pair in open_trades:
                continue
            if date not in df.index:
                continue

            idx = df.index.get_loc(date)
            if idx < 50:
                continue

            # Baseline Signal
            baseline_signal = baseline.get_signal(df, idx)
            if baseline_signal == Signal.NEUTRAL:
                continue

            # C1 muss bestaetigen
            c1_signal = c1_indicator.get_signal(df, idx)
            if c1_signal != baseline_signal:
                continue

            # Entry!
            close_price = df['close'].iloc[idx]
            atr = df['atr'].iloc[idx]
            if pd.isna(atr) or atr <= 0:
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

    # Offene Trades schliessen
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

    # Ergebnisse
    if not trades:
        return {"error": "Keine Trades", "algorithm": algorithm_name}

    trades_df = pd.DataFrame([{
        'pair': t.pair,
        'entry_date': t.entry_date,
        'exit_date': t.exit_date,
        'direction': t.direction.name,
        'entry_price': t.entry_price,
        'exit_price': t.exit_price,
        'pnl_percent': t.total_pnl_percent,
        'exit_reason': t.exit_reason
    } for t in trades])

    equity_df = pd.DataFrame(equity_curve).set_index('date')

    stats = calculate_detailed_stats(trades_df, equity_df, initial_capital, algorithm_name)

    partial_count = sum(1 for t in trades if t.partial_close_date is not None)
    stats['trailing_stats'] = {
        'partial_close_rate': partial_count / len(trades) * 100 if trades else 0
    }

    return stats


def _close_trade(trade, date, price, reason, risk_per_trade):
    trade.exit_date = date
    trade.exit_price = price
    trade.exit_reason = reason
    trade.state = TradeState.CLOSED
    sl_dist = abs(trade.entry_price - trade.initial_sl)
    price_dist = (price - trade.entry_price) if trade.direction == Signal.LONG else (trade.entry_price - price)
    r_mult = price_dist / sl_dist if sl_dist > 0 else 0
    trade.total_pnl_percent = risk_per_trade * r_mult


def _close_remaining(trade, date, price, reason, risk_per_trade, partial_pct):
    trade.exit_date = date
    trade.exit_price = price
    trade.exit_reason = reason
    trade.state = TradeState.CLOSED
    sl_dist = abs(trade.entry_price - trade.initial_sl)
    price_dist = (price - trade.entry_price) if trade.direction == Signal.LONG else (trade.entry_price - price)
    r_mult = price_dist / sl_dist if sl_dist > 0 else 0
    remaining_risk = risk_per_trade * (1 - partial_pct)
    trade.remaining_pnl_percent = remaining_risk * r_mult
    trade.total_pnl_percent = trade.partial_pnl_percent + trade.remaining_pnl_percent


def main():
    print("\n" + "=" * 80)
    print("  PHASE 2: C1 CONFIRMATION INDIKATOREN TEST")
    print("=" * 80)
    print("\n  Fixierte Konfiguration:")
    print("  - Baseline: ALMA (Period 50)")
    print("  - Trailing: Partial@2ATR + Trail@2.5ATR")
    print("  - Risiko: 2% pro Trade")
    print("=" * 80)

    # Daten laden
    print("\n[1/3] Lade Daten...")
    pairs_data = load_all_pairs('data')
    fx_pairs = {k: v for k, v in pairs_data.items() if k not in ['BTCUSD', 'ETHUSD', 'BRENTCMDUSD']}
    for pair in fx_pairs:
        fx_pairs[pair] = filter_date_range(fx_pairs[pair], '2010-01-01', '2025-12-31')
    print(f"    {len(fx_pairs)} FX-Paare geladen")

    # Baseline
    baseline = BASELINES['alma'](period=50)

    # C1 Indikatoren zu testen
    c1_configs = [
        ("Baseline Only (kein C1)", None),
        ("MACD", CONFIRMATIONS['macd'](fast=12, slow=26, signal=9)),
        ("RSI", CONFIRMATIONS['rsi'](period=14)),
        ("Stochastic", CONFIRMATIONS['stochastic'](k_period=14, d_period=3)),
        ("CCI", CONFIRMATIONS['cci'](period=20)),
        ("ADX", CONFIRMATIONS['adx'](period=14, threshold=25)),
        ("AO (Awesome Oscillator)", CONFIRMATIONS['ao'](fast=5, slow=34)),
    ]

    all_results = []

    print("\n[2/3] Teste C1 Indikatoren...")

    for name, c1 in c1_configs:
        print(f"\n    {name}...", end=" ", flush=True)
        start = time.time()

        if c1 is None:
            # Baseline only - import von vorherigem Test
            from backtest.trailing_backtest_v2 import run_trailing_backtest_v2
            results = run_trailing_backtest_v2(
                pairs_data=fx_pairs,
                baseline=baseline,
                sl_atr_mult=1.5,
                partial_trigger_atr=2.0,
                trailing_atr_mult=2.5,
                algorithm_name="ALMA Only (kein C1)"
            )
        else:
            results = run_phase2_backtest(
                pairs_data=fx_pairs,
                baseline=baseline,
                c1_indicator=c1,
                algorithm_name=f"ALMA + {name}"
            )

        elapsed = time.time() - start

        if 'error' not in results:
            s = results['summary']
            print(f"{elapsed:.1f}s | {s['total_trades']} trades | "
                  f"{s['win_rate_pct']:.1f}% win | {s['total_return_pct']:.1f}% return | "
                  f"{s['max_drawdown_pct']:.1f}% DD")
        else:
            print(f"ERROR: {results['error']}")

        all_results.append(results)

    # Ergebnisse
    print("\n\n[3/3] Ergebnisse...")
    print_comparison(all_results)

    # Detaillierte Tabelle
    print("\n" + "=" * 95)
    print("  DETAILLIERTER VERGLEICH")
    print("=" * 95)
    print(f"\n  {'C1 Indikator':<30} {'Trades':>8} {'Win%':>8} {'PF':>7} {'Return%':>11} {'MaxDD%':>10}")
    print(f"  {'-'*30} {'-'*8} {'-'*8} {'-'*7} {'-'*11} {'-'*10}")

    for result in all_results:
        if 'error' in result:
            continue
        s = result['summary']
        name = result['algorithm'][:30]
        print(f"  {name:<30} {s['total_trades']:>8} {s['win_rate_pct']:>7.1f}% "
              f"{s['profit_factor']:>7.2f} {s['total_return_pct']:>10.1f}% "
              f"{s['max_drawdown_pct']:>9.1f}%")

    # Beste finden
    valid_results = [r for r in all_results if 'error' not in r]
    if valid_results:
        best = max(valid_results, key=lambda x: x['summary']['total_return_pct'])
        print(f"\n  BESTER C1: {best['algorithm']}")
        print(f"    Return: {best['summary']['total_return_pct']:.1f}%")
        print(f"    Win Rate: {best['summary']['win_rate_pct']:.1f}%")
        print(f"    Max DD: {best['summary']['max_drawdown_pct']:.1f}%")

    save_comparison(all_results, "results")

    print("\n" + "=" * 80)
    print("  PHASE 2 ABGESCHLOSSEN")
    print("=" * 80)

    return all_results


if __name__ == "__main__":
    main()
