"""
Phase 5b: Test Exit Indikatoren OHNE Trailing Stop
Nur Initial SL + Exit Signal (kein Partial Close, kein Trailing)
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
from indicators.volume import VOLUME_INDICATORS
from indicators.exits import EXIT_INDICATORS
from results.analyzer import calculate_detailed_stats, print_comparison, save_comparison
import config


@dataclass
class Trade:
    pair: str
    entry_date: pd.Timestamp
    entry_price: float
    direction: Signal
    initial_sl: float
    atr_at_entry: float
    exit_date: Optional[pd.Timestamp] = None
    exit_price: Optional[float] = None
    exit_reason: Optional[str] = None
    pnl_percent: float = 0.0


def run_exit_only_backtest(
    pairs_data: Dict[str, pd.DataFrame],
    baseline,
    c1_indicator,
    volume_indicator,
    exit_indicator,
    algorithm_name: str
) -> Dict:
    """
    Backtest mit Baseline + C1 + Volume + Exit (KEIN Trailing!)
    Exit nur durch: SL hit ODER Exit-Indikator Signal
    """

    sl_atr_mult = 1.5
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
        df = volume_indicator.calculate(df)
        if exit_indicator is not None:
            df = exit_indicator.calculate(df)
        prepared_data[pair] = df

    all_dates = sorted(set().union(*[set(df.index.tolist()) for df in prepared_data.values()]))
    open_trades: Dict[str, Trade] = {}

    for date in all_dates:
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

            if trade.direction == Signal.LONG:
                # SL Check
                if low <= trade.initial_sl:
                    _close_trade(trade, date, trade.initial_sl, "stop_loss", risk_per_trade)
                    capital += capital * trade.pnl_percent
                    trades.append(trade)
                    del open_trades[pair]
                    continue

                # Exit Indicator Check
                if exit_indicator is not None:
                    if exit_indicator.should_exit(df, idx, trade.direction):
                        _close_trade(trade, date, close, "exit_indicator", risk_per_trade)
                        capital += capital * trade.pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue

            else:  # SHORT
                if high >= trade.initial_sl:
                    _close_trade(trade, date, trade.initial_sl, "stop_loss", risk_per_trade)
                    capital += capital * trade.pnl_percent
                    trades.append(trade)
                    del open_trades[pair]
                    continue

                if exit_indicator is not None:
                    if exit_indicator.should_exit(df, idx, trade.direction):
                        _close_trade(trade, date, close, "exit_indicator", risk_per_trade)
                        capital += capital * trade.pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue

        # 2. Neue Entries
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

            c1_signal = c1_indicator.get_signal(df, idx)
            if c1_signal != baseline_signal:
                continue

            if not volume_indicator.has_volume(df, idx):
                continue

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
        _close_trade(trade, final_date, final_price, "end_of_data", risk_per_trade)
        capital += capital * trade.pnl_percent
        trades.append(trade)

    if not trades:
        return {"error": "Keine Trades", "algorithm": algorithm_name}

    trades_df = pd.DataFrame([{
        'pair': t.pair,
        'entry_date': t.entry_date,
        'exit_date': t.exit_date,
        'direction': t.direction.name,
        'entry_price': t.entry_price,
        'exit_price': t.exit_price,
        'pnl_percent': t.pnl_percent,
        'exit_reason': t.exit_reason
    } for t in trades])

    equity_df = pd.DataFrame(equity_curve).set_index('date')
    stats = calculate_detailed_stats(trades_df, equity_df, initial_capital, algorithm_name)

    # Exit reason stats
    exit_reasons = trades_df['exit_reason'].value_counts().to_dict()
    stats['exit_stats'] = exit_reasons

    return stats


def _close_trade(trade, date, price, reason, risk_per_trade):
    trade.exit_date = date
    trade.exit_price = price
    trade.exit_reason = reason
    sl_dist = abs(trade.entry_price - trade.initial_sl)
    price_dist = (price - trade.entry_price) if trade.direction == Signal.LONG else (trade.entry_price - price)
    r_mult = price_dist / sl_dist if sl_dist > 0 else 0
    trade.pnl_percent = risk_per_trade * r_mult


def main():
    print("\n" + "=" * 80)
    print("  PHASE 5b: EXIT INDIKATOREN OHNE TRAILING")
    print("=" * 80)
    print("\n  Konfiguration:")
    print("  - Baseline: ALMA (Period 50)")
    print("  - C1: Stochastic (K=14, D=3)")
    print("  - Volume: WAE (Waddah Attar)")
    print("  - KEIN Trailing Stop, KEIN Partial Close")
    print("  - Exit nur durch: Initial SL (1.5 ATR) ODER Exit-Indikator")
    print("  - Risiko: 2% pro Trade")
    print("=" * 80)

    # Daten laden
    print("\n[1/3] Lade Daten...")
    pairs_data = load_all_pairs('data')
    fx_pairs = {k: v for k, v in pairs_data.items() if k not in ['BTCUSD', 'ETHUSD', 'BRENTCMDUSD']}
    for pair in fx_pairs:
        fx_pairs[pair] = filter_date_range(fx_pairs[pair], '2010-01-01', '2025-12-31')
    print(f"    {len(fx_pairs)} FX-Paare geladen")

    # Fixierte Indikatoren
    baseline = BASELINES['alma'](period=50)
    c1 = CONFIRMATIONS['stochastic'](k_period=14, d_period=3)
    volume = VOLUME_INDICATORS['wae']()

    # Exit Indikatoren zu testen
    exit_configs = [
        ("Kein Exit (nur SL)", None),
        ("Rex Oscillator", EXIT_INDICATORS['rex'](period=14)),
        ("ASH", EXIT_INDICATORS['ash'](period=9)),
        ("SSL Channel", EXIT_INDICATORS['ssl'](period=10)),
        ("HalfTrend", EXIT_INDICATORS['halftrend'](amplitude=2)),
    ]

    all_results = []

    print("\n[2/3] Teste Exit Indikatoren (ohne Trailing)...")

    for name, exit_ind in exit_configs:
        print(f"\n    {name}...", end=" ", flush=True)
        start = time.time()

        algo_name = f"NoTrail+{name}" if exit_ind else "NoTrail (nur SL)"

        results = run_exit_only_backtest(
            pairs_data=fx_pairs,
            baseline=baseline,
            c1_indicator=c1,
            volume_indicator=volume,
            exit_indicator=exit_ind,
            algorithm_name=algo_name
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
    print("\n" + "=" * 100)
    print("  DETAILLIERTER VERGLEICH (OHNE TRAILING)")
    print("=" * 100)
    print(f"\n  {'Exit Indikator':<30} {'Trades':>8} {'Win%':>8} {'PF':>7} {'Return%':>12} {'MaxDD%':>10}")
    print(f"  {'-'*30} {'-'*8} {'-'*8} {'-'*7} {'-'*12} {'-'*10}")

    for result in all_results:
        if 'error' in result:
            continue
        s = result['summary']
        name = result['algorithm'][:30]
        print(f"  {name:<30} {s['total_trades']:>8} {s['win_rate_pct']:>7.1f}% "
              f"{s['profit_factor']:>7.2f} {s['total_return_pct']:>11.1f}% "
              f"{s['max_drawdown_pct']:>9.1f}%")

    # Beste finden
    valid_results = [r for r in all_results if 'error' not in r]
    if valid_results:
        best = max(valid_results, key=lambda x: x['summary']['total_return_pct'])
        print(f"\n  BESTER EXIT (ohne Trailing): {best['algorithm']}")
        print(f"    Return: {best['summary']['total_return_pct']:.1f}%")
        print(f"    Win Rate: {best['summary']['win_rate_pct']:.1f}%")
        print(f"    Max DD: {best['summary']['max_drawdown_pct']:.1f}%")

    # Vergleich mit Trailing
    print("\n" + "=" * 100)
    print("  VERGLEICH: Mit vs. Ohne Trailing")
    print("=" * 100)
    print("\n  Zur Erinnerung - MIT Trailing (Phase 5):")
    print("  - Kein Exit (nur Trailing): +2914.8% Return, 45.6% Win, -87.9% DD")
    print("  - Bester Exit mit Trailing: ASH mit -16.7% Return")

    save_comparison(all_results, "results")

    print("\n" + "=" * 80)
    print("  PHASE 5b ABGESCHLOSSEN")
    print("=" * 80)

    return all_results


if __name__ == "__main__":
    main()
