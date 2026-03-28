"""
Phase 1: Test aller Baselines
Nur Baseline-Cross als Entry, nur SL/TP als Exit
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from dataclasses import dataclass

from data.loader import load_all_pairs, filter_date_range
from indicators.base import Signal, calculate_atr
from indicators.baselines import BASELINES
from results.analyzer import calculate_detailed_stats, print_results, save_results, print_comparison, save_comparison
import config


@dataclass
class Trade:
    """Ein einzelner Trade"""
    pair: str
    entry_date: pd.Timestamp
    entry_price: float
    direction: Signal
    sl_price: float
    tp_price: float
    exit_date: Optional[pd.Timestamp] = None
    exit_price: Optional[float] = None
    exit_reason: Optional[str] = None
    pnl_percent: Optional[float] = None


def run_baseline_test(
    pairs_data: Dict[str, pd.DataFrame],
    baseline_name: str,
    baseline_params: dict = None
) -> Dict:
    """
    Testet eine einzelne Baseline.
    Entry: Baseline-Cross
    Exit: Nur SL/TP
    """

    # Baseline erstellen
    baseline_class = BASELINES[baseline_name]
    baseline = baseline_class(**(baseline_params or {}))

    trades: List[Trade] = []
    equity_curve = []
    capital = config.INITIAL_CAPITAL

    # Daten vorbereiten
    prepared_data = {}
    for pair, df in pairs_data.items():
        df = df.copy()
        df['atr'] = calculate_atr(df, config.ATR_PERIOD)
        df = baseline.calculate(df)
        prepared_data[pair] = df

    # Alle Daten sammeln
    all_dates = set()
    for df in prepared_data.values():
        all_dates.update(df.index.tolist())
    all_dates = sorted(all_dates)

    # Offene Trades pro Pair
    open_trades: Dict[str, Trade] = {}

    # Durch jeden Tag iterieren
    for date in all_dates:

        # 1. Bestehende Trades prüfen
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

            # SL/TP Check
            exit_price = None
            exit_reason = None

            if trade.direction == Signal.LONG:
                if low <= trade.sl_price:
                    exit_price = trade.sl_price
                    exit_reason = "stop_loss"
                elif high >= trade.tp_price:
                    exit_price = trade.tp_price
                    exit_reason = "take_profit"
            else:  # SHORT
                if high >= trade.sl_price:
                    exit_price = trade.sl_price
                    exit_reason = "stop_loss"
                elif low <= trade.tp_price:
                    exit_price = trade.tp_price
                    exit_reason = "take_profit"

            if exit_price:
                trade.exit_date = date
                trade.exit_price = exit_price
                trade.exit_reason = exit_reason

                # PnL berechnen
                sl_dist = abs(trade.entry_price - trade.sl_price)
                if trade.direction == Signal.LONG:
                    price_dist = exit_price - trade.entry_price
                else:
                    price_dist = trade.entry_price - exit_price

                r_multiple = price_dist / sl_dist if sl_dist > 0 else 0
                trade.pnl_percent = config.RISK_PER_TRADE * r_multiple

                capital += capital * trade.pnl_percent
                trades.append(trade)
                del open_trades[pair]

        # 2. Neue Entries suchen
        for pair, df in prepared_data.items():
            if pair in open_trades:
                continue

            if date not in df.index:
                continue

            idx = df.index.get_loc(date)
            if idx < 50:
                continue

            # Baseline Signal prüfen
            signal = baseline.get_signal(df, idx)

            if signal != Signal.NEUTRAL:
                close = df['close'].iloc[idx]
                atr = df['atr'].iloc[idx]

                if pd.isna(atr) or atr <= 0:
                    continue

                if signal == Signal.LONG:
                    sl = close - (atr * config.SL_ATR_MULTIPLIER)
                    tp = close + (atr * config.TP_ATR_MULTIPLIER)
                else:
                    sl = close + (atr * config.SL_ATR_MULTIPLIER)
                    tp = close - (atr * config.TP_ATR_MULTIPLIER)

                open_trades[pair] = Trade(
                    pair=pair,
                    entry_date=date,
                    entry_price=close,
                    direction=signal,
                    sl_price=sl,
                    tp_price=tp
                )

        equity_curve.append({'date': date, 'equity': capital})

    # Offene Trades am Ende schließen
    for pair, trade in open_trades.items():
        df = prepared_data[pair]
        trade.exit_date = df.index[-1]
        trade.exit_price = df['close'].iloc[-1]
        trade.exit_reason = "end_of_data"

        sl_dist = abs(trade.entry_price - trade.sl_price)
        if trade.direction == Signal.LONG:
            price_dist = trade.exit_price - trade.entry_price
        else:
            price_dist = trade.entry_price - trade.exit_price

        r_multiple = price_dist / sl_dist if sl_dist > 0 else 0
        trade.pnl_percent = config.RISK_PER_TRADE * r_multiple
        capital += capital * trade.pnl_percent
        trades.append(trade)

    # Ergebnisse erstellen
    if not trades:
        return {"error": "Keine Trades", "algorithm": f"Baseline: {baseline_name}"}

    trades_df = pd.DataFrame([{
        'pair': t.pair,
        'entry_date': t.entry_date,
        'exit_date': t.exit_date,
        'direction': t.direction.name,
        'entry_price': t.entry_price,
        'exit_price': t.exit_price,
        'sl_price': t.sl_price,
        'tp_price': t.tp_price,
        'pnl_percent': t.pnl_percent,
        'exit_reason': t.exit_reason
    } for t in trades])

    equity_df = pd.DataFrame(equity_curve)
    equity_df.set_index('date', inplace=True)

    # Detaillierte Statistiken
    stats = calculate_detailed_stats(
        trades_df,
        equity_df,
        config.INITIAL_CAPITAL,
        f"Baseline: {baseline_name}"
    )

    return stats


def main():
    """Hauptfunktion für Phase 1"""

    print("\n" + "=" * 70)
    print("  PHASE 1: BASELINE TESTING")
    print("  Nur Baseline-Cross als Entry, nur SL/TP als Exit")
    print("=" * 70)

    # Daten laden
    print("\n[1/3] Lade Daten...")
    start_time = time.time()
    pairs_data = load_all_pairs('data')

    # Nur FX-Paare für konsistenten Test (2010-2025)
    fx_pairs = {k: v for k, v in pairs_data.items()
                if k not in ['BTCUSD', 'ETHUSD', 'BRENTCMDUSD']}

    # Datum filtern
    for pair in fx_pairs:
        fx_pairs[pair] = filter_date_range(fx_pairs[pair], '2010-01-01', '2025-12-31')

    load_time = time.time() - start_time
    print(f"    {len(fx_pairs)} FX-Paare geladen in {load_time:.1f}s")

    # Alle Baselines testen
    print("\n[2/3] Teste Baselines...")

    baselines_to_test = [
        ("kijun_sen", {"period": 26}),
        ("mcginley", {"period": 14}),
        ("ema", {"period": 50}),
        ("sma", {"period": 50}),
        ("alma", {"period": 50}),
        ("hma", {"period": 20}),
    ]

    all_results = []

    for baseline_name, params in baselines_to_test:
        print(f"\n    Testing {baseline_name}...", end=" ", flush=True)
        start = time.time()

        results = run_baseline_test(fx_pairs, baseline_name, params)
        elapsed = time.time() - start

        if 'error' not in results:
            s = results['summary']
            print(f"Done in {elapsed:.1f}s - {s['total_trades']} trades, "
                  f"{s['win_rate_pct']:.1f}% win, {s['total_return_pct']:.1f}% return")
        else:
            print(f"ERROR: {results['error']}")

        all_results.append(results)

    # Ergebnisse anzeigen und speichern
    print("\n[3/3] Ergebnisse...")

    # Vergleichstabelle
    print_comparison(all_results)

    # Beste Baseline
    valid_results = [r for r in all_results if 'error' not in r]
    if valid_results:
        best = max(valid_results, key=lambda x: x['summary']['total_return_pct'])
        print(f"\n  BESTE BASELINE: {best['algorithm']}")
        print(f"  Return: {best['summary']['total_return_pct']:.1f}%")
        print(f"  Win Rate: {best['summary']['win_rate_pct']:.1f}%")

    # Speichern
    save_comparison(all_results, "results")

    # Detaillierte Ergebnisse für jede Baseline speichern
    for result in valid_results:
        save_results(result, "results")

    print("\n" + "=" * 70)
    print("  PHASE 1 ABGESCHLOSSEN")
    print("=" * 70)

    return all_results


if __name__ == "__main__":
    main()
