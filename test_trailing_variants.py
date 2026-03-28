"""
Test verschiedene Trailing Stop Varianten
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from data.loader import load_all_pairs, filter_date_range
from indicators.baselines import BASELINES
from backtest.trailing_backtest_v2 import run_trailing_backtest_v2
from results.analyzer import print_comparison, save_comparison
import config


def main():
    print("\n" + "=" * 80)
    print("  TRAILING STOP VARIANTEN TEST")
    print("=" * 80)

    # Daten laden
    print("\n[1/3] Lade Daten...")
    pairs_data = load_all_pairs('data')

    # Nur FX-Paare
    fx_pairs = {k: v for k, v in pairs_data.items()
                if k not in ['BTCUSD', 'ETHUSD', 'BRENTCMDUSD']}

    for pair in fx_pairs:
        fx_pairs[pair] = filter_date_range(fx_pairs[pair], '2010-01-01', '2025-12-31')

    print(f"    {len(fx_pairs)} FX-Paare geladen")

    # Teste nur mit ALMA (beste Baseline aus Phase 1)
    baseline = BASELINES['alma'](period=50)

    # Varianten zu testen
    variants = [
        # (Name, partial_trigger_atr, trailing_atr_mult)
        ("Original SL/TP (kein Trailing)", None, None),  # Baseline ohne Trailing
        ("Partial@1ATR + Trail@1.5ATR", 1.0, 1.5),
        ("Partial@1ATR + Trail@2.0ATR", 1.0, 2.0),
        ("Partial@1ATR + Trail@2.5ATR", 1.0, 2.5),
        ("Partial@1ATR + Trail@3.0ATR", 1.0, 3.0),
        ("Partial@2ATR + Trail@1.5ATR", 2.0, 1.5),
        ("Partial@2ATR + Trail@2.0ATR", 2.0, 2.0),
        ("Partial@2ATR + Trail@2.5ATR", 2.0, 2.5),
    ]

    all_results = []

    print("\n[2/3] Teste Varianten mit ALMA Baseline...")

    for name, partial_atr, trailing_atr in variants:
        print(f"\n    {name}...", end=" ", flush=True)
        start = time.time()

        if partial_atr is None:
            # Original ohne Trailing - verwende normale Baseline-Test Logik
            from test_baselines import run_baseline_test
            results = run_baseline_test(fx_pairs, 'alma', {'period': 50})
            results['algorithm'] = name
        else:
            results = run_trailing_backtest_v2(
                pairs_data=fx_pairs,
                baseline=baseline,
                sl_atr_mult=1.5,
                partial_trigger_atr=partial_atr,
                trailing_atr_mult=trailing_atr,
                partial_close_pct=0.5,
                risk_per_trade=config.RISK_PER_TRADE,
                algorithm_name=name
            )

        elapsed = time.time() - start

        if 'error' not in results:
            s = results['summary']
            ts = results.get('trailing_stats', {})
            partial_rate = ts.get('partial_close_rate', 0)
            print(f"{elapsed:.1f}s | {s['total_trades']} trades | "
                  f"{s['win_rate_pct']:.1f}% win | {s['total_return_pct']:.1f}% return | "
                  f"{s['max_drawdown_pct']:.1f}% DD | {partial_rate:.0f}% partial")
        else:
            print(f"ERROR: {results['error']}")

        all_results.append(results)

    # Ergebnisse
    print("\n\n[3/3] Ergebnisse...")
    print_comparison(all_results)

    # Detaillierte Tabelle
    print("\n" + "=" * 100)
    print("  DETAILLIERTER VERGLEICH")
    print("=" * 100)
    print(f"\n  {'Variante':<35} {'Trades':>7} {'Win%':>7} {'PF':>6} {'Return%':>10} {'MaxDD%':>9} {'Partial%':>9}")
    print(f"  {'-'*35} {'-'*7} {'-'*7} {'-'*6} {'-'*10} {'-'*9} {'-'*9}")

    for result in all_results:
        if 'error' in result:
            continue
        s = result['summary']
        ts = result.get('trailing_stats', {})
        partial_rate = ts.get('partial_close_rate', 0)
        name = result['algorithm'][:35]
        print(f"  {name:<35} {s['total_trades']:>7} {s['win_rate_pct']:>6.1f}% "
              f"{s['profit_factor']:>6.2f} {s['total_return_pct']:>9.1f}% "
              f"{s['max_drawdown_pct']:>8.1f}% {partial_rate:>8.1f}%")

    # Beste finden
    valid_results = [r for r in all_results if 'error' not in r]
    if valid_results:
        best_return = max(valid_results, key=lambda x: x['summary']['total_return_pct'])
        best_dd = max(valid_results, key=lambda x: x['summary']['max_drawdown_pct'])  # Least negative

        print(f"\n  BESTE RETURN: {best_return['algorithm']}")
        print(f"    Return: {best_return['summary']['total_return_pct']:.1f}%")
        print(f"    Max DD: {best_return['summary']['max_drawdown_pct']:.1f}%")

        print(f"\n  BESTER DRAWDOWN: {best_dd['algorithm']}")
        print(f"    Return: {best_dd['summary']['total_return_pct']:.1f}%")
        print(f"    Max DD: {best_dd['summary']['max_drawdown_pct']:.1f}%")

    # Speichern
    save_comparison(all_results, "results")

    print("\n" + "=" * 80)
    print("  TEST ABGESCHLOSSEN")
    print("=" * 80)

    return all_results


if __name__ == "__main__":
    main()
