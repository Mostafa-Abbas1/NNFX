"""
Phase 1B: Test aller Baselines MIT Trailing Stop
Partial Close + Trailing SL Strategie
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from data.loader import load_all_pairs, filter_date_range
from indicators.baselines import BASELINES
from backtest.trailing_backtest import run_trailing_backtest
from results.analyzer import print_results, save_results, print_comparison, save_comparison
import config


def main():
    """Phase 1B: Baselines mit Trailing Stop"""

    print("\n" + "=" * 70)
    print("  PHASE 1B: BASELINE TESTING MIT TRAILING STOP")
    print("=" * 70)
    print("\n  Strategie:")
    print("  - Entry: Baseline Cross")
    print("  - Bei +1 ATR: 50% schliessen, SL -> Breakeven")
    print("  - Rest: Trailing SL 1.5 ATR unter Preis")
    print("=" * 70)

    # Daten laden
    print("\n[1/3] Lade Daten...")
    start_time = time.time()
    pairs_data = load_all_pairs('data')

    # Nur FX-Paare
    fx_pairs = {k: v for k, v in pairs_data.items()
                if k not in ['BTCUSD', 'ETHUSD', 'BRENTCMDUSD']}

    for pair in fx_pairs:
        fx_pairs[pair] = filter_date_range(fx_pairs[pair], '2010-01-01', '2025-12-31')

    load_time = time.time() - start_time
    print(f"    {len(fx_pairs)} FX-Paare geladen in {load_time:.1f}s")

    # Baselines testen
    print("\n[2/3] Teste Baselines mit Trailing Stop...")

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

        # Baseline erstellen
        baseline_class = BASELINES[baseline_name]
        baseline = baseline_class(**params)

        # Backtest mit Trailing
        results = run_trailing_backtest(
            pairs_data=fx_pairs,
            baseline=baseline,
            sl_atr_mult=1.5,
            tp_atr_mult=1.0,
            trailing_atr_mult=1.5,
            partial_close_pct=0.5,
            risk_per_trade=config.RISK_PER_TRADE
        )

        elapsed = time.time() - start

        if 'error' not in results:
            s = results['summary']
            ts = results.get('trailing_stats', {})
            print(f"Done in {elapsed:.1f}s")
            print(f"         {s['total_trades']} trades, {s['win_rate_pct']:.1f}% win, "
                  f"{s['total_return_pct']:.1f}% return, "
                  f"{ts.get('partial_close_rate', 0):.1f}% partial closes")
        else:
            print(f"ERROR: {results['error']}")

        all_results.append(results)

    # Ergebnisse
    print("\n[3/3] Ergebnisse...")
    print_comparison(all_results)

    # Trailing-spezifische Stats anzeigen
    print("\n" + "=" * 70)
    print("  TRAILING STOP STATISTIKEN")
    print("=" * 70)
    print(f"\n  {'Baseline':<20} {'Partial%':>10} {'Ø Partial':>12} {'Ø Rest':>12}")
    print(f"  {'-'*20} {'-'*10} {'-'*12} {'-'*12}")

    for result in all_results:
        if 'error' in result:
            continue
        ts = result.get('trailing_stats', {})
        name = result['algorithm'].replace('Trailing: ', '')
        print(f"  {name:<20} {ts.get('partial_close_rate', 0):>9.1f}% "
              f"{ts.get('avg_partial_pnl', 0):>11.2f}% "
              f"{ts.get('avg_remaining_pnl', 0):>11.2f}%")

    # Beste finden
    valid_results = [r for r in all_results if 'error' not in r]
    if valid_results:
        best = max(valid_results, key=lambda x: x['summary']['total_return_pct'])
        print(f"\n  BESTE BASELINE (Trailing): {best['algorithm']}")
        print(f"  Return: {best['summary']['total_return_pct']:.1f}%")
        print(f"  Max DD: {best['summary']['max_drawdown_pct']:.1f}%")

    # Speichern
    save_comparison(all_results, "results")
    for result in valid_results:
        save_results(result, "results")

    print("\n" + "=" * 70)
    print("  PHASE 1B ABGESCHLOSSEN")
    print("=" * 70)

    return all_results


if __name__ == "__main__":
    main()
