"""
Median DD vs Max DD Analysis - using existing optimized strategy
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import time
import numpy as np
import pandas as pd
import statistics

from data.loader import load_all_pairs, filter_date_range
from test_optimized_strategy import (
    run_optimized_backtest, EXCLUDED_PAIRS, create_trades_dataframe, calculate_stats
)
import config


def analyze_drawdowns(equity_curve):
    """Calculate detailed drawdown statistics"""
    df = pd.DataFrame(equity_curve)
    equity = df['equity'].values

    # Running max and drawdown at each point
    running_max = np.maximum.accumulate(equity)
    drawdowns = (equity - running_max) / running_max * 100

    # Find drawdown periods (each time we go from 0 to negative and back)
    dd_periods = []
    in_dd = False
    dd_start = 0
    for i in range(len(drawdowns)):
        if drawdowns[i] < 0 and not in_dd:
            in_dd = True
            dd_start = i
        elif drawdowns[i] >= 0 and in_dd:
            in_dd = False
            dd_periods.append(drawdowns[dd_start:i].min())
    if in_dd:
        dd_periods.append(drawdowns[dd_start:].min())

    # Stats on all drawdown points
    max_dd = drawdowns.min()
    negative_dds = drawdowns[drawdowns < 0]

    return {
        'max_dd': max_dd,
        'median_dd': np.median(negative_dds) if len(negative_dds) > 0 else 0,
        'mean_dd': np.mean(negative_dds) if len(negative_dds) > 0 else 0,
        'dd_std': np.std(negative_dds) if len(negative_dds) > 0 else 0,
        'num_periods': len(dd_periods),
        'median_period_dd': statistics.median(dd_periods) if dd_periods else 0,
        'mean_period_dd': statistics.mean(dd_periods) if dd_periods else 0,
        'time_in_dd': len(negative_dds) / len(drawdowns) * 100,
        'all_drawdowns': drawdowns,
        'dd_periods': dd_periods
    }


def main():
    print("\n" + "=" * 70)
    print("  DRAWDOWN ANALYSE: Median DD vs Max DD")
    print("  Strategie: ALMA(50) + Stochastic(14,3) + WAE")
    print("  21 Paare (9 Verlustpaare entfernt), 1.5% Risk")
    print("=" * 70)

    # Load data
    print("\n[1/3] Lade Daten...")
    pairs_data = load_all_pairs('data')

    fx_pairs = {k: v for k, v in pairs_data.items()
                if k not in ['BTCUSD', 'ETHUSD', 'BRENTCMDUSD']
                and k not in EXCLUDED_PAIRS}

    for pair in fx_pairs:
        fx_pairs[pair] = filter_date_range(fx_pairs[pair], '2010-01-01', '2025-12-31')

    print(f"    {len(fx_pairs)} Paare geladen")

    # Run backtest
    print("\n[2/3] Fuehre Backtest durch...")
    start_time = time.time()
    trades, equity_curve, final_capital = run_optimized_backtest(fx_pairs)
    elapsed = time.time() - start_time
    print(f"    {len(trades)} Trades in {elapsed:.1f}s")

    # Calculate standard stats
    trades_df = create_trades_dataframe(trades)
    stats = calculate_stats(trades_df, equity_curve, config.INITIAL_CAPITAL)

    # Calculate drawdown stats
    print("\n[3/3] Berechne Drawdown-Statistiken...")
    dd_stats = analyze_drawdowns(equity_curve)

    # Output results
    print("\n" + "=" * 70)
    print("  HAUPT-ERGEBNISSE")
    print("=" * 70)

    print(f"\n  PERFORMANCE:")
    print(f"  {'-'*50}")
    print(f"  Total Return:          {stats['total_return_pct']:,.1f}%")
    print(f"  CAGR:                  {stats['cagr_pct']:.1f}%")
    print(f"  Max Drawdown:          {stats['max_drawdown_pct']:.1f}%")

    print("\n" + "=" * 70)
    print("  DRAWDOWN ANALYSE")
    print("=" * 70)

    print(f"\n  HAUPTMETRIKEN:")
    print(f"  {'-'*50}")
    print(f"  Max Drawdown:          {dd_stats['max_dd']:.2f}%")
    print(f"  Median Drawdown:       {dd_stats['median_dd']:.2f}%")
    print(f"  Mean Drawdown:         {dd_stats['mean_dd']:.2f}%")
    print(f"  Drawdown Std Dev:      {dd_stats['dd_std']:.2f}%")

    print(f"\n  DRAWDOWN PERIODEN:")
    print(f"  {'-'*50}")
    print(f"  Anzahl DD-Perioden:    {dd_stats['num_periods']}")
    print(f"  Median Period DD:      {dd_stats['median_period_dd']:.2f}%")
    print(f"  Mean Period DD:        {dd_stats['mean_period_dd']:.2f}%")
    print(f"  Zeit in Drawdown:      {dd_stats['time_in_dd']:.1f}%")

    # Percentiles
    negative_dds = dd_stats['all_drawdowns'][dd_stats['all_drawdowns'] < 0]
    if len(negative_dds) > 0:
        print(f"\n  DRAWDOWN PERZENTILE (waehrend Drawdown):")
        print(f"  {'-'*50}")
        for p in [10, 25, 50, 75, 90, 95, 99]:
            val = np.percentile(negative_dds, 100-p)
            print(f"  {p}% der Zeit DD besser als:  {val:.2f}%")

    print("\n" + "=" * 70)
    print("  INTERPRETATION")
    print("=" * 70)
    print()
    print(f"  - Max DD ({dd_stats['max_dd']:.1f}%): Schlimmster Fall, trat nur 1x auf")
    print(f"  - Median DD ({dd_stats['median_dd']:.1f}%): Typischer Drawdown-Level")
    print(f"  - Die Strategie war {dd_stats['time_in_dd']:.1f}% der Zeit im Drawdown")
    print(f"  - Es gab {dd_stats['num_periods']} separate Drawdown-Perioden")
    print()

    # Top 5 worst drawdown periods
    if dd_stats['dd_periods']:
        sorted_periods = sorted(dd_stats['dd_periods'])
        print(f"  TOP 5 SCHLIMMSTE DRAWDOWN-PERIODEN:")
        print(f"  {'-'*50}")
        for i, dd in enumerate(sorted_periods[:5], 1):
            print(f"  {i}. {dd:.2f}%")
    print()


if __name__ == "__main__":
    main()
