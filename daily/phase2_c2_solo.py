"""
Phase 2: C2 Solo Screening - JahidHasan Testing Protocol

C2 philosophy: PREVENT bad trades, not find good ones.
- Should be SLOWER than C1
- From a DIFFERENT indicator family
- Overlay/histogram or zero-cross

Same rules as Phase 1:
- ONLY C2 decides entry (signal flip = entry)
- SL = 1.5 x ATR(14), TP = 1.0 x ATR(14)
- Exit ONLY via SL or TP
- KNOCKOUT: Win Rate < 45%

Usage:
    python -m daily.phase2_c2_solo
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from indicators.confirmations import Stochastic
from data.loader import load_all_pairs, validate_data
from daily.config import DailyConfig
from daily.phase1_c1_solo import run_solo_c1, print_comparison, BENCHMARK_PAIRS
from daily.indicators_c1 import UF2018, Metro
from daily.indicators_c2 import (
    Coral, MACD4C, MetroSlow, HalfTrendC2, UF2018Slow
)


def main():
    print("Loading daily data...")
    pairs_data = load_all_pairs("data")
    pairs_data = validate_data(pairs_data)
    print(f"Loaded {len(pairs_data)} pairs\n")

    config = DailyConfig()

    # C2 candidates
    indicators = [
        ("Stochastic(14,3,5)", Stochastic(k_period=14, d_period=3, smooth=5)),
        ("UF2018-Slow(20)", UF2018Slow(period=20)),
        ("UF2018-Slow(30)", UF2018Slow(period=30)),
        ("Coral(21)", Coral(period=21, cd=0.4)),
        ("Coral(35)", Coral(period=35, cd=0.4)),
        ("HalfTrend(2)", HalfTrendC2(amplitude=2)),
        ("HalfTrend(3)", HalfTrendC2(amplitude=3)),
        ("MACD4C(12/26/9)", MACD4C(fast=12, slow=26, signal=9)),
        ("MACD4C(19/39/9)", MACD4C(fast=19, slow=39, signal=9)),
        ("MetroSlow(14/28)", MetroSlow(fast_period=14, slow_period=28)),
        ("MetroSlow(21/42)", MetroSlow(fast_period=21, slow_period=42)),
    ]

    results = []
    for name, indicator in indicators:
        print(f"Testing {name}...")
        res = run_solo_c1(pairs_data, indicator, config)
        results.append((name, res))
        print(f"  -> {res['total_trades']} trades, WR={res['win_rate']:.1f}%, "
              f"PF={res['profit_factor']:.2f}, TOJO={res['tojo_score']:.1f}")

    # Print with Phase 2 header
    print("\n" + "=" * 130)
    print("  PHASE 2: C2 SOLO SCREENING - JahidHasan Protocol")
    print("  C2 = Filter (prevent bad trades) | SLOWER than C1 | DIFFERENT family")
    print("  SL=1.5 ATR | TP=1.0 ATR | KNOCKOUT < 45% WR")
    print("=" * 130)

    # Header
    header = f"  {'Indicator':<22}"
    for bp in BENCHMARK_PAIRS:
        header += f" {bp:>8}"
    header += f" {'AvgWR':>8} {'Trades':>7} {'Tr/Yr':>7} {'PF':>7} {'TOJO':>8} {'Status':>10}"
    print(header)
    print("  " + "-" * 126)

    sorted_results = sorted(results, key=lambda x: x[1].get('tojo_score', 0), reverse=True)

    for name, res in sorted_results:
        if res['total_trades'] == 0:
            print(f"  {name:<22} {'NO TRADES':>60}")
            continue

        row = f"  {name:<22}"
        for bp in BENCHMARK_PAIRS:
            if bp in res['by_pair']:
                wr = res['by_pair'][bp]['win_rate']
                row += f" {wr:>7.1f}%"
            else:
                row += f" {'N/A':>8}"

        avg_wr = res['win_rate']
        status = "PASS" if avg_wr >= 45 else "KNOCKOUT"

        row += f" {avg_wr:>7.1f}%"
        row += f" {res['total_trades']:>7}"
        row += f" {res['trades_per_year']:>7.1f}"
        row += f" {res['profit_factor']:>7.2f}"
        row += f" {res['tojo_score']:>8.1f}"
        row += f" {status:>10}"
        print(row)

    print("=" * 130)

    # Detailed per-pair
    print("\n\nDETAILED PER-PAIR RESULTS:")
    print("=" * 130)

    for name, res in sorted_results:
        if res['total_trades'] == 0:
            continue

        print(f"\n  {name}")
        print(f"  {'Pair':<10} {'Trades':>7} {'Wins':>6} {'WR%':>7} {'Tr/Yr':>7} "
              f"{'GP_Pips':>10} {'GL_Pips':>10} {'Net_Pips':>10} {'PF':>7}")
        print(f"  {'-'*10} {'-'*7} {'-'*6} {'-'*7} {'-'*7} {'-'*10} {'-'*10} {'-'*10} {'-'*7}")

        pairs_sorted = sorted(res['by_pair'].items(),
                              key=lambda x: x[1]['win_rate'], reverse=True)
        for pair, ps in pairs_sorted:
            gp = ps['gross_profit_pips']
            gl = ps['gross_loss_pips']
            net = gp - gl
            pf = gp / gl if gl > 0 else float('inf')
            print(f"  {pair:<10} {ps['trades']:>7} {ps['wins']:>6} {ps['win_rate']:>6.1f}% "
                  f"{ps['trades_per_year']:>7.1f} {gp:>10.1f} {gl:>10.1f} {net:>10.1f} {pf:>7.2f}")

    print("\n" + "=" * 130)

    return results


if __name__ == "__main__":
    main()
