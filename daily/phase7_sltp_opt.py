"""
Phase 7b: SL/TP Optimization Grid

Tests all SL/TP combinations with the full system.

Usage:
    python -u -m daily.phase7_sltp_opt
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from data.loader import load_all_pairs, validate_data
from daily.config import DailyConfig
from daily.phase7_full_system import run_full_system

def main():
    print("Loading daily data...", flush=True)
    pairs_data = load_all_pairs("data")
    pairs_data = validate_data(pairs_data)
    print(f"Loaded {len(pairs_data)} pairs\n", flush=True)

    sl_values = [0.50, 0.75, 1.00, 1.25, 1.50, 2.00, 2.50]
    tp_values = [0.50, 0.75, 1.00, 1.25, 1.50, 2.00]

    results = []

    total = len(sl_values) * len(tp_values)
    i = 0
    for sl in sl_values:
        for tp in tp_values:
            i += 1
            config = DailyConfig()
            config.SL_ATR = sl
            config.TP_ATR = tp

            r = run_full_system(pairs_data, config,
                                use_correlation=True, use_partial=True, use_trailing=True)

            if r['trades'] > 0:
                results.append((sl, tp, r))
                print(f"[{i}/{total}] SL={sl:.2f} TP={tp:.2f} -> "
                      f"Trades={r['trades']:>5} WR={r['wr']:>5.1f}% PF={r['pf']:>5.3f} "
                      f"CAGR={r['cagr']:>+7.2f}% MaxDD={r['max_dd']:>7.2f}% "
                      f"Final=${r['final_capital']:>10,.0f}", flush=True)

    # Sort by CAGR
    results.sort(key=lambda x: x[2]['cagr'], reverse=True)

    print()
    print("=" * 140)
    print("  SL/TP OPTIMIZATION | Full System: Metro + Stoch + Kijun(26) + Chandelier + ATRVol")
    print("  Partial Close 50% at TP | Trailing 2.0 ATR | Correlation Filter | 2% Risk")
    print("=" * 140)
    print(f"  {'SL':>5} {'TP':>5} {'R:R':>7} {'WR%':>7} {'PF':>7} {'CAGR%':>8} "
          f"{'MaxDD%':>8} {'C/D':>6} {'Final$':>12} {'Trades':>7} {'Tr/Yr':>7}")
    print("  " + "-" * 136)

    for sl, tp, r in results:
        rr = tp / sl
        cd = abs(r['cagr'] / r['max_dd']) if r['max_dd'] != 0 else 0
        print(f"  {sl:>5.2f} {tp:>5.2f} {rr:>6.2f}x {r['wr']:>6.1f}% {r['pf']:>7.3f} "
              f"{r['cagr']:>+7.2f}% {r['max_dd']:>7.2f}% {cd:>6.2f} "
              f"{r['final_capital']:>12,.0f} {r['trades']:>7} {r['tpy']:>7.1f}")

    print("=" * 140)

    # Best by criteria
    print()
    best_cagr = max(results, key=lambda x: x[2]['cagr'])
    best_pf = max(results, key=lambda x: x[2]['pf'])
    best_cd = max(results, key=lambda x: abs(x[2]['cagr']/x[2]['max_dd']) if x[2]['max_dd'] != 0 else 0)
    best_dd = max(results, key=lambda x: x[2]['max_dd'])

    print(f"  Best CAGR:    SL={best_cagr[0]:.2f} TP={best_cagr[1]:.2f} -> "
          f"CAGR={best_cagr[2]['cagr']:+.2f}%, DD={best_cagr[2]['max_dd']:.2f}%")
    print(f"  Best PF:      SL={best_pf[0]:.2f} TP={best_pf[1]:.2f} -> "
          f"PF={best_pf[2]['pf']:.3f}, CAGR={best_pf[2]['cagr']:+.2f}%")
    print(f"  Best CAGR/DD: SL={best_cd[0]:.2f} TP={best_cd[1]:.2f} -> "
          f"C/D={abs(best_cd[2]['cagr']/best_cd[2]['max_dd']):.2f}, CAGR={best_cd[2]['cagr']:+.2f}%")
    print(f"  Best MaxDD:   SL={best_dd[0]:.2f} TP={best_dd[1]:.2f} -> "
          f"DD={best_dd[2]['max_dd']:.2f}%, CAGR={best_dd[2]['cagr']:+.2f}%")


if __name__ == "__main__":
    main()
