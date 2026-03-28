"""Pro-Paar Detail für beste Risk Grid Kombi: SL=2.0, TP=1.0, Trail=3.0"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from test_risk_grid import prepare_data, fast_backtest, PAIRS, IS_START, IS_END, OOS_START, OOS_END
from test_rsi_confirmation import calc_metrics

def main():
    prepared, all_dates, date_idx_maps, baseline, volume = prepare_data()

    sl, tp, trail, risk = 2.0, 1.0, 3.0, 0.02

    print(f"\n  === PRO-PAAR ERGEBNIS (SL={sl}, TP={tp}, Trail={trail}) ===")
    print(f"  {'Pair':<10} | {'IS Tr':>5} {'IS WR':>6} {'IS CAGR':>8} {'IS DD':>7} | "
          f"{'OOS Tr':>6} {'OOS WR':>7} {'OOS CAGR':>9} {'OOS DD':>7}")
    print(f"  {'-'*10} | {'-'*5} {'-'*6} {'-'*8} {'-'*7} | {'-'*6} {'-'*7} {'-'*9} {'-'*7}")

    for pair in PAIRS:
        pair_prep = {pair: prepared[pair]}
        pair_dim = {pair: date_idx_maps[pair]}
        is_t, is_eq, is_cap = fast_backtest(
            pair_prep, all_dates, pair_dim, baseline, volume,
            IS_START, IS_END, sl, tp, trail, risk)
        oos_t, oos_eq, oos_cap = fast_backtest(
            pair_prep, all_dates, pair_dim, baseline, volume,
            OOS_START, OOS_END, sl, tp, trail, risk)
        is_m = calc_metrics(is_t, is_eq, is_cap)
        oos_m = calc_metrics(oos_t, oos_eq, oos_cap)

        print(f"  {pair:<10} | {is_m['total_trades']:>5} {is_m['win_rate']:>5.1f}% {is_m['cagr']:>7.1f}% {is_m['max_drawdown']:>6.1f}% | "
              f"{oos_m['total_trades']:>6} {oos_m['win_rate']:>6.1f}% {oos_m['cagr']:>8.1f}% {oos_m['max_drawdown']:>6.1f}%")

if __name__ == "__main__":
    main()
