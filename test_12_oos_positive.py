"""Test nur die 12 OOS-positiven Paare."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from test_old_strat_all_pairs import run_old_strategy
from data.loader import load_all_pairs
from test_rsi_confirmation import calc_metrics

IS_START = '2010-01-01'
IS_END = '2018-12-31'
OOS_START = '2019-01-01'
OOS_END = '2025-12-31'

PAIRS_12 = sorted(['NZDUSD', 'GBPJPY', 'AUDJPY', 'GBPCHF', 'GBPCAD', 'NZDCAD',
                    'EURCHF', 'AUDUSD', 'EURAUD', 'AUDNZD', 'USDCAD', 'AUDCHF'])

print("Lade Daten...")
all_pairs = load_all_pairs('data')

print(f"\n12 OOS-positive Paare: {PAIRS_12}")
print()
hdr = f"  {'Pair':<10} | {'IS Tr':>5} {'IS WR':>6} {'IS PF':>6} {'IS CAGR':>8} {'IS DD':>7} | {'OOS Tr':>6} {'OOS WR':>7} {'OOS PF':>7} {'OOS CAGR':>9} {'OOS DD':>7}"
print(hdr)
print(f"  {'-'*10} | {'-'*5} {'-'*6} {'-'*6} {'-'*8} {'-'*7} | {'-'*6} {'-'*7} {'-'*7} {'-'*9} {'-'*7}")

for pair in PAIRS_12:
    pdata = {pair: all_pairs[pair]}
    is_t, is_eq, is_cap = run_old_strategy(pdata, IS_START, IS_END)
    oos_t, oos_eq, oos_cap = run_old_strategy(pdata, OOS_START, OOS_END)
    is_m = calc_metrics(is_t, is_eq, is_cap)
    oos_m = calc_metrics(oos_t, oos_eq, oos_cap)
    print(f"  {pair:<10} | {is_m['total_trades']:>5} {is_m['win_rate']:>5.1f}% {is_m['profit_factor']:>6.2f} "
          f"{is_m['cagr']:>7.1f}% {is_m['max_drawdown']:>6.1f}% | "
          f"{oos_m['total_trades']:>6} {oos_m['win_rate']:>6.1f}% {oos_m['profit_factor']:>7.2f} "
          f"{oos_m['cagr']:>8.1f}% {oos_m['max_drawdown']:>6.1f}%")

# Portfolio
print("\n  === PORTFOLIO (12 OOS-positive Paare) ===")
p12 = {p: all_pairs[p] for p in PAIRS_12}

is_t, is_eq, is_cap = run_old_strategy(p12, IS_START, IS_END)
oos_t, oos_eq, oos_cap = run_old_strategy(p12, OOS_START, OOS_END)
is_m = calc_metrics(is_t, is_eq, is_cap)
oos_m = calc_metrics(oos_t, oos_eq, oos_cap)

print(f"  IS:  {is_m['total_trades']} Trades, CAGR={is_m['cagr']:.1f}%, DD={is_m['max_drawdown']:.1f}%, "
      f"WR={is_m['win_rate']:.1f}%, PF={is_m['profit_factor']:.2f}")
print(f"  OOS: {oos_m['total_trades']} Trades, CAGR={oos_m['cagr']:.1f}%, DD={oos_m['max_drawdown']:.1f}%, "
      f"WR={oos_m['win_rate']:.1f}%, PF={oos_m['profit_factor']:.2f}")
fk_is = is_m['final_capital']
fk_oos = oos_m['final_capital']
print(f"  IS  Endkapital: ${fk_is:,.0f}")
print(f"  OOS Endkapital: ${fk_oos:,.0f}")
