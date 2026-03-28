"""
FAIRE PAAR-SELEKTION - NUR BASIEREND AUF IS-DATEN
====================================================
Verschiedene IS-Filter testen und deren OOS-Performance vergleichen.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from test_old_strat_all_pairs import run_old_strategy, ALL_28_PAIRS
from data.loader import load_all_pairs
from test_rsi_confirmation import calc_metrics

IS_START = '2010-01-01'
IS_END = '2018-12-31'
OOS_START = '2019-01-01'
OOS_END = '2025-12-31'

print("=" * 115)
print("  FAIRE PAAR-SELEKTION (nur IS-Daten fuer Auswahl)")
print("  ALMA(50) + Stochastic Crossover + WAE | 1.5% Risk | 1.5 ATR SL")
print("=" * 115)

print("\n  Lade Daten...")
all_pairs = load_all_pairs('data')

# Schritt 1: IS-Ergebnisse fuer alle 28 Paare sammeln
print("\n  Berechne IS-Ergebnisse fuer alle 28 Paare...")
pair_data = []
for pair in ALL_28_PAIRS:
    if pair not in all_pairs:
        continue
    pdata = {pair: all_pairs[pair]}
    is_t, is_eq, is_cap = run_old_strategy(pdata, IS_START, IS_END)
    oos_t, oos_eq, oos_cap = run_old_strategy(pdata, OOS_START, OOS_END)
    is_m = calc_metrics(is_t, is_eq, is_cap)
    oos_m = calc_metrics(oos_t, oos_eq, oos_cap)
    pair_data.append({
        'pair': pair,
        'is_cagr': is_m['cagr'], 'is_pf': is_m['profit_factor'],
        'is_wr': is_m['win_rate'], 'is_dd': is_m['max_drawdown'],
        'is_tr': is_m['total_trades'],
        'oos_cagr': oos_m['cagr'], 'oos_pf': oos_m['profit_factor'],
        'oos_wr': oos_m['win_rate'], 'oos_dd': oos_m['max_drawdown'],
        'oos_tr': oos_m['total_trades'],
    })

# Sortiert nach IS CAGR
pair_data.sort(key=lambda x: x['is_cagr'], reverse=True)

print(f"\n  {'Pair':<10} | {'IS CAGR':>8} {'IS PF':>6} {'IS WR':>6} {'IS DD':>7} | "
      f"{'OOS CAGR':>9} {'OOS PF':>7} {'OOS WR':>7} | IS-Filter")
print(f"  {'-'*10} | {'-'*8} {'-'*6} {'-'*6} {'-'*7} | "
      f"{'-'*9} {'-'*7} {'-'*7} | ---------")

for p in pair_data:
    # Welche Filter wuerde dieses Paar bestehen?
    filters = []
    if p['is_cagr'] > 0:
        filters.append('A')
    if p['is_cagr'] > 0 and p['is_pf'] >= 1.15:
        filters.append('B')
    if p['is_cagr'] >= 1.0 and p['is_pf'] >= 1.15 and p['is_wr'] >= 45:
        filters.append('C')
    fstr = ','.join(filters) if filters else '-'

    oos_mark = '+' if p['oos_cagr'] > 0 else ' '
    print(f"  {p['pair']:<10} | {p['is_cagr']:>7.1f}% {p['is_pf']:>6.2f} {p['is_wr']:>5.1f}% {p['is_dd']:>6.1f}% | "
          f"{p['oos_cagr']:>8.1f}% {p['oos_pf']:>7.2f} {p['oos_wr']:>6.1f}% | {fstr} {oos_mark}")

# Filter-Definitionen
filters = {
    'A': ('IS CAGR > 0%',
          [p['pair'] for p in pair_data if p['is_cagr'] > 0]),
    'B': ('IS CAGR > 0% + PF >= 1.15',
          [p['pair'] for p in pair_data if p['is_cagr'] > 0 and p['is_pf'] >= 1.15]),
    'C': ('IS CAGR >= 1% + PF >= 1.15 + WR >= 45%',
          [p['pair'] for p in pair_data if p['is_cagr'] >= 1.0 and p['is_pf'] >= 1.15 and p['is_wr'] >= 45]),
}

print(f"\n\n  === PORTFOLIO-VERGLEICH VERSCHIEDENER IS-FILTER ===")
print(f"  {'Filter':<5} {'Kriterien':<35} {'N':>3} | {'IS CAGR':>8} {'IS DD':>7} {'IS PF':>6} | "
      f"{'OOS CAGR':>9} {'OOS DD':>7} {'OOS PF':>7} {'OOS WR':>7}")
print(f"  {'-'*5} {'-'*35} {'-'*3} | {'-'*8} {'-'*7} {'-'*6} | "
      f"{'-'*9} {'-'*7} {'-'*7} {'-'*7}")

# Alle 28 zuerst
all_p = {p: all_pairs[p] for p in ALL_28_PAIRS if p in all_pairs}
is_t, is_eq, is_cap = run_old_strategy(all_p, IS_START, IS_END)
oos_t, oos_eq, oos_cap = run_old_strategy(all_p, OOS_START, OOS_END)
is_m = calc_metrics(is_t, is_eq, is_cap)
oos_m = calc_metrics(oos_t, oos_eq, oos_cap)
print(f"  {'ALL':<5} {'Alle 28 Paare':<35} {28:>3} | {is_m['cagr']:>7.1f}% {is_m['max_drawdown']:>6.1f}% {is_m['profit_factor']:>6.2f} | "
      f"{oos_m['cagr']:>8.1f}% {oos_m['max_drawdown']:>6.1f}% {oos_m['profit_factor']:>7.2f} {oos_m['win_rate']:>6.1f}%")

for fname, (desc, pairs) in filters.items():
    fp = {p: all_pairs[p] for p in pairs}
    is_t, is_eq, is_cap = run_old_strategy(fp, IS_START, IS_END)
    oos_t, oos_eq, oos_cap = run_old_strategy(fp, OOS_START, OOS_END)
    is_m = calc_metrics(is_t, is_eq, is_cap)
    oos_m = calc_metrics(oos_t, oos_eq, oos_cap)
    print(f"  {fname:<5} {desc:<35} {len(pairs):>3} | {is_m['cagr']:>7.1f}% {is_m['max_drawdown']:>6.1f}% {is_m['profit_factor']:>6.2f} | "
          f"{oos_m['cagr']:>8.1f}% {oos_m['max_drawdown']:>6.1f}% {oos_m['profit_factor']:>7.2f} {oos_m['win_rate']:>6.1f}%")

# Welche Paare sind in jedem Filter?
print(f"\n\n  === PAARE PRO FILTER ===")
for fname, (desc, pairs) in filters.items():
    oos_results = [p for p in pair_data if p['pair'] in pairs]
    oos_pos = sum(1 for p in oos_results if p['oos_cagr'] > 0)
    oos_neg = sum(1 for p in oos_results if p['oos_cagr'] <= 0)
    print(f"  {fname}: {desc}")
    print(f"     {len(pairs)} Paare: {', '.join(sorted(pairs))}")
    print(f"     Davon OOS+: {oos_pos}, OOS-: {oos_neg}")
    print()
