"""Realistische CAGR nach Abzug von Swap-Free ECN Kosten."""
import pandas as pd
import numpy as np

df = pd.read_csv('results/ALMA70_CCI20_Stoch1435_WAE_Pending7d_DDThrottle/alle_trades.csv', sep=';')

raw_spreads = {
    'AUDCAD': 0.68, 'AUDJPY': 0.50, 'AUDNZD': 0.77, 'AUDUSD': 0.02,
    'CADCHF': 0.58, 'CADJPY': 0.48, 'EURAUD': 0.80, 'EURCAD': 0.74,
    'EURGBP': 0.27, 'EURNZD': 1.32, 'EURUSD': 0.01, 'GBPCAD': 1.12,
    'GBPCHF': 1.10, 'GBPJPY': 0.82, 'GBPNZD': 1.98, 'NZDCAD': 1.04,
    'NZDJPY': 0.60, 'NZDUSD': 0.38, 'USDCAD': 0.04, 'USDCHF': 0.09,
}
pip_values = {
    'AUDCAD': 7.30, 'AUDJPY': 6.60, 'AUDNZD': 5.70, 'AUDUSD': 10.00,
    'CADCHF': 11.00, 'CADJPY': 6.60, 'EURAUD': 6.40, 'EURCAD': 7.30,
    'EURGBP': 12.50, 'EURNZD': 5.70, 'EURUSD': 10.00, 'GBPCAD': 7.30,
    'GBPCHF': 11.00, 'GBPJPY': 6.60, 'GBPNZD': 5.70, 'NZDCAD': 7.30,
    'NZDJPY': 6.60, 'NZDUSD': 10.00, 'USDCAD': 7.30, 'USDCHF': 11.00,
}

spread_costs = {pair: 2 * raw_spreads[pair] * pip_values[pair] for pair in raw_spreads}
ECN_COMM = 7.0


def get_sl_pips(pair, atr):
    if 'JPY' in pair:
        return atr * 1.5 * 100
    else:
        return atr * 1.5 * 10000


df_sorted = df.sort_values('entry_date').reset_index(drop=True)

cap_nc = 10000.0
cap_wc = 10000.0

yearly = {}

for _, trade in df_sorted.iterrows():
    pair = trade['pair']
    pnl_pct = trade['pnl_percent'] / 100.0
    risk_used = trade['risk_used'] / 100.0
    atr = trade['atr_at_entry']

    sl_pips = get_sl_pips(pair, atr)
    pv = pip_values[pair]

    # Lots for cost calculation (based on with-cost capital)
    lots = (cap_wc * risk_used) / (sl_pips * pv) if (sl_pips * pv) > 0 else 0

    # Cost
    total_cost_per_lot = spread_costs[pair] + ECN_COMM
    cost_pct = (total_cost_per_lot * lots) / cap_wc if cap_wc > 0 else 0

    # Apply
    cap_nc *= (1 + pnl_pct)
    cap_wc *= (1 + pnl_pct - cost_pct)

    exit_year = int(trade['exit_date'][:4]) if pd.notna(trade['exit_date']) and trade['exit_date'] else int(trade['entry_date'][:4])
    if exit_year not in yearly:
        yearly[exit_year] = {'nc': [], 'wc': [], 'nc_cap': cap_nc, 'wc_cap': cap_wc}
    yearly[exit_year]['nc_cap'] = cap_nc
    yearly[exit_year]['wc_cap'] = cap_wc

# Calculate yearly returns
years_list = sorted(yearly.keys())
prev_nc = 10000.0
prev_wc = 10000.0

print('=' * 100)
print('  REALISTISCHE RETURNS: NACH ABZUG VON SWAP-FREE ECN KOSTEN')
print('  (Raw Spread + $7/Lot Commission, kein Swap)')
print('=' * 100)

print()
print('  JAHR-FUER-JAHR:')
hdr = f"  {'Jahr':>6s} | {'Ohne Kosten':>14s} {'Return':>8s} | {'Mit Kosten':>14s} {'Return':>8s} | {'Diff':>6s} | Phase"
print(hdr)
print('  ' + '-' * 85)

for year in years_list:
    nc_end = yearly[year]['nc_cap']
    wc_end = yearly[year]['wc_cap']
    ret_nc = (nc_end / prev_nc - 1) * 100
    ret_wc = (wc_end / prev_wc - 1) * 100
    diff = ret_wc - ret_nc
    phase = 'IS' if year <= 2018 else 'OOS'
    print(f"  {year:>6d} | {nc_end:>14,.0f} {ret_nc:>+7.1f}% | {wc_end:>14,.0f} {ret_wc:>+7.1f}% | {diff:>+5.1f}% | {phase}")
    prev_nc = nc_end
    prev_wc = wc_end

# CAGR
cagr_nc = ((cap_nc / 10000) ** (1/16) - 1) * 100
cagr_wc = ((cap_wc / 10000) ** (1/16) - 1) * 100

nc_2018 = yearly[2018]['nc_cap']
wc_2018 = yearly[2018]['wc_cap']
is_cagr_nc = ((nc_2018 / 10000) ** (1/9) - 1) * 100
is_cagr_wc = ((wc_2018 / 10000) ** (1/9) - 1) * 100
oos_cagr_nc = ((cap_nc / nc_2018) ** (1/7) - 1) * 100
oos_cagr_wc = ((cap_wc / wc_2018) ** (1/7) - 1) * 100

print()
print()
print('  ZUSAMMENFASSUNG:')
print()
print(f"                        {'Ohne Kosten':>14s}   {'Swap-Free ECN':>14s}   {'Differenz':>10s}")
print(f"  {'-'*20}  {'-'*14}   {'-'*14}   {'-'*10}")
print(f"  {'IS CAGR (2010-18)':<20s}  {is_cagr_nc:>+13.1f}%   {is_cagr_wc:>+13.1f}%   {is_cagr_wc - is_cagr_nc:>+9.1f}%")
print(f"  {'OOS CAGR (2019-25)':<20s}  {oos_cagr_nc:>+13.1f}%   {oos_cagr_wc:>+13.1f}%   {oos_cagr_wc - oos_cagr_nc:>+9.1f}%")
print(f"  {'Gesamt CAGR':<20s}  {cagr_nc:>+13.1f}%   {cagr_wc:>+13.1f}%   {cagr_wc - cagr_nc:>+9.1f}%")
print(f"  {'Endkapital':<20s}  {cap_nc:>13,.0f}$   {cap_wc:>13,.0f}$   {cap_wc/cap_nc*100:>8.1f}%")
print()

# Cost as % of gross profit
total_gross = cap_nc - 10000
total_net = cap_wc - 10000
total_cost = total_gross - total_net
print(f"  Brutto-Gewinn:     {total_gross:>14,.0f}$")
print(f"  Trading-Kosten:    {total_cost:>14,.0f}$ ({total_cost/total_gross*100:.1f}% vom Brutto)")
print(f"  Netto-Gewinn:      {total_net:>14,.0f}$")
