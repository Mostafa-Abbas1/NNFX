"""Kostenanalyse: Welcher Forex Account-Typ ist optimal fuer unsere Strategie?"""
import pandas as pd
import numpy as np

df = pd.read_csv('results/ALMA70_CCI20_Stoch1435_WAE_Pending7d_DDThrottle/alle_trades.csv', sep=';')

# IC Markets Raw Spread (ECN) - avg spreads in pips
raw_spreads = {
    'AUDCAD': 0.68, 'AUDJPY': 0.50, 'AUDNZD': 0.77, 'AUDUSD': 0.02,
    'CADCHF': 0.58, 'CADJPY': 0.48, 'EURAUD': 0.80, 'EURCAD': 0.74,
    'EURGBP': 0.27, 'EURNZD': 1.32, 'EURUSD': 0.01, 'GBPCAD': 1.12,
    'GBPCHF': 1.10, 'GBPJPY': 0.82, 'GBPNZD': 1.98, 'NZDCAD': 1.04,
    'NZDJPY': 0.60, 'NZDUSD': 0.38, 'USDCAD': 0.04, 'USDCHF': 0.09,
}

# Swap rates per standard lot per night (USD) - Switch Markets data
swap_long = {
    'AUDCAD': 3.70, 'AUDJPY': 9.12, 'AUDNZD': 5.45, 'AUDUSD': 0.98,
    'CADCHF': 2.66, 'CADJPY': 4.57, 'EURAUD': -14.70, 'EURCAD': -3.73,
    'EURGBP': -7.05, 'EURNZD': -6.44, 'EURUSD': -9.25, 'GBPCAD': 7.02,
    'GBPCHF': 4.16, 'GBPJPY': 11.84, 'GBPNZD': 6.95, 'NZDCAD': -0.73,
    'NZDJPY': 4.72, 'NZDUSD': -3.18, 'USDCAD': 5.76, 'USDCHF': 4.98,
}
swap_short = {
    'AUDCAD': -7.67, 'AUDJPY': -14.54, 'AUDNZD': -10.45, 'AUDUSD': -3.39,
    'CADCHF': -4.80, 'CADJPY': -8.53, 'EURAUD': 8.29, 'EURCAD': -1.83,
    'EURGBP': 4.13, 'EURNZD': -0.30, 'EURUSD': 5.28, 'GBPCAD': -14.15,
    'GBPCHF': -16.54, 'GBPJPY': -27.43, 'GBPNZD': -14.57, 'NZDCAD': -2.43,
    'NZDJPY': -7.84, 'NZDUSD': 1.15, 'USDCAD': -8.98, 'USDCHF': -13.53,
}

# Approximate pip values per standard lot (USD)
pip_values = {
    'AUDCAD': 7.30, 'AUDJPY': 6.60, 'AUDNZD': 5.70, 'AUDUSD': 10.00,
    'CADCHF': 11.00, 'CADJPY': 6.60, 'EURAUD': 6.40, 'EURCAD': 7.30,
    'EURGBP': 12.50, 'EURNZD': 5.70, 'EURUSD': 10.00, 'GBPCAD': 7.30,
    'GBPCHF': 11.00, 'GBPJPY': 6.60, 'GBPNZD': 5.70, 'NZDCAD': 7.30,
    'NZDJPY': 6.60, 'NZDUSD': 10.00, 'USDCAD': 7.30, 'USDCHF': 11.00,
}

ECN_COMM = 7.0   # $7 round trip per standard lot
STD_COMM = 0.0

print('=' * 100)
print('  KOSTENANALYSE: FOREX ACCOUNT-TYPEN FUER UNSERE STRATEGIE')
print('  Strategie: 4330 Trades, 271/Jahr, Avg Haltezeit 3.8d, 78.6% BE Exits')
print('=' * 100)

# === 1. SPREAD COSTS ===
print('\n  1. SPREAD-KOSTEN PRO TRADE (Entry + Exit = 2x Spread)')
print('  ' + '-' * 90)
print(f"  {'Pair':>8s}  {'Raw Spr':>8s}  {'Std Spr':>8s}  {'Raw $/lot':>10s}  {'Std $/lot':>10s}  {'Trades':>6s}")
print('  ' + '-' * 90)

total_raw_cost = 0
total_std_cost = 0

for pair in sorted(raw_spreads.keys()):
    pair_df = df[df['pair'] == pair]
    n = len(pair_df)
    rs = raw_spreads[pair]
    ss = rs + 1.0  # Standard = raw + ~1 pip markup
    pv = pip_values[pair]
    raw_cost = 2 * rs * pv  # entry + exit
    std_cost = 2 * ss * pv
    total_raw_cost += raw_cost * n
    total_std_cost += std_cost * n
    print(f"  {pair:>8s}  {rs:>7.2f}p  {ss:>7.2f}p  {raw_cost:>9.2f}$  {std_cost:>9.2f}$  {n:>6d}")

avg_raw = total_raw_cost / len(df)
avg_std = total_std_cost / len(df)
print('  ' + '-' * 90)
print(f"  {'GEWICHTET':>8s}  {'':>8s}  {'':>8s}  {avg_raw:>9.2f}$  {avg_std:>9.2f}$  {len(df):>6d}")

# === 2. SWAP COSTS ===
print('\n\n  2. SWAP-KOSTEN (Uebernacht-Gebuehren pro Standard-Lot)')
print('  ' + '-' * 90)

total_swap_cost = 0
total_swap_earn = 0
swap_nights_total = 0

for _, trade in df.iterrows():
    pair = trade['pair']
    nights = max(0, trade['holding_days'] - 1)
    if nights == 0:
        continue
    # Wednesday triple swap approximation: multiply by 7/5
    effective_nights = nights * (7.0 / 5.0)
    swap_nights_total += effective_nights

    if trade['direction'] == 'LONG':
        swap = swap_long[pair]
    else:
        swap = swap_short[pair]

    cost = swap * effective_nights
    if cost < 0:
        total_swap_cost += abs(cost)
    else:
        total_swap_earn += cost

net_swap = total_swap_earn - total_swap_cost
avg_swap_net = net_swap / len(df)

print(f"  Total Swap-Kosten (negativ):  {total_swap_cost:>12,.0f}$ (ueber alle {len(df)} Trades)")
print(f"  Total Swap-Einnahmen (pos.):  {total_swap_earn:>12,.0f}$")
print(f"  Netto Swap:                   {net_swap:>+12,.0f}$")
print(f"  Avg Netto Swap/Trade:         {avg_swap_net:>+11.2f}$/Lot")
print(f"  Total Uebernachtungen:        {swap_nights_total:>11,.0f} (inkl. Weekend-Charge)")

# === 3. ACCOUNT COMPARISON ===
print('\n\n  3. GESAMTKOSTEN-VERGLEICH PRO TRADE (pro Standard-Lot)')
print('  ' + '=' * 90)

ecn_per = avg_raw + ECN_COMM
std_per = avg_std
swap_cost_per = abs(avg_swap_net) if avg_swap_net < 0 else 0
swap_earn_per = avg_swap_net if avg_swap_net > 0 else 0

# Swap-free: no swap, but typically wider spread or admin fee
# IC Markets swap-free: same spread, but admin fee after grace period
swapfree_admin = 2.0  # estimated avg admin fee per trade (most trades <5d)

print(f"\n  {'Kostenart':>25s} | {'ECN Raw':>12s} | {'Standard':>12s} | {'Swap-Free ECN':>14s}")
print(f"  {'-'*25} | {'-'*12} | {'-'*12} | {'-'*14}")
print(f"  {'Spread (2x)':>25s} | {avg_raw:>11.2f}$ | {avg_std:>11.2f}$ | {avg_raw:>13.2f}$")
print(f"  {'Commission':>25s} | {ECN_COMM:>11.2f}$ | {0:>11.2f}$ | {ECN_COMM:>13.2f}$")
print(f"  {'Swap (netto)':>25s} | {avg_swap_net:>+11.2f}$ | {avg_swap_net:>+11.2f}$ | {0:>13.2f}$")
print(f"  {'Admin Fee (swap-free)':>25s} | {0:>11.2f}$ | {0:>11.2f}$ | {swapfree_admin:>13.2f}$")
print(f"  {'-'*25} | {'-'*12} | {'-'*12} | {'-'*14}")

ecn_total = avg_raw + ECN_COMM + abs(avg_swap_net)
std_total = avg_std + abs(avg_swap_net)
sf_total = avg_raw + ECN_COMM + swapfree_admin

print(f"  {'TOTAL pro Trade':>25s} | {ecn_total:>11.2f}$ | {std_total:>11.2f}$ | {sf_total:>13.2f}$")
print(f"  {'TOTAL 271 Trades/Jahr':>25s} | {ecn_total*271:>11,.0f}$ | {std_total*271:>11,.0f}$ | {sf_total*271:>13,.0f}$")

# === 4. IMPACT ON STRATEGY ===
print('\n\n  4. IMPACT AUF STRATEGIE-PROFITABILITAET')
print('  ' + '=' * 90)
print('\n  Szenario: 10.000$ Konto, 2% Risk, Positionsgroesse ~0.10-0.15 Lots')
print()

for lot_size in [0.10, 0.15]:
    print(f"  --- Positionsgroesse: {lot_size} Standard-Lots ---")
    # Avg profit per trade: 0.268% of capital = $26.80 on 10k
    avg_profit = 26.80

    for label, cost_lot in [('ECN Raw', ecn_total), ('Standard', std_total), ('Swap-Free ECN', sf_total)]:
        cost_trade = cost_lot * lot_size
        yearly_cost = cost_trade * 271
        profit_after = avg_profit - cost_trade
        pct_eaten = cost_trade / avg_profit * 100
        yearly_net = profit_after * 271
        print(f"    {label:>15s}: Kosten {cost_trade:>6.2f}$/Tr ({pct_eaten:>4.1f}% vom Profit)  "
              f"Netto: {profit_after:>6.2f}$/Tr  Jahr: {yearly_net:>+9,.0f}$  "
              f"Kosten/Jahr: {yearly_cost:>6,.0f}$")
    print()

# === 5. SWAP-FREE GRACE PERIOD ===
print('\n  5. SWAP-FREE GRACE PERIOD ANALYSE')
print('  ' + '-' * 90)
print('  Die meisten Swap-Free Accounts haben eine Karenzzeit (3-10 Tage)')
print('  ohne Gebuehren. Danach fallen Admin-Fees an.\n')

for grace in [1, 2, 3, 5, 7, 10]:
    within = (df['holding_days'] <= grace).sum()
    pct = within / len(df) * 100
    status = 'PERFEKT' if pct > 95 else ('GUT' if pct > 85 else 'OK')
    print(f"    Trades <= {grace:>2d} Tage: {within:>5d} / {len(df)} ({pct:>5.1f}%) -> {status}")

# === 6. EMPFEHLUNG ===
print('\n\n  6. EMPFEHLUNG')
print('  ' + '=' * 90)

best = min([('ECN Raw', ecn_total), ('Standard', std_total), ('Swap-Free ECN', sf_total)],
           key=lambda x: x[1])

print(f"\n  BESTER ACCOUNT-TYP: {best[0]} ({best[1]:.2f}$/Lot/Trade)")
print()
print('  Begruendung:')
if best[0] == 'ECN Raw':
    print('  - Niedrigste Spreads (0.0-0.8 pips avg)')
    print('  - Commission von $7/Lot ist transparent und fest')
    print('  - Swap-Kosten sind bei unserer kurzen Haltezeit (3.8d avg) gering')
    print('  - Positive Swaps gleichen negative teilweise aus')
elif best[0] == 'Swap-Free ECN':
    print('  - Keine Uebernacht-Kosten (wichtig bei vielen kurzlebigen Trades)')
    print('  - 92% unserer Trades sind <= 5 Tage (innerhalb Grace Period)')
    print('  - Raw Spreads + Commission, aber keine Swap-Ueberraschungen')
    print('  - Ideal fuer unsere Strategie mit 78.6% BE Exits')
print()
print('  Warnung zu Standard-Accounts:')
print('  - Die breiteren Spreads (+1 pip) kosten uns deutlich mehr')
print('  - Bei 4330 Trades * extra Spread-Kosten summiert sich das')
