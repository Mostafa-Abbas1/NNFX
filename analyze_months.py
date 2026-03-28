"""
Monats-/Saison-Analyse der NNFX Strategie
Welche Monate performen gut/schlecht? IS vs OOS aufgeteilt.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np

RESULTS_DIR = 'results/ALMA70_CCI20_Stoch1435_WAE_Pending7d_DDThrottle'

df = pd.read_csv(f'{RESULTS_DIR}/alle_trades.csv', sep=';')
df['entry_date'] = pd.to_datetime(df['entry_date'])
df['exit_date'] = pd.to_datetime(df['exit_date'])
df['entry_month'] = df['entry_date'].dt.month
df['entry_year'] = df['entry_date'].dt.year

MONTH_NAMES = {1:'Jan', 2:'Feb', 3:'Mrz', 4:'Apr', 5:'Mai', 6:'Jun',
               7:'Jul', 8:'Aug', 9:'Sep', 10:'Okt', 11:'Nov', 12:'Dez'}

def calc_month_stats(mdf):
    trades = len(mdf)
    if trades == 0:
        return None
    wins = len(mdf[mdf['pnl_percent'] > 0])
    losses = trades - wins
    wr = wins / trades * 100
    pnl = mdf['pnl_percent'].sum()
    avg_pnl = mdf['pnl_percent'].mean()
    win_pnls = mdf[mdf['pnl_percent'] > 0]['pnl_percent']
    loss_pnls = mdf[mdf['pnl_percent'] <= 0]['pnl_percent']
    gross_win = win_pnls.sum() if len(win_pnls) > 0 else 0
    gross_loss = abs(loss_pnls.sum()) if len(loss_pnls) > 0 else 0
    pf = gross_win / gross_loss if gross_loss > 0 else 99.99
    avg_win = win_pnls.mean() if len(win_pnls) > 0 else 0
    avg_loss = loss_pnls.mean() if len(loss_pnls) > 0 else 0
    return {
        'trades': trades, 'wins': wins, 'losses': losses,
        'wr': wr, 'pf': pf, 'pnl': pnl, 'avg_pnl': avg_pnl,
        'avg_win': avg_win, 'avg_loss': avg_loss,
    }

print('=' * 120)
print('  MONATS-/SAISON-ANALYSE - NNFX Strategie')
print('  Trades gruppiert nach Entry-Monat')
print('=' * 120)

# === 1. GESAMT (alle Jahre) ===
print(f'\n  1. GESAMT (2010-2025)')
print(f'  {"="*110}')
print(f'  {"Monat":>5s} | {"Trades":>7s} {"Wins":>6s} {"Losses":>7s} {"WR":>7s} {"PF":>6s} | {"PnL%":>9s} {"AvgPnL%":>9s} {"AvgWin%":>9s} {"AvgLoss%":>9s} | {"PnL/Trade":>10s}')
print(f'  {"-----":>5s} | {"-------":>7s} {"------":>6s} {"-------":>7s} {"-------":>7s} {"------":>6s} | {"---------":>9s} {"---------":>9s} {"---------":>9s} {"---------":>9s} | {"----------":>10s}')

all_stats = {}
for m in range(1, 13):
    mdf = df[df['entry_month'] == m]
    s = calc_month_stats(mdf)
    all_stats[m] = s
    if s:
        print(f'  {MONTH_NAMES[m]:>5s} | {s["trades"]:>7d} {s["wins"]:>6d} {s["losses"]:>7d} {s["wr"]:>6.1f}% {s["pf"]:>5.2f} | {s["pnl"]:>+8.1f}% {s["avg_pnl"]:>+8.3f}% {s["avg_win"]:>+8.2f}% {s["avg_loss"]:>+8.2f}% | {s["avg_pnl"]:>+9.3f}%')

# Total
s_all = calc_month_stats(df)
print(f'  {"-----":>5s} | {"-------":>7s} {"------":>6s} {"-------":>7s} {"-------":>7s} {"------":>6s} | {"---------":>9s} {"---------":>9s} {"---------":>9s} {"---------":>9s} | {"----------":>10s}')
print(f'  {"TOTAL":>5s} | {s_all["trades"]:>7d} {s_all["wins"]:>6d} {s_all["losses"]:>7d} {s_all["wr"]:>6.1f}% {s_all["pf"]:>5.2f} | {s_all["pnl"]:>+8.1f}% {s_all["avg_pnl"]:>+8.3f}% {s_all["avg_win"]:>+8.2f}% {s_all["avg_loss"]:>+8.2f}% | {s_all["avg_pnl"]:>+9.3f}%')

# === 2. IS (2010-2018) ===
is_df = df[df['entry_year'] <= 2018]
print(f'\n  2. IN-SAMPLE (2010-2018)')
print(f'  {"="*110}')
print(f'  {"Monat":>5s} | {"Trades":>7s} {"Wins":>6s} {"Losses":>7s} {"WR":>7s} {"PF":>6s} | {"PnL%":>9s} {"AvgPnL%":>9s} {"AvgWin%":>9s} {"AvgLoss%":>9s} | {"PnL/Trade":>10s}')
print(f'  {"-----":>5s} | {"-------":>7s} {"------":>6s} {"-------":>7s} {"-------":>7s} {"------":>6s} | {"---------":>9s} {"---------":>9s} {"---------":>9s} {"---------":>9s} | {"----------":>10s}')

is_stats = {}
for m in range(1, 13):
    mdf = is_df[is_df['entry_month'] == m]
    s = calc_month_stats(mdf)
    is_stats[m] = s
    if s:
        print(f'  {MONTH_NAMES[m]:>5s} | {s["trades"]:>7d} {s["wins"]:>6d} {s["losses"]:>7d} {s["wr"]:>6.1f}% {s["pf"]:>5.2f} | {s["pnl"]:>+8.1f}% {s["avg_pnl"]:>+8.3f}% {s["avg_win"]:>+8.2f}% {s["avg_loss"]:>+8.2f}% | {s["avg_pnl"]:>+9.3f}%')

s_is = calc_month_stats(is_df)
print(f'  {"-----":>5s} | {"-------":>7s} {"------":>6s} {"-------":>7s} {"-------":>7s} {"------":>6s} | {"---------":>9s} {"---------":>9s} {"---------":>9s} {"---------":>9s} | {"----------":>10s}')
print(f'  {"TOTAL":>5s} | {s_is["trades"]:>7d} {s_is["wins"]:>6d} {s_is["losses"]:>7d} {s_is["wr"]:>6.1f}% {s_is["pf"]:>5.2f} | {s_is["pnl"]:>+8.1f}% {s_is["avg_pnl"]:>+8.3f}% {s_is["avg_win"]:>+8.2f}% {s_is["avg_loss"]:>+8.2f}% | {s_is["avg_pnl"]:>+9.3f}%')

# === 3. OOS (2019-2025) ===
oos_df = df[df['entry_year'] > 2018]
print(f'\n  3. OUT-OF-SAMPLE (2019-2025)')
print(f'  {"="*110}')
print(f'  {"Monat":>5s} | {"Trades":>7s} {"Wins":>6s} {"Losses":>7s} {"WR":>7s} {"PF":>6s} | {"PnL%":>9s} {"AvgPnL%":>9s} {"AvgWin%":>9s} {"AvgLoss%":>9s} | {"PnL/Trade":>10s}')
print(f'  {"-----":>5s} | {"-------":>7s} {"------":>6s} {"-------":>7s} {"-------":>7s} {"------":>6s} | {"---------":>9s} {"---------":>9s} {"---------":>9s} {"---------":>9s} | {"----------":>10s}')

oos_stats = {}
for m in range(1, 13):
    mdf = oos_df[oos_df['entry_month'] == m]
    s = calc_month_stats(mdf)
    oos_stats[m] = s
    if s:
        print(f'  {MONTH_NAMES[m]:>5s} | {s["trades"]:>7d} {s["wins"]:>6d} {s["losses"]:>7d} {s["wr"]:>6.1f}% {s["pf"]:>5.2f} | {s["pnl"]:>+8.1f}% {s["avg_pnl"]:>+8.3f}% {s["avg_win"]:>+8.2f}% {s["avg_loss"]:>+8.2f}% | {s["avg_pnl"]:>+9.3f}%')

s_oos = calc_month_stats(oos_df)
print(f'  {"-----":>5s} | {"-------":>7s} {"------":>6s} {"-------":>7s} {"-------":>7s} {"------":>6s} | {"---------":>9s} {"---------":>9s} {"---------":>9s} {"---------":>9s} | {"----------":>10s}')
print(f'  {"TOTAL":>5s} | {s_oos["trades"]:>7d} {s_oos["wins"]:>6d} {s_oos["losses"]:>7d} {s_oos["wr"]:>6.1f}% {s_oos["pf"]:>5.2f} | {s_oos["pnl"]:>+8.1f}% {s_oos["avg_pnl"]:>+8.3f}% {s_oos["avg_win"]:>+8.2f}% {s_oos["avg_loss"]:>+8.2f}% | {s_oos["avg_pnl"]:>+9.3f}%')

# === 4. IS vs OOS Vergleich ===
print(f'\n  4. IS vs OOS VERGLEICH')
print(f'  {"="*80}')
print(f'  {"Monat":>5s} | {"--- IS ---":^25s} | {"--- OOS ---":^25s} | {"Konsistent?":>12s}')
print(f'  {"":>5s} | {"PF":>6s} {"WR":>7s} {"PnL%":>9s} | {"PF":>6s} {"WR":>7s} {"PnL%":>9s} | {"":>12s}')
print(f'  {"-----":>5s} | {"------":>6s} {"-------":>7s} {"---------":>9s} | {"------":>6s} {"-------":>7s} {"---------":>9s} | {"------------":>12s}')

for m in range(1, 13):
    si = is_stats.get(m)
    so = oos_stats.get(m)
    if si and so:
        # Konsistent = beide positiv oder beide negativ
        both_pos = si['pnl'] > 0 and so['pnl'] > 0
        both_neg = si['pnl'] <= 0 and so['pnl'] <= 0
        is_neg_oos = si['pnl'] > 0 and so['pnl'] <= 0
        konsistent = 'JA (gut)' if both_pos else ('JA (schlecht)' if both_neg else ('IS+/OOS-' if is_neg_oos else 'IS-/OOS+'))
        print(f'  {MONTH_NAMES[m]:>5s} | {si["pf"]:>5.2f} {si["wr"]:>6.1f}% {si["pnl"]:>+8.1f}% | {so["pf"]:>5.2f} {so["wr"]:>6.1f}% {so["pnl"]:>+8.1f}% | {konsistent:>12s}')

# === 5. Quartals-Analyse ===
print(f'\n  5. QUARTALS-ANALYSE')
print(f'  {"="*80}')
quarters = {1: 'Q1 (Jan-Mrz)', 2: 'Q2 (Apr-Jun)', 3: 'Q3 (Jul-Sep)', 4: 'Q4 (Okt-Dez)'}
print(f'  {"Quartal":>15s} | {"Trades":>7s} {"WR":>7s} {"PF":>6s} {"PnL%":>9s} | {"IS PnL%":>9s} {"OOS PnL%":>9s}')
print(f'  {"---------------":>15s} | {"-------":>7s} {"-------":>7s} {"------":>6s} {"---------":>9s} | {"---------":>9s} {"---------":>9s}')

for q, qlabel in quarters.items():
    months = [(q-1)*3+1, (q-1)*3+2, (q-1)*3+3]
    qdf = df[df['entry_month'].isin(months)]
    qis = is_df[is_df['entry_month'].isin(months)]
    qoos = oos_df[oos_df['entry_month'].isin(months)]
    sq = calc_month_stats(qdf)
    sqi = calc_month_stats(qis)
    sqo = calc_month_stats(qoos)
    if sq:
        is_pnl = sqi['pnl'] if sqi else 0
        oos_pnl = sqo['pnl'] if sqo else 0
        print(f'  {qlabel:>15s} | {sq["trades"]:>7d} {sq["wr"]:>6.1f}% {sq["pf"]:>5.2f} {sq["pnl"]:>+8.1f}% | {is_pnl:>+8.1f}% {oos_pnl:>+8.1f}%')

# === 6. Ranking ===
print(f'\n  6. RANKING NACH PF (GESAMT)')
print(f'  {"="*50}')
ranked = sorted(all_stats.items(), key=lambda x: x[1]['pf'] if x[1] else 0, reverse=True)
for rank, (m, s) in enumerate(ranked, 1):
    if s:
        marker = ' <-- SCHWACH' if s['pf'] < 1.0 else (' <-- STARK' if s['pf'] > 1.6 else '')
        print(f'  {rank:>3d}. {MONTH_NAMES[m]:>3s}  PF={s["pf"]:>5.2f}  WR={s["wr"]:>5.1f}%  PnL={s["pnl"]:>+7.1f}%  ({s["trades"]} Trades){marker}')

print(f'\n{"="*120}')
