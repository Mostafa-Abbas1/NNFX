"""Schnelle Analyse: Win Rate ohne BE-Verluste"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np

from data.loader import load_all_pairs
from indicators.base import Signal, calculate_atr
from indicators.baselines import BASELINES
from indicators.confirmations import CONFIRMATIONS
from indicators.volume import VOLUME_INDICATORS
from test_baseline_fair_comparison import load_1h_with_hours, ALL_PAIRS, ACTIVE_PAIRS
from test_dd_throttle import backtest_dd_throttle
import config

all_data = load_all_pairs('data')
baseline = BASELINES['alma'](period=70)
c1 = CONFIRMATIONS['cci'](period=20)
c2 = CONFIRMATIONS['stochastic'](k_period=14, d_period=3, smooth=5)
volume_ind = VOLUME_INDICATORS['wae']()

all_dates_global = sorted(set().union(*[
    set(all_data[p].index.tolist()) for p in ALL_PAIRS if p in all_data
]))

h1_all = load_1h_with_hours('data/1HCSV')

prepared = {}
date_idx_maps = {}
for pair in ALL_PAIRS:
    if pair not in all_data:
        continue
    df = all_data[pair].copy()
    df['atr'] = calculate_atr(df, config.ATR_PERIOD)
    df = baseline.calculate(df)
    df = c1.calculate(df)
    df = c2.calculate(df)
    df = volume_ind.calculate(df)
    prepared[pair] = df
    date_idx_maps[pair] = {d: i for i, d in enumerate(df.index)}

trades, eq, cap = backtest_dd_throttle(prepared, date_idx_maps, all_dates_global, h1_all, [])

# Analyse
total = len(trades)
winners = [t for t in trades if t.total_pnl_percent > 0]
losers = [t for t in trades if t.total_pnl_percent < 0]
breakeven = [t for t in trades if t.total_pnl_percent == 0]

# BE-Trades: Verlust < 0.2% (quasi Breakeven durch BE-Regel)
small_loss = [t for t in trades if -0.002 < t.total_pnl_percent <= 0]
real_losers = [t for t in trades if t.total_pnl_percent <= -0.002]

print(f'\n{"="*80}')
print(f'  TRADE-ANALYSE: Win Rate ohne BE-Verluste')
print(f'{"="*80}')
print(f'\n  Total Trades: {total}')
print(f'  Gewinner (PnL > 0):     {len(winners):>5d}  ({len(winners)/total*100:.1f}%)')
print(f'  Exakt Breakeven (=0):   {len(breakeven):>5d}  ({len(breakeven)/total*100:.1f}%)')
print(f'  Verlierer (PnL < 0):    {len(losers):>5d}  ({len(losers)/total*100:.1f}%)')

print(f'\n  --- Verlierer aufgeschluesselt ---')
# Verschiedene Schwellen
for thresh in [0.001, 0.002, 0.003, 0.005, 0.01]:
    be_like = [t for t in trades if -thresh < t.total_pnl_percent <= 0]
    real = [t for t in trades if t.total_pnl_percent <= -thresh]
    wr_adjusted = len(winners) / (len(winners) + len(real)) * 100 if (len(winners) + len(real)) > 0 else 0
    print(f'  Verlust < {thresh*100:.1f}% (BE-like): {len(be_like):>5d} | '
          f'Echte Verlierer (>= {thresh*100:.1f}%): {len(real):>5d} | '
          f'WR ohne BE: {wr_adjusted:.1f}%')

print(f'\n  --- PnL-Verteilung der Verlierer ---')
loss_pcts = [t.total_pnl_percent * 100 for t in losers]
if loss_pcts:
    bins = [0, -0.05, -0.1, -0.2, -0.5, -1.0, -1.5, -2.0, -3.0]
    bins.sort()
    print(f'  {"PnL Range":>20s} {"Count":>7s} {"% of Losers":>12s}')
    print(f'  {"-"*20} {"-"*7} {"-"*12}')
    for i in range(len(bins)-1):
        lo, hi = bins[i], bins[i+1]
        cnt = sum(1 for p in loss_pcts if lo <= p < hi)
        pct = cnt / len(loss_pcts) * 100
        print(f'  {lo:>+8.2f}% to {hi:>+6.2f}% {cnt:>7d} {pct:>11.1f}%')
    cnt_below = sum(1 for p in loss_pcts if p < bins[0])
    if cnt_below:
        print(f'  {"< "+str(bins[0])+"%":>20s} {cnt_below:>7d} {cnt_below/len(loss_pcts)*100:>11.1f}%')

print(f'\n  --- Avg PnL ---')
print(f'  Avg Winner:         {np.mean([t.total_pnl_percent*100 for t in winners]):>+.2f}%')
print(f'  Avg Loser (alle):   {np.mean([t.total_pnl_percent*100 for t in losers]):>+.2f}%')
if real_losers:
    print(f'  Avg Echter Loser:   {np.mean([t.total_pnl_percent*100 for t in real_losers]):>+.2f}%')
if small_loss:
    print(f'  Avg BE-like Loser:  {np.mean([t.total_pnl_percent*100 for t in small_loss]):>+.2f}%')
