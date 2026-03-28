"""
Drawdown-Analyse der NNFX Strategie
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np
from datetime import datetime

from data.loader import load_all_pairs
from indicators.base import Signal, calculate_atr
from indicators.baselines import BASELINES
from indicators.confirmations import CONFIRMATIONS
from indicators.volume import VOLUME_INDICATORS
from current_strategy_summary import Trade, TradeState, _close_trade, _close_remaining
from test_rsi_confirmation import calc_metrics
from test_baseline_fair_comparison import load_1h_with_hours, ALL_PAIRS, ACTIVE_PAIRS
from test_no_be_sl15 import backtest_configurable
from test_news_filter import load_news_calendar, build_blocked_dates, is_blocked
import config


def analyze_drawdowns(equity_list):
    """Detaillierte DD-Analyse aus Equity-Curve."""
    eq = pd.DataFrame(equity_list)
    eq['date'] = pd.to_datetime(eq['date'])
    eq = eq.set_index('date')

    eq['peak'] = eq['equity'].cummax()
    eq['dd_pct'] = (eq['equity'] - eq['peak']) / eq['peak'] * 100

    # Drawdown-Perioden identifizieren
    dd_starts = []
    dd_ends = []
    dd_depths = []
    dd_durations = []
    dd_recovery_durations = []
    dd_bottom_dates = []

    dates = eq.index.tolist()
    dd_vals = eq['dd_pct'].values
    i = 0

    while i < len(dates):
        if dd_vals[i] < 0:
            start_idx = i
            max_dd = dd_vals[i]
            max_dd_idx = i
            j = i
            while j < len(dates) and dd_vals[j] < 0:
                if dd_vals[j] < max_dd:
                    max_dd = dd_vals[j]
                    max_dd_idx = j
                j += 1
            recovered = j < len(dates)

            dd_start = dates[start_idx]
            dd_bottom_date = dates[max_dd_idx]
            dd_recovery = dates[j] if recovered else None
            duration_total = (dd_recovery - dd_start).days if recovered else (dates[-1] - dd_start).days
            duration_recovery = (dd_recovery - dd_bottom_date).days if recovered else None

            dd_starts.append(dd_start)
            dd_ends.append(dd_recovery)
            dd_depths.append(max_dd)
            dd_durations.append(duration_total)
            dd_recovery_durations.append(duration_recovery)
            dd_bottom_dates.append(dd_bottom_date)

            i = j
        else:
            i += 1

    return eq, dd_starts, dd_ends, dd_depths, dd_durations, dd_recovery_durations, dd_bottom_dates


print('Lade Daten...')
all_data = load_all_pairs('data')

baseline = BASELINES['alma'](period=70)
c1 = CONFIRMATIONS['cci'](period=20)
c2 = CONFIRMATIONS['stochastic'](k_period=14, d_period=3, smooth=5)
volume_ind = VOLUME_INDICATORS['wae']()

all_dates_global = sorted(set().union(*[
    set(all_data[p].index.tolist()) for p in ALL_PAIRS if p in all_data
]))

print('Lade 1H Daten...')
h1_all = load_1h_with_hours('data/1HCSV')

print('Berechne Indikatoren...')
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

print('Lade News-Kalender...')
news_dates = load_news_calendar('data/forex_factory_calendar.csv', 'rate_nfp')
blocked = build_blocked_dates(news_dates, days_before=0, days_after=0)

print('Backtest laeuft (mit News-Filter)...')
from test_news_filter import backtest_news_filter
trades, eq_list, final_cap, _ = backtest_news_filter(
    prepared, date_idx_maps, all_dates_global, h1_all, blocked
)

print('Analysiere Drawdowns...\n')
eq_df, dd_starts, dd_ends, dd_depths, dd_durations, dd_recoveries, dd_bottoms = analyze_drawdowns(eq_list)

# === AUSGABE ===
print('=' * 100)
print('  DRAWDOWN-ANALYSE - NNFX Strategie (2010-2025)')
print('=' * 100)

# 1. Gesamt-Kennzahlen
max_dd = eq_df['dd_pct'].min()
max_dd_date = eq_df['dd_pct'].idxmin()
peak_at_max_dd = eq_df.loc[max_dd_date, 'peak']
equity_at_max_dd = eq_df.loc[max_dd_date, 'equity']

avg_dd = eq_df[eq_df['dd_pct'] < 0]['dd_pct'].mean()

days_in_dd = (eq_df['dd_pct'] < 0).sum()
total_days = len(eq_df)
pct_in_dd = days_in_dd / total_days * 100

print(f'\n  1. GESAMT-KENNZAHLEN')
print(f'  {"="*60}')
print(f'  Max Drawdown:           {max_dd:>8.1f}%')
print(f'  Max DD Datum:           {max_dd_date.strftime("%Y-%m-%d")}')
print(f'  Peak bei Max DD:        ${peak_at_max_dd:>14,.0f}')
print(f'  Equity bei Max DD:      ${equity_at_max_dd:>14,.0f}')
print(f'  Avg DD (wenn im DD):    {avg_dd:>8.1f}%')
print(f'  Zeit im DD:             {pct_in_dd:>7.1f}% ({days_in_dd} von {total_days} Tagen)')

# 2. Zeit in DD-Levels
print(f'\n  2. ZEIT IN DRAWDOWN-LEVELS')
print(f'  {"="*60}')
for thresh in [5, 10, 15, 20, 25, 30, 35, 40, 45]:
    pct = (eq_df['dd_pct'] < -thresh).sum() / total_days * 100
    bar = '#' * int(pct / 2)
    print(f'  DD > {thresh:>2d}%:  {pct:>6.1f}% der Zeit  {bar}')

# 3. Top 10 Drawdowns
sig_dds = [(s, e, d, dur, rec, bot) for s, e, d, dur, rec, bot in
           zip(dd_starts, dd_ends, dd_depths, dd_durations, dd_recoveries, dd_bottoms)
           if d < -5]
sig_dds.sort(key=lambda x: x[2])

print(f'\n  3. TOP 10 DRAWDOWNS (> 5%)')
print(f'  {"="*95}')
print(f'  {"#":>3s} {"Tiefe":>8s} | {"Start":>12s} {"Boden":>12s} {"Recovery":>12s} | {"Gesamt":>8s} {"Bis Boden":>10s} {"Recovery":>10s}')
print(f'  {"---":>3s} {"--------":>8s} | {"------------":>12s} {"------------":>12s} {"------------":>12s} | {"--------":>8s} {"----------":>10s} {"----------":>10s}')
for rank, (start, end, depth, dur, rec, bot) in enumerate(sig_dds[:10], 1):
    end_str = end.strftime('%Y-%m-%d') if end else 'noch offen'
    to_bottom = (bot - start).days
    rec_str = f'{rec}d' if rec else 'n/a'
    print(f'  {rank:>3d} {depth:>+7.1f}% | {start.strftime("%Y-%m-%d"):>12s} {bot.strftime("%Y-%m-%d"):>12s} {end_str:>12s} | {dur:>7d}d {to_bottom:>9d}d {rec_str:>10s}')

# 4. Max DD pro Jahr
print(f'\n  4. MAX DRAWDOWN PRO JAHR')
print(f'  {"="*60}')
print(f'  {"Jahr":>6s} {"MaxDD":>8s} {"AvgDD":>8s} {"Tage im DD":>12s} {"% im DD":>8s} {"Phase":>6s}')
print(f'  {"------":>6s} {"--------":>8s} {"--------":>8s} {"------------":>12s} {"--------":>8s} {"------":>6s}')

for year in range(2010, 2026):
    ydf = eq_df[eq_df.index.year == year]
    if len(ydf) == 0:
        continue
    y_max_dd = ydf['dd_pct'].min()
    y_avg_dd = ydf[ydf['dd_pct'] < 0]['dd_pct'].mean() if (ydf['dd_pct'] < 0).any() else 0
    y_days_dd = (ydf['dd_pct'] < 0).sum()
    y_total = len(ydf)
    y_pct_dd = y_days_dd / y_total * 100
    phase = 'IS' if year <= 2018 else 'OOS'
    print(f'  {year:>6d} {y_max_dd:>+7.1f}% {y_avg_dd:>+7.1f}% {y_days_dd:>8d}/{y_total:<3d} {y_pct_dd:>7.1f}%  {phase}')

# 5. Verlust-Serien
tdf = pd.DataFrame([{
    'pair': t.pair,
    'pnl': t.total_pnl_percent,
    'date': t.exit_date,
    'win': t.total_pnl_percent > 0
} for t in trades])
tdf_sorted = tdf.sort_values('date')

max_streak = 0
cur_streak = 0
streak_start = None
max_streak_start = None
max_streak_end = None

for _, row in tdf_sorted.iterrows():
    if not row['win']:
        if cur_streak == 0:
            streak_start = row['date']
        cur_streak += 1
        if cur_streak > max_streak:
            max_streak = cur_streak
            max_streak_start = streak_start
            max_streak_end = row['date']
    else:
        cur_streak = 0

streaks = []
cur = 0
for _, row in tdf_sorted.iterrows():
    if not row['win']:
        cur += 1
    else:
        if cur > 0:
            streaks.append(cur)
        cur = 0
if cur > 0:
    streaks.append(cur)

print(f'\n  5. VERLUST-SERIEN')
print(f'  {"="*60}')
print(f'  Laengste Verlustserie:  {max_streak} Trades')
print(f'    Von:                  {max_streak_start}')
print(f'    Bis:                  {max_streak_end}')
print(f'  Avg Verlustserie:       {np.mean(streaks):.1f} Trades')
print(f'  Median Verlustserie:    {np.median(streaks):.0f} Trades')
print()
for threshold in [5, 10, 15, 20, 30, 50]:
    count = sum(1 for s in streaks if s >= threshold)
    print(f'  Serien >= {threshold:>2d} Trades:     {count:>4d}x')

# 6. Monatliche Returns
eq_df['month'] = eq_df.index.to_period('M')
monthly = eq_df.groupby('month')['equity'].last()
monthly_ret = monthly.pct_change().dropna() * 100

neg_months = (monthly_ret < 0).sum()
total_months = len(monthly_ret)
worst_month = monthly_ret.min()
worst_month_date = monthly_ret.idxmin()
best_month = monthly_ret.max()
avg_month = monthly_ret.mean()

print(f'\n  6. MONATLICHE RETURNS')
print(f'  {"="*60}')
print(f'  Negative Monate:        {neg_months} von {total_months} ({neg_months/total_months*100:.1f}%)')
print(f'  Schlechtester Monat:    {worst_month:>+7.1f}% ({worst_month_date})')
print(f'  Bester Monat:           {best_month:>+7.1f}%')
print(f'  Avg Monat:              {avg_month:>+7.2f}%')
print(f'  Median Monat:           {monthly_ret.median():>+7.2f}%')
print(f'  Std Monat:              {monthly_ret.std():>7.2f}%')

# Verteilung negative Monate
neg_rets = monthly_ret[monthly_ret < 0]
if len(neg_rets) > 0:
    print(f'\n  Verteilung negative Monate:')
    for thresh in [0, -5, -10, -15, -20]:
        count = (neg_rets < thresh).sum() if thresh < 0 else len(neg_rets)
        print(f'    < {thresh:>+3d}%:  {count:>3d} Monate')

# 7. Risiko-Kennzahlen
ulcer = np.sqrt(np.mean(eq_df['dd_pct'] ** 2))
annual_ret = (final_cap / config.INITIAL_CAPITAL) ** (1/16) - 1
calmar = annual_ret / abs(max_dd / 100) if max_dd != 0 else 0
downside_months = monthly_ret[monthly_ret < 0]
downside_std = downside_months.std() if len(downside_months) > 0 else 0

print(f'\n  7. RISIKO-KENNZAHLEN')
print(f'  {"="*60}')
print(f'  Calmar Ratio:           {calmar:>8.2f} (CAGR / |MaxDD|)')
print(f'  Ulcer Index:            {ulcer:>7.2f}%')
print(f'  Downside Std (mtl):     {downside_std:>7.2f}%')

# 8. Recovery-Analyse
sig_recs = [(d, r) for d, r in zip(dd_depths, dd_recoveries) if d < -5 and r is not None]
if sig_recs:
    rec_vals = [r for _, r in sig_recs]
    print(f'\n  8. RECOVERY-ANALYSE (DDs > 5%)')
    print(f'  {"="*60}')
    print(f'  Anzahl DDs > 5%:        {len(sig_recs)}')
    print(f'  Avg Recovery:           {np.mean(rec_vals):>7.0f} Tage')
    print(f'  Median Recovery:        {np.median(rec_vals):>7.0f} Tage')
    print(f'  Max Recovery:           {max(rec_vals):>7d} Tage')
    print(f'  Min Recovery:           {min(rec_vals):>7d} Tage')

# 9. Max konsekutive negative Monate
max_neg_months = 0
cur_neg = 0
for r in monthly_ret:
    if r < 0:
        cur_neg += 1
        if cur_neg > max_neg_months:
            max_neg_months = cur_neg
    else:
        cur_neg = 0

print(f'\n  9. KONSEKUTIVE NEGATIVE MONATE')
print(f'  {"="*60}')
print(f'  Max konsekutive neg. Monate: {max_neg_months}')

neg_month_streaks = []
cur = 0
for r in monthly_ret:
    if r < 0:
        cur += 1
    else:
        if cur > 0:
            neg_month_streaks.append(cur)
        cur = 0
if cur > 0:
    neg_month_streaks.append(cur)
if neg_month_streaks:
    print(f'  Avg neg. Monats-Serie:       {np.mean(neg_month_streaks):.1f}')
    for t in [2, 3, 4, 5, 6]:
        c = sum(1 for s in neg_month_streaks if s >= t)
        print(f'  Serien >= {t} neg. Monate:    {c:>3d}x')

print(f'\n{"="*100}')
