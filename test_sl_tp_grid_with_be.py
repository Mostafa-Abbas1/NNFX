"""
SL/TP Grid MIT BE-Regel
========================
Testet verschiedene SL/TP Kombinationen mit aktiver BE-Regel (T=0.10, B=0.05, 06-24 UTC).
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
from test_rsi_confirmation import calc_metrics
from test_baseline_fair_comparison import load_1h_with_hours, ALL_PAIRS, ACTIVE_PAIRS
from test_no_be_sl15 import backtest_configurable
import config


if __name__ == '__main__':
    t0 = datetime.now()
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
    print(f'{len(h1_all)} Paare mit 1H Daten geladen')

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

    # Grid: SL x TP MIT BE
    sl_values = [0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 2.00]
    tp_values = [0.50, 0.75, 1.00, 1.25, 1.50, 1.75, 2.00, 2.50, 3.00]

    configs = []
    for sl in sl_values:
        for tp in tp_values:
            if tp <= sl:
                continue
            label = f'SL={sl:.2f} TP={tp:.2f}'
            is_current = (sl == 0.75 and tp == 2.0)
            configs.append((label, sl, tp, is_current))

    total = len(configs)
    print(f'\n{"="*120}')
    print(f'  SL/TP GRID MIT BE (T=0.10, B=0.05, 06-24 UTC) - {total} Configs')
    print(f'{"="*120}')

    results = []
    for i, (label, sl, tp, is_current) in enumerate(configs):
        marker_run = ' <-- AKTUELL' if is_current else ''
        print(f'  [{i+1:>2d}/{total}] {label:.<22s}', end=' ', flush=True)
        t, e, cap = backtest_configurable(prepared, date_idx_maps, all_dates_global, h1_all,
                                          sl_atr=sl, tp_atr=tp, use_be=True)
        m = calc_metrics(t, e, cap)
        ratio = m['cagr'] / abs(m['max_drawdown']) if m['max_drawdown'] != 0 else 0
        results.append({
            'label': label, 'sl': sl, 'tp': tp, 'is_current': is_current,
            'cagr': m['cagr'], 'dd': m['max_drawdown'], 'pf': m['profit_factor'],
            'ratio': ratio, 'trades': m['total_trades'], 'wr': m['win_rate'],
            'avg_win': m['avg_win'], 'avg_loss': m['avg_loss'],
        })
        print(f'CAGR={m["cagr"]:>+7.1f}% DD={m["max_drawdown"]:>7.1f}% PF={m["profit_factor"]:>5.2f} '
              f'C/D={ratio:>6.2f} Tr={m["total_trades"]:>5d} WR={m["win_rate"]:>5.1f}%{marker_run}')

    # Ranking nach C/D
    results_sorted = sorted(results, key=lambda x: x['ratio'], reverse=True)
    print(f'\n{"="*120}')
    print(f'  RANKING nach C/D (CAGR/|MaxDD|)')
    print(f'{"="*120}')
    print(f'  {"#":>3s} {"Config":<22s} {"CAGR":>8s} {"MaxDD":>8s} {"PF":>6s} '
          f'{"C/D":>7s} {"Trades":>7s} {"WR":>6s} {"AvgWin":>8s} {"AvgLoss":>8s}')
    print(f'  {"---":>3s} {"-"*22} {"-"*8} {"-"*8} {"-"*6} {"-"*7} {"-"*7} {"-"*6} {"-"*8} {"-"*8}')
    for rank, r in enumerate(results_sorted, 1):
        marker = ' <--' if r['is_current'] else ''
        print(f'  {rank:>3d} {r["label"]:<22s} {r["cagr"]:>+7.1f}% {r["dd"]:>7.1f}% {r["pf"]:>5.2f} '
              f'{r["ratio"]:>6.2f} {r["trades"]:>7d} {r["wr"]:>5.1f}% '
              f'{r["avg_win"]:>7.2f}% {r["avg_loss"]:>7.2f}%{marker}')

    # Ranking nach CAGR
    results_sorted2 = sorted(results, key=lambda x: x['cagr'], reverse=True)
    print(f'\n{"="*120}')
    print(f'  RANKING nach CAGR (Top 20)')
    print(f'{"="*120}')
    print(f'  {"#":>3s} {"Config":<22s} {"CAGR":>8s} {"MaxDD":>8s} {"PF":>6s} '
          f'{"C/D":>7s} {"Trades":>7s} {"WR":>6s}')
    print(f'  {"---":>3s} {"-"*22} {"-"*8} {"-"*8} {"-"*6} {"-"*7} {"-"*7} {"-"*6}')
    for rank, r in enumerate(results_sorted2[:20], 1):
        marker = ' <--' if r['is_current'] else ''
        print(f'  {rank:>3d} {r["label"]:<22s} {r["cagr"]:>+7.1f}% {r["dd"]:>7.1f}% {r["pf"]:>5.2f} '
              f'{r["ratio"]:>6.2f} {r["trades"]:>7d} {r["wr"]:>5.1f}%{marker}')

    # Heatmap: SL vs TP -> C/D
    print(f'\n{"="*120}')
    print(f'  HEATMAP: C/D Ratio (SL x TP)')
    print(f'{"="*120}')
    header = "SL \\ TP"
    print(f'  {header:>8s}', end='')
    for tp in tp_values:
        print(f' {tp:>6.2f}', end='')
    print()
    print(f'  {"-"*8}', end='')
    for _ in tp_values:
        print(f' {"-"*6}', end='')
    print()
    for sl in sl_values:
        print(f'  {sl:>8.2f}', end='')
        for tp in tp_values:
            if tp <= sl:
                print(f'   {"---":>3s}', end='')
            else:
                match = [r for r in results if r['sl'] == sl and r['tp'] == tp]
                if match:
                    val = match[0]['ratio']
                    print(f' {val:>6.2f}', end='')
                else:
                    print(f'   {"---":>3s}', end='')
        print()

    elapsed = (datetime.now() - t0).total_seconds()
    print(f'\n  Gesamtzeit: {elapsed:.0f}s')
