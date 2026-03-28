"""
Risk% Grid Test
================
Aktuelle Strategie (SL=0.75, TP=2.0, BE aktiv) mit verschiedenen Risk-Levels.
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

    risk_values = [0.0025, 0.005, 0.0075, 0.01, 0.0125, 0.015, 0.0175,
                   0.02, 0.0225, 0.025, 0.03]

    total = len(risk_values)
    print(f'\n{"="*120}')
    print(f'  RISK% GRID - Aktuelle Strategie (SL=0.75, TP=2.0, BE aktiv) - {total} Configs')
    print(f'{"="*120}')

    results = []
    for i, r_pct in enumerate(risk_values):
        label = f'Risk={r_pct*100:.2f}%'
        is_current = (r_pct == 0.02)
        print(f'  [{i+1:>2d}/{total}] {label:.<20s}', end=' ', flush=True)
        t, e, cap = backtest_configurable(prepared, date_idx_maps, all_dates_global, h1_all,
                                          sl_atr=0.75, tp_atr=2.0, use_be=True, risk_pct=r_pct)
        m = calc_metrics(t, e, cap)
        ratio = m['cagr'] / abs(m['max_drawdown']) if m['max_drawdown'] != 0 else 0
        results.append({
            'label': label, 'risk': r_pct, 'is_current': is_current,
            'cagr': m['cagr'], 'dd': m['max_drawdown'], 'pf': m['profit_factor'],
            'ratio': ratio, 'trades': m['total_trades'], 'wr': m['win_rate'],
            'final': m['final_capital'],
        })
        marker = ' <-- AKTUELL' if is_current else ''
        print(f'CAGR={m["cagr"]:>+7.1f}% DD={m["max_drawdown"]:>7.1f}% PF={m["profit_factor"]:>5.2f} '
              f'C/D={ratio:>6.2f} Tr={m["total_trades"]:>5d} WR={m["win_rate"]:>5.1f}% '
              f'Final=${m["final_capital"]:>15,.0f}{marker}')

    print(f'\n{"="*120}')
    print(f'  UEBERSICHT - Sortiert nach Risk%')
    print(f'{"="*120}')
    print(f'  {"Risk%":>7s} {"CAGR":>8s} {"MaxDD":>8s} {"PF":>6s} {"C/D":>7s} '
          f'{"Trades":>7s} {"WR":>6s} {"Endkapital":>18s}')
    print(f'  {"-"*7} {"-"*8} {"-"*8} {"-"*6} {"-"*7} {"-"*7} {"-"*6} {"-"*18}')
    for r in results:
        marker = ' <--' if r['is_current'] else ''
        print(f'  {r["risk"]*100:>6.2f}% {r["cagr"]:>+7.1f}% {r["dd"]:>7.1f}% {r["pf"]:>5.2f} '
              f'{r["ratio"]:>6.2f} {r["trades"]:>7d} {r["wr"]:>5.1f}% '
              f'${r["final"]:>17,.0f}{marker}')

    elapsed = (datetime.now() - t0).total_seconds()
    print(f'\n  Gesamtzeit: {elapsed:.0f}s')
