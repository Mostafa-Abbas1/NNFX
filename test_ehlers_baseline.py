"""
Ehlers 2-Pole Super Smoother vs ALMA(70) Baseline Test
========================================================
Testet den Ehlers Super Smoother mit verschiedenen Perioden gegen ALMA(70).
Alle aktuellen Parameter: SL=0.75, TP=2.0, Pending=7d, BE, DD-Throttle, 24 Paare, 1H.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from datetime import datetime
from test_baseline_fair_comparison import (
    backtest_with_baseline, load_1h_with_hours,
    ALL_PAIRS, ACTIVE_PAIRS
)
from data.loader import load_all_pairs
from indicators.baselines import BASELINES
from indicators.confirmations import CONFIRMATIONS
from indicators.volume import VOLUME_INDICATORS
from test_rsi_confirmation import calc_metrics

if __name__ == '__main__':
    t0 = datetime.now()
    print('Lade Daten...')
    all_data = load_all_pairs('data')

    c1 = CONFIRMATIONS['cci'](period=20)
    c2 = CONFIRMATIONS['stochastic'](k_period=14, d_period=3, smooth=5)
    volume = VOLUME_INDICATORS['wae']()

    all_dates_global = sorted(set().union(*[
        set(all_data[p].index.tolist()) for p in ALL_PAIRS if p in all_data
    ]))

    print('Lade 1H Daten...')
    h1_all = load_1h_with_hours('data/1HCSV')
    print(f'{len(h1_all)} Paare mit 1H Daten geladen')

    # =====================================================
    # Baseline Configs
    # =====================================================
    baseline_configs = []

    # Referenz: ALMA(70)
    baseline_configs.append(('ALMA(70) [REF]', BASELINES['alma'](period=70)))

    # Ehlers 2-Pole Super Smoother - breite Perioden-Range
    for p in [20, 30, 40, 50, 55, 60, 65, 70, 75, 80, 90, 100, 120]:
        baseline_configs.append((f'Ehlers-SS({p})', BASELINES['ehlers_ss'](period=p)))

    total = len(baseline_configs)
    print(f'\n{"="*130}')
    print(f'  EHLERS 2-POLE SUPER SMOOTHER vs ALMA(70): {total} Configs')
    print(f'  (SL=0.75, TP=2.0, Pending=7d, BE, DD-Throttle, 24 Paare, 1H)')
    print(f'{"="*130}')

    results = []

    for i, (label, bl) in enumerate(baseline_configs):
        print(f'  [{i+1}/{total}] {label:.<30s}', end=' ', flush=True)

        t, e, cap = backtest_with_baseline(all_data, all_dates_global, bl, c1, c2, volume, h1_all)
        m = calc_metrics(t, e, cap)
        ratio = m['cagr'] / abs(m['max_drawdown']) if m['max_drawdown'] != 0 else 0

        results.append({
            'label': label, 'cagr': m['cagr'], 'dd': m['max_drawdown'],
            'pf': m['profit_factor'], 'ratio': ratio,
            'trades': m['total_trades'], 'wr': m['win_rate'],
        })
        print(f'CAGR={m["cagr"]:+.1f}% DD={m["max_drawdown"]:.1f}% PF={m["profit_factor"]:.2f} '
              f'C/D={ratio:.2f} Trades={m["total_trades"]} WR={m["win_rate"]:.1f}%')

    # =====================================================
    # Ranking nach PF
    # =====================================================
    results_pf = sorted(results, key=lambda x: x['pf'], reverse=True)
    print(f'\n{"="*130}')
    print(f'  RANKING nach PF')
    print(f'{"="*130}')
    print(f'  {"#":>3s} {"Baseline":>25s} {"CAGR":>8s} {"MaxDD":>8s} {"PF":>6s} '
          f'{"C/D":>7s} {"Trades":>7s} {"WR":>6s}')
    print(f'  {"---":>3s} {"-"*25} {"-"*8} {"-"*8} {"-"*6} {"-"*7} {"-"*7} {"-"*6}')

    for rank, r in enumerate(results_pf, 1):
        marker = ' <-- AKTUELL' if 'REF' in r['label'] else ''
        print(f'  {rank:>3d} {r["label"]:>25s} {r["cagr"]:>+7.1f}% {r["dd"]:>7.1f}% '
              f'{r["pf"]:>5.2f} {r["ratio"]:>6.2f} {r["trades"]:>7d} {r["wr"]:>5.1f}%{marker}')

    # Ranking nach C/D
    results_cd = sorted(results, key=lambda x: x['ratio'], reverse=True)
    print(f'\n{"="*130}')
    print(f'  RANKING nach C/D')
    print(f'{"="*130}')
    print(f'  {"#":>3s} {"Baseline":>25s} {"CAGR":>8s} {"MaxDD":>8s} {"PF":>6s} '
          f'{"C/D":>7s} {"Trades":>7s} {"WR":>6s}')
    print(f'  {"---":>3s} {"-"*25} {"-"*8} {"-"*8} {"-"*6} {"-"*7} {"-"*7} {"-"*6}')

    for rank, r in enumerate(results_cd, 1):
        marker = ' <-- AKTUELL' if 'REF' in r['label'] else ''
        print(f'  {rank:>3d} {r["label"]:>25s} {r["cagr"]:>+7.1f}% {r["dd"]:>7.1f}% '
              f'{r["pf"]:>5.2f} {r["ratio"]:>6.2f} {r["trades"]:>7d} {r["wr"]:>5.1f}%{marker}')

    elapsed = (datetime.now() - t0).total_seconds()
    print(f'\n  Gesamtzeit: {elapsed:.0f}s')
