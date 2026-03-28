"""
Ehlers 2-Pole Super Smoother MIT ATR Bands vs ALMA(70)
=======================================================
Signal: Preis kreuzt das obere/untere Band (nicht Center-Linie).
Baseline Value = Center-Linie (fuer MaxDist, Trend-Check).
Testet Perioden x ATR-Multiplikatoren.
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

    # Referenzen
    baseline_configs.append(('ALMA(70) [REF]', BASELINES['alma'](period=70)))
    baseline_configs.append(('Ehlers-SS(50) [REF]', BASELINES['ehlers_ss'](period=50)))
    baseline_configs.append(('Ehlers-SS(60) [REF]', BASELINES['ehlers_ss'](period=60)))

    # Ehlers SS mit ATR Bands - verschiedene Perioden x ATR-Multiplikatoren
    periods = [40, 50, 60, 70]
    atr_mults = [0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 2.00]

    for p in periods:
        for m in atr_mults:
            baseline_configs.append(
                (f'ESS-B({p},x{m:.2f})',
                 BASELINES['ehlers_ss_bands'](period=p, atr_mult=m))
            )

    total = len(baseline_configs)
    print(f'\n{"="*130}')
    print(f'  EHLERS SS MIT ATR BANDS: {total} Configs')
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
    # Heatmap PF: Period x ATR Mult
    # =====================================================
    print(f'\n{"="*130}')
    print(f'  HEATMAP: PF (Ehlers SS + ATR Bands)')
    print(f'{"="*130}')

    # Build lookup
    pf_map = {}
    cd_map = {}
    for r in results:
        if 'ESS-B' in r['label']:
            # Parse period and mult from label
            parts = r['label'].replace('ESS-B(', '').replace(')', '').split(',x')
            p = int(parts[0])
            m = float(parts[1])
            pf_map[(p, m)] = r['pf']
            cd_map[(p, m)] = r['ratio']

    header = '  Period'
    for m in atr_mults:
        header += f'  x{m:.2f}'
    print(header)
    print(f'  {"-"*7}' + f'{"-"*7}' * len(atr_mults))

    for p in periods:
        row = f'  {p:>5d} '
        for m in atr_mults:
            val = pf_map.get((p, m), 0)
            row += f'  {val:.2f}'
        print(row)

    print(f'\n  HEATMAP: C/D (Ehlers SS + ATR Bands)')
    print(f'  {"-"*7}' + f'{"-"*7}' * len(atr_mults))
    print(header)
    print(f'  {"-"*7}' + f'{"-"*7}' * len(atr_mults))

    for p in periods:
        row = f'  {p:>5d} '
        for m in atr_mults:
            val = cd_map.get((p, m), 0)
            row += f'  {val:.2f}'
        print(row)

    # =====================================================
    # Rankings
    # =====================================================
    results_pf = sorted(results, key=lambda x: x['pf'], reverse=True)
    print(f'\n{"="*130}')
    print(f'  TOP 15 RANKING nach PF')
    print(f'{"="*130}')
    print(f'  {"#":>3s} {"Baseline":>25s} {"CAGR":>8s} {"MaxDD":>8s} {"PF":>6s} '
          f'{"C/D":>7s} {"Trades":>7s} {"WR":>6s}')
    print(f'  {"---":>3s} {"-"*25} {"-"*8} {"-"*8} {"-"*6} {"-"*7} {"-"*7} {"-"*6}')

    for rank, r in enumerate(results_pf[:15], 1):
        marker = ' <--' if 'REF' in r['label'] else ''
        print(f'  {rank:>3d} {r["label"]:>25s} {r["cagr"]:>+7.1f}% {r["dd"]:>7.1f}% '
              f'{r["pf"]:>5.2f} {r["ratio"]:>6.2f} {r["trades"]:>7d} {r["wr"]:>5.1f}%{marker}')

    results_cd = sorted(results, key=lambda x: x['ratio'], reverse=True)
    print(f'\n{"="*130}')
    print(f'  TOP 15 RANKING nach C/D')
    print(f'{"="*130}')
    print(f'  {"#":>3s} {"Baseline":>25s} {"CAGR":>8s} {"MaxDD":>8s} {"PF":>6s} '
          f'{"C/D":>7s} {"Trades":>7s} {"WR":>6s}')
    print(f'  {"---":>3s} {"-"*25} {"-"*8} {"-"*8} {"-"*6} {"-"*7} {"-"*7} {"-"*6}')

    for rank, r in enumerate(results_cd[:15], 1):
        marker = ' <--' if 'REF' in r['label'] else ''
        print(f'  {rank:>3d} {r["label"]:>25s} {r["cagr"]:>+7.1f}% {r["dd"]:>7.1f}% '
              f'{r["pf"]:>5.2f} {r["ratio"]:>6.2f} {r["trades"]:>7d} {r["wr"]:>5.1f}%{marker}')

    elapsed = (datetime.now() - t0).total_seconds()
    print(f'\n  Gesamtzeit: {elapsed:.0f}s')
