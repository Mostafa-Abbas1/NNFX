"""
Ichimoku Baseline-Varianten Test
================================
6 Ichimoku-basierte Baselines mit verschiedenen Perioden vs ALMA(70).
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

    # 1. Kijun-Sen (verschiedene Perioden)
    for p in [9, 14, 20, 26, 30, 40, 52]:
        baseline_configs.append((f'Kijun({p})', BASELINES['kijun_sen'](period=p)))

    # 2. Tenkan-Sen (verschiedene Perioden)
    for p in [5, 7, 9, 12, 14, 20]:
        baseline_configs.append((f'Tenkan({p})', BASELINES['tenkan_sen'](period=p)))

    # 3. TK Cross (verschiedene Tenkan/Kijun Kombinationen)
    for tk, kj in [(9, 26), (7, 20), (9, 20), (12, 26), (9, 30), (14, 30), (7, 14)]:
        baseline_configs.append((f'TK({tk}/{kj})', BASELINES['tk_cross'](tenkan_period=tk, kijun_period=kj)))

    # 4. Kumo Breakout (verschiedene Perioden)
    for tk, kj, sb in [(9, 26, 52), (7, 20, 40), (9, 20, 40), (12, 26, 52), (9, 30, 60)]:
        baseline_configs.append((f'Kumo({tk}/{kj}/{sb})', BASELINES['kumo_breakout'](
            tenkan_period=tk, kijun_period=kj, senkou_b_period=sb)))

    # 5. Kumo + Chikou (verschiedene Perioden)
    for tk, kj, sb, ch in [(9, 26, 52, 26), (7, 20, 40, 20), (9, 20, 40, 26), (12, 26, 52, 26)]:
        baseline_configs.append((f'KumoChk({tk}/{kj}/{sb}/{ch})', BASELINES['kumo_chikou'](
            tenkan_period=tk, kijun_period=kj, senkou_b_period=sb, chikou_period=ch)))

    # 6. Kijun + Cloud Filter (verschiedene Perioden)
    for tk, kj, sb in [(9, 26, 52), (7, 20, 40), (9, 20, 40), (12, 26, 52), (9, 30, 60)]:
        baseline_configs.append((f'KijunCloud({tk}/{kj}/{sb})', BASELINES['kijun_cloud'](
            tenkan_period=tk, kijun_period=kj, senkou_b_period=sb)))

    total = len(baseline_configs)
    print(f'\n{"="*130}')
    print(f'  ICHIMOKU BASELINE-VERGLEICH: {total} Configs')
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
    # Rankings
    # =====================================================

    # Top nach PF
    results_pf = sorted(results, key=lambda x: x['pf'], reverse=True)
    print(f'\n{"="*130}')
    print(f'  TOP 15 RANKING nach PF')
    print(f'{"="*130}')
    print(f'  {"#":>3s} {"Baseline":>30s} {"CAGR":>8s} {"MaxDD":>8s} {"PF":>6s} '
          f'{"C/D":>7s} {"Trades":>7s} {"WR":>6s}')
    print(f'  {"---":>3s} {"-"*30} {"-"*8} {"-"*8} {"-"*6} {"-"*7} {"-"*7} {"-"*6}')

    for rank, r in enumerate(results_pf[:15], 1):
        marker = ' <-- AKTUELL' if 'REF' in r['label'] else ''
        print(f'  {rank:>3d} {r["label"]:>30s} {r["cagr"]:>+7.1f}% {r["dd"]:>7.1f}% '
              f'{r["pf"]:>5.2f} {r["ratio"]:>6.2f} {r["trades"]:>7d} {r["wr"]:>5.1f}%{marker}')

    # Top nach C/D
    results_cd = sorted(results, key=lambda x: x['ratio'], reverse=True)
    print(f'\n{"="*130}')
    print(f'  TOP 15 RANKING nach C/D')
    print(f'{"="*130}')
    print(f'  {"#":>3s} {"Baseline":>30s} {"CAGR":>8s} {"MaxDD":>8s} {"PF":>6s} '
          f'{"C/D":>7s} {"Trades":>7s} {"WR":>6s}')
    print(f'  {"---":>3s} {"-"*30} {"-"*8} {"-"*8} {"-"*6} {"-"*7} {"-"*7} {"-"*6}')

    for rank, r in enumerate(results_cd[:15], 1):
        marker = ' <-- AKTUELL' if 'REF' in r['label'] else ''
        print(f'  {rank:>3d} {r["label"]:>30s} {r["cagr"]:>+7.1f}% {r["dd"]:>7.1f}% '
              f'{r["pf"]:>5.2f} {r["ratio"]:>6.2f} {r["trades"]:>7d} {r["wr"]:>5.1f}%{marker}')

    # Beste pro Ichimoku-Variante
    print(f'\n{"="*130}')
    print(f'  BESTE PRO ICHIMOKU-VARIANTE (nach PF)')
    print(f'{"="*130}')
    variants = {
        'ALMA [REF]': [r for r in results if 'ALMA' in r['label']],
        'Kijun-Sen': [r for r in results if r['label'].startswith('Kijun(')],
        'Tenkan-Sen': [r for r in results if r['label'].startswith('Tenkan(')],
        'TK Cross': [r for r in results if r['label'].startswith('TK(')],
        'Kumo Breakout': [r for r in results if r['label'].startswith('Kumo(')],
        'Kumo+Chikou': [r for r in results if r['label'].startswith('KumoChk(')],
        'Kijun+Cloud': [r for r in results if r['label'].startswith('KijunCloud(')],
    }

    for vname, vresults in variants.items():
        if not vresults:
            continue
        best = sorted(vresults, key=lambda x: x['pf'], reverse=True)[0]
        print(f'  {vname:>15s}: {best["label"]:>30s}  PF={best["pf"]:.2f}  C/D={best["ratio"]:.2f}  '
              f'CAGR={best["cagr"]:+.1f}%  DD={best["dd"]:.1f}%  Trades={best["trades"]}')

    elapsed = (datetime.now() - t0).total_seconds()
    print(f'\n  Gesamtzeit: {elapsed:.0f}s')
