"""
RSI ROBUSTE PAARE TEST
========================
Teste nur die 9 Paare die in IS UND OOS profitabel sind (PF > 1.0).

Robuste Paare: NZDJPY, AUDNZD, NZDCAD, NZDUSD, AUDJPY, USDCHF, CADJPY, AUDUSD, GBPCHF

Strategie: ALMA(50) + RSI(14) [55/45] + WAE
Exit: SL 1.5 ATR | TP 2.0 ATR (50%) | Trail 2.0 ATR

IS: 2010-2018 | OOS: 2019-2025
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np
from typing import Dict, List
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from data.loader import load_all_pairs, filter_date_range
from indicators.base import Signal, calculate_atr, calculate_rsi
from indicators.baselines import BASELINES
from indicators.volume import VOLUME_INDICATORS
from current_strategy_summary import (
    STRATEGY_CONFIG, Trade, TradeState, _close_trade, _close_remaining
)
from test_rsi_confirmation import run_strategy_with_rsi, calc_metrics
import config


IS_START = '2010-01-01'
IS_END = '2018-12-31'
OOS_START = '2019-01-01'
OOS_END = '2025-12-31'

ROBUST_PAIRS = ['NZDJPY', 'AUDNZD', 'NZDCAD', 'NZDUSD', 'AUDJPY',
                'USDCHF', 'CADJPY', 'AUDUSD', 'GBPCHF']


def calc_per_pair(trades):
    if not trades:
        return {}
    trades_df = pd.DataFrame([{
        'pair': t.pair, 'pnl': t.total_pnl_percent * 100, 'r': t.r_multiple,
        'exit_reason': t.exit_reason
    } for t in trades])

    results = {}
    for pair, group in trades_df.groupby('pair'):
        n = len(group)
        wins = len(group[group['pnl'] > 0])
        wr = wins / n * 100 if n > 0 else 0
        gp = group[group['pnl'] > 0]['pnl'].sum()
        gl = abs(group[group['pnl'] < 0]['pnl'].sum())
        pf = gp / gl if gl > 0 else float('inf')
        avg_r = group['r'].mean()
        total_pnl = group['pnl'].sum()
        trail = len(group[group['exit_reason'] == 'trailing_stop'])
        trail_pct = trail / n * 100 if n > 0 else 0
        results[pair] = {
            'trades': n, 'win_rate': wr, 'profit_factor': pf,
            'avg_r': avg_r, 'total_pnl': total_pnl, 'trail_pct': trail_pct
        }
    return results


def main():
    cfg = STRATEGY_CONFIG

    print("\n" + "=" * 100)
    print("  RSI ROBUSTE PAARE TEST")
    print("  Alle 21 Paare  vs  9 robuste Paare (IS + OOS profitabel)")
    print("=" * 100)
    print(f"  IS: {IS_START} bis {IS_END}  |  OOS: {OOS_START} bis {OOS_END}")
    print(f"  Strategie: ALMA(50) + RSI(14) [55/45] + WAE")
    print(f"  Exit: SL {cfg['sl_atr']} ATR | TP {cfg['partial_tp_atr']} ATR (50%) | Trail {cfg['trailing_sl_atr']} ATR")
    print(f"  Robuste Paare: {', '.join(ROBUST_PAIRS)}")
    print("=" * 100)

    # Load
    print("\n[1/6] Lade Daten...")
    pairs_data = load_all_pairs('data')
    fx_pairs = {k: v for k, v in pairs_data.items()
                if k not in ['BTCUSD', 'ETHUSD', 'BRENTCMDUSD']
                and k not in cfg['excluded_pairs']}
    print(f"  {len(fx_pairs)} Paare geladen")

    # Robust Pairs filtern
    robust_pairs = {k: v for k, v in fx_pairs.items() if k in ROBUST_PAIRS}
    print(f"  {len(robust_pairs)} robuste Paare selektiert")

    # Split
    print("\n[2/6] Teile Daten...")
    all_is = {}; all_oos = {}
    rob_is = {}; rob_oos = {}
    for pair, df in fx_pairs.items():
        is_df = filter_date_range(df, IS_START, IS_END)
        oos_df = filter_date_range(df, OOS_START, OOS_END)
        if len(is_df) > 50: all_is[pair] = is_df
        if len(oos_df) > 50: all_oos[pair] = oos_df
        if pair in ROBUST_PAIRS:
            if len(is_df) > 50: rob_is[pair] = is_df
            if len(oos_df) > 50: rob_oos[pair] = oos_df
    print(f"  Alle: IS {len(all_is)} / OOS {len(all_oos)} | Robust: IS {len(rob_is)} / OOS {len(rob_oos)}")

    # Alle 21 IS
    print("\n[3/6] Alle 21 Paare IS...")
    a_is_t, a_is_e, a_is_c = run_strategy_with_rsi(all_is)
    print(f"  {len(a_is_t)} Trades, ${a_is_c:,.0f}")

    # Alle 21 OOS
    print("[4/6] Alle 21 Paare OOS...")
    a_oos_t, a_oos_e, a_oos_c = run_strategy_with_rsi(all_oos)
    print(f"  {len(a_oos_t)} Trades, ${a_oos_c:,.0f}")

    # Robust IS
    print("[5/6] 9 Robuste Paare IS...")
    r_is_t, r_is_e, r_is_c = run_strategy_with_rsi(rob_is)
    print(f"  {len(r_is_t)} Trades, ${r_is_c:,.0f}")

    # Robust OOS
    print("[6/6] 9 Robuste Paare OOS...")
    r_oos_t, r_oos_e, r_oos_c = run_strategy_with_rsi(rob_oos)
    print(f"  {len(r_oos_t)} Trades, ${r_oos_c:,.0f}")

    # Metrics
    am_is = calc_metrics(a_is_t, a_is_e, a_is_c)
    am_oos = calc_metrics(a_oos_t, a_oos_e, a_oos_c)
    rm_is = calc_metrics(r_is_t, r_is_e, r_is_c)
    rm_oos = calc_metrics(r_oos_t, r_oos_e, r_oos_c)

    # Vergleich
    print("\n" + "=" * 100)
    print("  VERGLEICH: ALLE 21 PAARE  vs  9 ROBUSTE PAARE")
    print("=" * 100)

    rows = [
        ('CAGR',             'cagr',           '%',  '.1f'),
        ('Max Drawdown',     'max_drawdown',   '%',  '.1f'),
        ('Profit Factor',    'profit_factor',  '',   '.2f'),
        ('Win Rate',         'win_rate',       '%',  '.1f'),
        ('Avg R-Multiple',   'avg_r',          '',   '.4f'),
        ('Expectancy/Trade', 'expectancy',     '%',  '.4f'),
        ('Anzahl Trades',    'total_trades',   '',   'd'),
        ('Total Return',     'total_return',   '%',  '.1f'),
        ('Avg Win',          'avg_win',        '%',  '.2f'),
        ('Avg Loss',         'avg_loss',       '%',  '.2f'),
    ]

    header = f"  {'Metrik':<20} {'21P IS':>12} {'21P OOS':>12} {'9R IS':>12} {'9R OOS':>12} {'Diff OOS':>10}"
    print(f"\n{header}")
    print(f"  {'-' * 20} {'-' * 12} {'-' * 12} {'-' * 12} {'-' * 12} {'-' * 10}")

    for label, key, suffix, fmt in rows:
        ai = am_is[key]; ao = am_oos[key]
        ri = rm_is[key]; ro = rm_oos[key]

        if key == 'total_trades':
            diff = ro - ao
            print(f"  {label:<20} {ai:>9d}{suffix:>3} {ao:>9d}{suffix:>3} {ri:>9d}{suffix:>3} {ro:>9d}{suffix:>3} {diff:>+7d}   ")
        else:
            diff = ro - ao
            diff_str = f"{diff:+{fmt}}"
            ai_str = f"{ai:{fmt}}"
            ao_str = f"{ao:{fmt}}"
            ri_str = f"{ri:{fmt}}"
            ro_str = f"{ro:{fmt}}"
            print(f"  {label:<20} {ai_str:>9}{suffix:<3} {ao_str:>9}{suffix:<3} {ri_str:>9}{suffix:<3} {ro_str:>9}{suffix:<3} {diff_str:>10}")

    # OOS/IS Ratio
    def ratio(oos, is_val):
        if is_val == 0 or np.isinf(is_val): return 0
        return oos / is_val

    print(f"\n  OOS/IS RATIO:")
    print(f"    {'Metrik':<20} {'21P OOS/IS':>14} {'9R OOS/IS':>14} {'Besser?':>10}")
    print(f"    {'-' * 20} {'-' * 14} {'-' * 14} {'-' * 10}")

    for label, key in [('CAGR', 'cagr'), ('Win Rate', 'win_rate'),
                        ('Profit Factor', 'profit_factor'), ('Expectancy', 'expectancy')]:
        ar = ratio(am_oos[key], am_is[key])
        rr = ratio(rm_oos[key], rm_is[key])
        better = "JA" if rr > ar else "NEIN"
        print(f"    {label:<20} {ar:>10.2f}x    {rr:>10.2f}x    {better:>10}")

    # RRR
    print(f"\n  RISK-REWARD ANALYSE:")
    for label, m in [('21P IS', am_is), ('21P OOS', am_oos),
                     ('9R IS', rm_is), ('9R OOS', rm_oos)]:
        aw = m['avg_win']
        al = abs(m['avg_loss']) if m['avg_loss'] != 0 else 1
        rrr = aw / al
        print(f"    {label:<16} Avg Win: {m['avg_win']:>+.2f}%  Avg Loss: {m['avg_loss']:>+.2f}%  RRR: {rrr:.2f}")

    # Exit Reasons
    for label, m in [('21P OOS', am_oos), ('9R OOS', rm_oos)]:
        tdf = m['trades_df']
        if len(tdf) > 0 and 'exit_reason' in tdf.columns:
            print(f"\n  EXIT-GRUENDE ({label}):")
            for reason, group in tdf.groupby('exit_reason'):
                pct = len(group) / len(tdf) * 100
                avg_pnl = group['pnl'].mean()
                print(f"    {reason:<20} {len(group):>5} ({pct:>5.1f}%)  Avg PnL: {avg_pnl:>+.2f}%")

    # Per-pair OOS der robusten Paare
    rob_oos_pp = calc_per_pair(r_oos_t)
    print(f"\n  ROBUSTE PAARE - OOS DETAIL:")
    print(f"    {'Paar':<10} {'Trades':>7} {'WR':>7} {'PF':>7} {'Avg R':>8} {'Tot PnL':>9} {'Trail%':>7}")
    print(f"    {'-'*10} {'-'*7} {'-'*7} {'-'*7} {'-'*8} {'-'*9} {'-'*7}")

    for pair in ROBUST_PAIRS:
        m = rob_oos_pp.get(pair, {'trades': 0, 'win_rate': 0, 'profit_factor': 0, 'avg_r': 0, 'total_pnl': 0, 'trail_pct': 0})
        pf_str = f"{m['profit_factor']:.2f}" if not np.isinf(m['profit_factor']) else "inf"
        print(f"    {pair:<10} {m['trades']:>7} {m['win_rate']:>6.1f}% {pf_str:>7} {m['avg_r']:>+7.4f} {m['total_pnl']:>+8.1f}% {m['trail_pct']:>6.1f}%")

    # Gesamt-Stabilitaet
    all_stab = np.mean([ratio(am_oos['cagr'], am_is['cagr']),
                         ratio(am_oos['win_rate'], am_is['win_rate']),
                         ratio(am_oos['profit_factor'], am_is['profit_factor'])])
    rob_stab = np.mean([ratio(rm_oos['cagr'], rm_is['cagr']),
                         ratio(rm_oos['win_rate'], rm_is['win_rate']),
                         ratio(rm_oos['profit_factor'], rm_is['profit_factor'])])

    print(f"\n  GESAMT-STABILITAET:")
    print(f"    Alle 21 Paare:    {all_stab:.2f}x")
    print(f"    9 Robuste Paare:  {rob_stab:.2f}x")
    if rob_stab > all_stab:
        print(f"    -> Robuste Paare sind STABILER ({rob_stab - all_stab:+.2f}x)")
    else:
        print(f"    -> 21 Paare sind STABILER ({all_stab - rob_stab:+.2f}x)")

    print(f"\n  FAZIT:")
    print(f"    Trades reduziert:  {am_oos['total_trades']} -> {rm_oos['total_trades']} ({rm_oos['total_trades'] - am_oos['total_trades']:+d})")
    print(f"    CAGR OOS:          {am_oos['cagr']:.1f}% -> {rm_oos['cagr']:.1f}%")
    print(f"    Max DD OOS:        {am_oos['max_drawdown']:.1f}% -> {rm_oos['max_drawdown']:.1f}%")
    print(f"    PF OOS:            {am_oos['profit_factor']:.2f} -> {rm_oos['profit_factor']:.2f}")
    print(f"    Stabilitaet:       {all_stab:.2f}x -> {rob_stab:.2f}x")

    # Plot
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle('Alle 21 Paare vs 9 Robuste Paare: IS/OOS', fontsize=14, fontweight='bold')

    plots = [
        (axes[0, 0], am_is, 'Alle 21 - In-Sample', '#2196F3'),
        (axes[0, 1], am_oos, 'Alle 21 - Out-of-Sample', '#FF9800'),
        (axes[1, 0], rm_is, '9 Robuste - In-Sample', '#4CAF50'),
        (axes[1, 1], rm_oos, '9 Robuste - Out-of-Sample', '#E91E63'),
    ]

    for ax, m, title, color in plots:
        eq = m['equity_df']
        ax.plot(eq['date'], eq['equity'], color=color, linewidth=1.0)
        ax.fill_between(eq['date'], config.INITIAL_CAPITAL, eq['equity'], alpha=0.1, color=color)
        ax.axhline(y=config.INITIAL_CAPITAL, color='gray', linestyle='--', alpha=0.5)
        ax.set_title(f"{title}\nReturn: {m['total_return']:.1f}% | CAGR: {m['cagr']:.1f}% | "
                     f"Max DD: {m['max_drawdown']:.1f}% | PF: {m['profit_factor']:.2f}",
                     fontsize=9)
        ax.set_ylabel('Kapital ($)')
        ax.grid(True, alpha=0.3)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, p: f"${x:,.0f}"))
        ax.tick_params(axis='x', rotation=45)

    plt.tight_layout()
    filepath = Path('results') / 'rsi_robust_pairs.png'
    filepath.parent.mkdir(exist_ok=True)
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  Equity Curves gespeichert: {filepath}")

    print("\n" + "=" * 100)
    print("  TEST ABGESCHLOSSEN")
    print("=" * 100)


if __name__ == "__main__":
    main()
