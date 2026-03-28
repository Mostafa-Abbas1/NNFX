"""
RSI TOP 10 PAARE TEST
======================
1. Identifiziere die 10 profitabelsten Paare (basierend auf OOS Profit Factor)
2. Teste die RSI-Strategie nur auf diesen 10 Paaren
3. Vergleiche mit allen 21 Paaren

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


def calc_per_pair(trades):
    """Berechne Metriken pro Paar."""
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
        avg_pnl = group['pnl'].mean()
        results[pair] = {
            'trades': n, 'win_rate': wr, 'profit_factor': pf,
            'avg_r': avg_r, 'total_pnl': total_pnl, 'avg_pnl': avg_pnl
        }
    return results


def main():
    cfg = STRATEGY_CONFIG

    print("\n" + "=" * 100)
    print("  RSI TOP 10 PAARE - IDENTIFIKATION & BACKTEST")
    print("=" * 100)
    print(f"  IS: {IS_START} bis {IS_END}  |  OOS: {OOS_START} bis {OOS_END}")
    print(f"  Strategie: ALMA(50) + RSI(14) [55/45] + WAE")
    print(f"  Exit: SL 1.5 ATR | TP 2.0 ATR (50%) | Trail 2.0 ATR")
    print("=" * 100)

    # Load
    print("\n[1/7] Lade Daten...")
    pairs_data = load_all_pairs('data')
    fx_pairs = {k: v for k, v in pairs_data.items()
                if k not in ['BTCUSD', 'ETHUSD', 'BRENTCMDUSD']
                and k not in cfg['excluded_pairs']}
    print(f"  {len(fx_pairs)} Paare geladen")

    # Split
    print("\n[2/7] Teile Daten...")
    is_pairs = {}
    oos_pairs = {}
    for pair, df in fx_pairs.items():
        is_df = filter_date_range(df, IS_START, IS_END)
        oos_df = filter_date_range(df, OOS_START, OOS_END)
        if len(is_df) > 50: is_pairs[pair] = is_df
        if len(oos_df) > 50: oos_pairs[pair] = oos_df
    print(f"  IS: {len(is_pairs)} | OOS: {len(oos_pairs)} Paare")

    # Alle 21 Paare IS + OOS
    print("\n[3/7] RSI alle 21 Paare IS...")
    all_is_t, all_is_e, all_is_c = run_strategy_with_rsi(is_pairs)
    print(f"  {len(all_is_t)} Trades, ${all_is_c:,.0f}")

    print("[4/7] RSI alle 21 Paare OOS...")
    all_oos_t, all_oos_e, all_oos_c = run_strategy_with_rsi(oos_pairs)
    print(f"  {len(all_oos_t)} Trades, ${all_oos_c:,.0f}")

    # Per-Pair Analyse
    print("\n[5/7] Paar-Analyse...")
    is_per_pair = calc_per_pair(all_is_t)
    oos_per_pair = calc_per_pair(all_oos_t)

    # Ranking: Kombinierter Score aus IS + OOS
    all_pair_names = sorted(set(list(is_per_pair.keys()) + list(oos_per_pair.keys())))

    pair_scores = []
    for pair in all_pair_names:
        is_m = is_per_pair.get(pair, {'profit_factor': 0, 'win_rate': 0, 'avg_r': 0, 'trades': 0, 'total_pnl': 0, 'avg_pnl': 0})
        oos_m = oos_per_pair.get(pair, {'profit_factor': 0, 'win_rate': 0, 'avg_r': 0, 'trades': 0, 'total_pnl': 0, 'avg_pnl': 0})

        # Stabilitaet: OOS PF / IS PF
        if is_m['profit_factor'] > 0 and not np.isinf(is_m['profit_factor']):
            pf_ratio = oos_m['profit_factor'] / is_m['profit_factor']
        else:
            pf_ratio = 0

        pair_scores.append({
            'pair': pair,
            'is_trades': is_m['trades'],
            'is_pf': is_m['profit_factor'],
            'is_wr': is_m['win_rate'],
            'is_avg_r': is_m['avg_r'],
            'is_total_pnl': is_m['total_pnl'],
            'oos_trades': oos_m['trades'],
            'oos_pf': oos_m['profit_factor'],
            'oos_wr': oos_m['win_rate'],
            'oos_avg_r': oos_m['avg_r'],
            'oos_total_pnl': oos_m['total_pnl'],
            'pf_ratio': pf_ratio,
        })

    # Sortiere nach OOS Profit Factor (primaeres Kriterium)
    pair_scores.sort(key=lambda x: x['oos_pf'], reverse=True)

    # Print Ranking aller 21 Paare
    print("\n" + "=" * 100)
    print("  ALLE 21 PAARE - RANKING NACH OOS PROFIT FACTOR")
    print("=" * 100)
    print(f"\n  {'#':>3} {'Paar':<10} {'IS Tr':>6} {'IS PF':>7} {'IS WR':>7} {'IS PnL':>9} | {'OOS Tr':>6} {'OOS PF':>7} {'OOS WR':>7} {'OOS PnL':>9} | {'PF Rat':>7}")
    print(f"  {'-'*3} {'-'*10} {'-'*6} {'-'*7} {'-'*7} {'-'*9} | {'-'*6} {'-'*7} {'-'*7} {'-'*9} | {'-'*7}")

    for i, p in enumerate(pair_scores):
        marker = " <--" if i < 10 else ""
        is_pf_str = f"{p['is_pf']:.2f}" if not np.isinf(p['is_pf']) else "inf"
        oos_pf_str = f"{p['oos_pf']:.2f}" if not np.isinf(p['oos_pf']) else "inf"
        pf_rat_str = f"{p['pf_ratio']:.2f}x" if not np.isinf(p['pf_ratio']) else "inf"
        print(f"  {i+1:>3} {p['pair']:<10} {p['is_trades']:>6} {is_pf_str:>7} {p['is_wr']:>6.1f}% {p['is_total_pnl']:>+8.1f}% | {p['oos_trades']:>6} {oos_pf_str:>7} {p['oos_wr']:>6.1f}% {p['oos_total_pnl']:>+8.1f}% | {pf_rat_str:>7}{marker}")

    # Top 10 identifizieren
    top10_pairs = [p['pair'] for p in pair_scores[:10]]
    bottom_pairs = [p['pair'] for p in pair_scores[10:]]

    print(f"\n  TOP 10 PAARE: {', '.join(top10_pairs)}")
    print(f"  ENTFERNT:     {', '.join(bottom_pairs)}")

    # Top 10 Paare filtern
    is_top10 = {k: v for k, v in is_pairs.items() if k in top10_pairs}
    oos_top10 = {k: v for k, v in oos_pairs.items() if k in top10_pairs}

    # Backtest nur auf Top 10
    print(f"\n[6/7] RSI Top 10 IS...")
    t10_is_t, t10_is_e, t10_is_c = run_strategy_with_rsi(is_top10)
    print(f"  {len(t10_is_t)} Trades, ${t10_is_c:,.0f}")

    print("[7/7] RSI Top 10 OOS...")
    t10_oos_t, t10_oos_e, t10_oos_c = run_strategy_with_rsi(oos_top10)
    print(f"  {len(t10_oos_t)} Trades, ${t10_oos_c:,.0f}")

    # Metrics
    all_is = calc_metrics(all_is_t, all_is_e, all_is_c)
    all_oos = calc_metrics(all_oos_t, all_oos_e, all_oos_c)
    t10_is = calc_metrics(t10_is_t, t10_is_e, t10_is_c)
    t10_oos = calc_metrics(t10_oos_t, t10_oos_e, t10_oos_c)

    # Vergleich
    print("\n" + "=" * 100)
    print("  VERGLEICH: ALLE 21 PAARE  vs  TOP 10 PAARE")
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

    header = f"  {'Metrik':<20} {'21P IS':>12} {'21P OOS':>12} {'T10 IS':>12} {'T10 OOS':>12} {'Diff OOS':>10}"
    print(f"\n{header}")
    print(f"  {'-' * 20} {'-' * 12} {'-' * 12} {'-' * 12} {'-' * 12} {'-' * 10}")

    for label, key, suffix, fmt in rows:
        ai = all_is[key]; ao = all_oos[key]
        ti = t10_is[key]; to_ = t10_oos[key]

        if key == 'total_trades':
            diff = to_ - ao
            print(f"  {label:<20} {ai:>9d}{suffix:>3} {ao:>9d}{suffix:>3} {ti:>9d}{suffix:>3} {to_:>9d}{suffix:>3} {diff:>+7d}   ")
        else:
            diff = to_ - ao
            diff_str = f"{diff:+{fmt}}"
            ai_str = f"{ai:{fmt}}"
            ao_str = f"{ao:{fmt}}"
            ti_str = f"{ti:{fmt}}"
            to_str = f"{to_:{fmt}}"
            print(f"  {label:<20} {ai_str:>9}{suffix:<3} {ao_str:>9}{suffix:<3} {ti_str:>9}{suffix:<3} {to_str:>9}{suffix:<3} {diff_str:>10}")

    # OOS/IS Ratio
    def ratio(oos, is_val):
        if is_val == 0 or np.isinf(is_val): return 0
        return oos / is_val

    print(f"\n  OOS/IS RATIO:")
    print(f"    {'Metrik':<20} {'21P OOS/IS':>14} {'T10 OOS/IS':>14} {'Besser?':>10}")
    print(f"    {'-' * 20} {'-' * 14} {'-' * 14} {'-' * 10}")

    for label, key in [('CAGR', 'cagr'), ('Win Rate', 'win_rate'),
                        ('Profit Factor', 'profit_factor'), ('Expectancy', 'expectancy')]:
        ar = ratio(all_oos[key], all_is[key])
        tr = ratio(t10_oos[key], t10_is[key])
        better = "JA" if tr > ar else "NEIN"
        print(f"    {label:<20} {ar:>10.2f}x    {tr:>10.2f}x    {better:>10}")

    # RRR
    print(f"\n  RISK-REWARD ANALYSE:")
    for label, m in [('21 Paare IS', all_is), ('21 Paare OOS', all_oos),
                     ('Top 10 IS', t10_is), ('Top 10 OOS', t10_oos)]:
        aw = m['avg_win']
        al = abs(m['avg_loss']) if m['avg_loss'] != 0 else 1
        rrr = aw / al
        print(f"    {label:<16} Avg Win: {m['avg_win']:>+.2f}%  Avg Loss: {m['avg_loss']:>+.2f}%  RRR: {rrr:.2f}")

    # Exit Reasons
    for label, m in [('21P OOS', all_oos), ('T10 OOS', t10_oos)]:
        tdf = m['trades_df']
        if len(tdf) > 0 and 'exit_reason' in tdf.columns:
            print(f"\n  EXIT-GRUENDE ({label}):")
            for reason, group in tdf.groupby('exit_reason'):
                pct = len(group) / len(tdf) * 100
                avg_pnl = group['pnl'].mean()
                print(f"    {reason:<20} {len(group):>5} ({pct:>5.1f}%)  Avg PnL: {avg_pnl:>+.2f}%")

    # Gesamt-Stabilitaet
    all_stab = np.mean([ratio(all_oos['cagr'], all_is['cagr']),
                         ratio(all_oos['win_rate'], all_is['win_rate']),
                         ratio(all_oos['profit_factor'], all_is['profit_factor'])])
    t10_stab = np.mean([ratio(t10_oos['cagr'], t10_is['cagr']),
                         ratio(t10_oos['win_rate'], t10_is['win_rate']),
                         ratio(t10_oos['profit_factor'], t10_is['profit_factor'])])

    print(f"\n  GESAMT-STABILITAET:")
    print(f"    Alle 21 Paare:  {all_stab:.2f}x")
    print(f"    Top 10 Paare:   {t10_stab:.2f}x")
    if t10_stab > all_stab:
        print(f"    -> Top 10 ist STABILER ({t10_stab - all_stab:+.2f}x)")
    else:
        print(f"    -> 21 Paare ist STABILER ({all_stab - t10_stab:+.2f}x)")

    # Plot
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle('Alle 21 Paare vs Top 10 Paare: IS/OOS', fontsize=14, fontweight='bold')

    plots = [
        (axes[0, 0], all_is, 'Alle 21 Paare - In-Sample', '#2196F3'),
        (axes[0, 1], all_oos, 'Alle 21 Paare - Out-of-Sample', '#FF9800'),
        (axes[1, 0], t10_is, 'Top 10 Paare - In-Sample', '#4CAF50'),
        (axes[1, 1], t10_oos, 'Top 10 Paare - Out-of-Sample', '#E91E63'),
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
    filepath = Path('results') / 'rsi_top10_pairs.png'
    filepath.parent.mkdir(exist_ok=True)
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  Equity Curves gespeichert: {filepath}")

    print("\n" + "=" * 100)
    print("  TEST ABGESCHLOSSEN")
    print("=" * 100)


if __name__ == "__main__":
    main()
