"""
RSI PAAR-RANKING - DETAILANALYSE
=================================
Strategie: ALMA(50) + RSI(14) [55/45] + WAE
Exit: SL 1.5 ATR | TP 2.0 ATR (50%) | Trail 2.0 ATR
Risk: 1.5% | Baseline Distance: 2.5 ATR | Friday Filter

Teste alle 21 Paare einzeln IS und OOS.
Ranke nach IS und OOS Profitabilitaet separat.
Identifiziere Paare die in BEIDEN Phasen profitabel sind.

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
    """Detaillierte Metriken pro Paar."""
    if not trades:
        return {}

    trades_df = pd.DataFrame([{
        'pair': t.pair, 'pnl': t.total_pnl_percent * 100, 'r': t.r_multiple,
        'exit_reason': t.exit_reason, 'holding_days': t.holding_days
    } for t in trades])

    results = {}
    for pair, group in trades_df.groupby('pair'):
        n = len(group)
        wins = len(group[group['pnl'] > 0])
        losses = len(group[group['pnl'] < 0])
        wr = wins / n * 100 if n > 0 else 0
        gp = group[group['pnl'] > 0]['pnl'].sum()
        gl = abs(group[group['pnl'] < 0]['pnl'].sum())
        pf = gp / gl if gl > 0 else float('inf')
        avg_r = group['r'].mean()
        total_pnl = group['pnl'].sum()
        avg_pnl = group['pnl'].mean()
        avg_win = group[group['pnl'] > 0]['pnl'].mean() if wins > 0 else 0
        avg_loss = group[group['pnl'] < 0]['pnl'].mean() if losses > 0 else 0
        avg_hold = group['holding_days'].mean()

        # Trail vs SL ratio
        trail_trades = len(group[group['exit_reason'] == 'trailing_stop'])
        sl_trades = len(group[group['exit_reason'] == 'stop_loss'])
        trail_pct = trail_trades / n * 100 if n > 0 else 0

        results[pair] = {
            'trades': n, 'wins': wins, 'losses': losses,
            'win_rate': wr, 'profit_factor': pf,
            'avg_r': avg_r, 'total_pnl': total_pnl, 'avg_pnl': avg_pnl,
            'avg_win': avg_win, 'avg_loss': avg_loss,
            'avg_hold': avg_hold, 'trail_pct': trail_pct,
        }
    return results


def main():
    cfg = STRATEGY_CONFIG

    print("\n" + "=" * 120)
    print("  RSI PAAR-RANKING - DETAILANALYSE")
    print("=" * 120)
    print(f"  Strategie:  ALMA(50) + RSI(14) [55/45] + WAE")
    print(f"  Exit:       SL {cfg['sl_atr']} ATR | TP {cfg['partial_tp_atr']} ATR (50%) | Trail {cfg['trailing_sl_atr']} ATR")
    print(f"  Risk:       {cfg['risk_per_trade']*100:.1f}% | Baseline Dist: {cfg['max_baseline_distance_atr']} ATR | Friday Filter")
    print(f"  Excluded:   {', '.join(cfg['excluded_pairs'])}")
    print(f"  Perioden:   IS {IS_START} bis {IS_END} | OOS {OOS_START} bis {OOS_END}")
    print("=" * 120)

    # Load
    print("\n[1/4] Lade Daten...")
    pairs_data = load_all_pairs('data')
    fx_pairs = {k: v for k, v in pairs_data.items()
                if k not in ['BTCUSD', 'ETHUSD', 'BRENTCMDUSD']
                and k not in cfg['excluded_pairs']}
    print(f"  {len(fx_pairs)} Paare")

    # Split
    print("[2/4] Teile Daten...")
    is_pairs = {}
    oos_pairs = {}
    for pair, df in fx_pairs.items():
        is_df = filter_date_range(df, IS_START, IS_END)
        oos_df = filter_date_range(df, OOS_START, OOS_END)
        if len(is_df) > 50: is_pairs[pair] = is_df
        if len(oos_df) > 50: oos_pairs[pair] = oos_df
    print(f"  IS: {len(is_pairs)} | OOS: {len(oos_pairs)} Paare")

    # Backtest
    print("[3/4] RSI IS...")
    is_trades, is_eq, is_cap = run_strategy_with_rsi(is_pairs)
    print(f"  {len(is_trades)} Trades, ${is_cap:,.0f}")

    print("[4/4] RSI OOS...")
    oos_trades, oos_eq, oos_cap = run_strategy_with_rsi(oos_pairs)
    print(f"  {len(oos_trades)} Trades, ${oos_cap:,.0f}")

    # Per-Pair
    is_pp = calc_per_pair(is_trades)
    oos_pp = calc_per_pair(oos_trades)
    all_pair_names = sorted(set(list(is_pp.keys()) + list(oos_pp.keys())))

    # ================================================================
    # TABELLE 1: IS RANKING
    # ================================================================
    print("\n" + "=" * 120)
    print("  RANKING NACH IS PROFIT FACTOR (2010-2018)")
    print("=" * 120)
    print(f"  {'#':>3} {'Paar':<10} {'Trades':>6} {'Wins':>5} {'WR':>6} {'PF':>6} {'Avg R':>8} {'Tot PnL':>9} {'Avg Win':>8} {'Avg Los':>8} {'Trail%':>7} {'Profitabel':>11}")
    print(f"  {'-'*3} {'-'*10} {'-'*6} {'-'*5} {'-'*6} {'-'*6} {'-'*8} {'-'*9} {'-'*8} {'-'*8} {'-'*7} {'-'*11}")

    is_sorted = sorted(all_pair_names, key=lambda p: is_pp.get(p, {}).get('profit_factor', 0), reverse=True)
    for i, pair in enumerate(is_sorted):
        m = is_pp.get(pair, {'trades': 0, 'wins': 0, 'win_rate': 0, 'profit_factor': 0, 'avg_r': 0, 'total_pnl': 0, 'avg_win': 0, 'avg_loss': 0, 'trail_pct': 0})
        pf_str = f"{m['profit_factor']:.2f}" if not np.isinf(m['profit_factor']) else "inf"
        prof = "JA" if m['profit_factor'] > 1.0 else "NEIN"
        print(f"  {i+1:>3} {pair:<10} {m['trades']:>6} {m['wins']:>5} {m['win_rate']:>5.1f}% {pf_str:>6} {m['avg_r']:>+7.4f} {m['total_pnl']:>+8.1f}% {m['avg_win']:>+7.2f}% {m['avg_loss']:>+7.2f}% {m['trail_pct']:>6.1f}% {prof:>11}")

    is_profitable = [p for p in is_sorted if is_pp.get(p, {}).get('profit_factor', 0) > 1.0]
    is_unprofitable = [p for p in is_sorted if is_pp.get(p, {}).get('profit_factor', 0) <= 1.0]
    print(f"\n  IS Profitabel (PF > 1.0): {len(is_profitable)} -> {', '.join(is_profitable)}")
    print(f"  IS Unprofitabel:          {len(is_unprofitable)} -> {', '.join(is_unprofitable)}")

    # ================================================================
    # TABELLE 2: OOS RANKING
    # ================================================================
    print("\n" + "=" * 120)
    print("  RANKING NACH OOS PROFIT FACTOR (2019-2025)")
    print("=" * 120)
    print(f"  {'#':>3} {'Paar':<10} {'Trades':>6} {'Wins':>5} {'WR':>6} {'PF':>6} {'Avg R':>8} {'Tot PnL':>9} {'Avg Win':>8} {'Avg Los':>8} {'Trail%':>7} {'Profitabel':>11}")
    print(f"  {'-'*3} {'-'*10} {'-'*6} {'-'*5} {'-'*6} {'-'*6} {'-'*8} {'-'*9} {'-'*8} {'-'*8} {'-'*7} {'-'*11}")

    oos_sorted = sorted(all_pair_names, key=lambda p: oos_pp.get(p, {}).get('profit_factor', 0), reverse=True)
    for i, pair in enumerate(oos_sorted):
        m = oos_pp.get(pair, {'trades': 0, 'wins': 0, 'win_rate': 0, 'profit_factor': 0, 'avg_r': 0, 'total_pnl': 0, 'avg_win': 0, 'avg_loss': 0, 'trail_pct': 0})
        pf_str = f"{m['profit_factor']:.2f}" if not np.isinf(m['profit_factor']) else "inf"
        prof = "JA" if m['profit_factor'] > 1.0 else "NEIN"
        print(f"  {i+1:>3} {pair:<10} {m['trades']:>6} {m['wins']:>5} {m['win_rate']:>5.1f}% {pf_str:>6} {m['avg_r']:>+7.4f} {m['total_pnl']:>+8.1f}% {m['avg_win']:>+7.2f}% {m['avg_loss']:>+7.2f}% {m['trail_pct']:>6.1f}% {prof:>11}")

    oos_profitable = [p for p in oos_sorted if oos_pp.get(p, {}).get('profit_factor', 0) > 1.0]
    oos_unprofitable = [p for p in oos_sorted if oos_pp.get(p, {}).get('profit_factor', 0) <= 1.0]
    print(f"\n  OOS Profitabel (PF > 1.0): {len(oos_profitable)} -> {', '.join(oos_profitable)}")
    print(f"  OOS Unprofitabel:          {len(oos_unprofitable)} -> {', '.join(oos_unprofitable)}")

    # ================================================================
    # TABELLE 3: KOMBINIERTE SICHT
    # ================================================================
    print("\n" + "=" * 120)
    print("  KOMBINIERTE SICHT: IS + OOS PRO PAAR")
    print("=" * 120)
    print(f"  {'Paar':<10} {'IS PF':>7} {'IS WR':>7} {'IS PnL':>9} {'IS Rank':>8} | {'OOS PF':>7} {'OOS WR':>7} {'OOS PnL':>9} {'OOS Rank':>9} | {'Beide?':>7} {'PF Rat':>7}")
    print(f"  {'-'*10} {'-'*7} {'-'*7} {'-'*9} {'-'*8} | {'-'*7} {'-'*7} {'-'*9} {'-'*9} | {'-'*7} {'-'*7}")

    # Ranks berechnen
    is_rank = {p: i+1 for i, p in enumerate(is_sorted)}
    oos_rank = {p: i+1 for i, p in enumerate(oos_sorted)}

    # Sortiere nach kombiniertem Rang (IS Rank + OOS Rank)
    combined_sorted = sorted(all_pair_names, key=lambda p: is_rank.get(p, 99) + oos_rank.get(p, 99))

    both_profitable = []
    for pair in combined_sorted:
        is_m = is_pp.get(pair, {'profit_factor': 0, 'win_rate': 0, 'total_pnl': 0})
        oos_m = oos_pp.get(pair, {'profit_factor': 0, 'win_rate': 0, 'total_pnl': 0})

        is_pf = is_m['profit_factor']
        oos_pf = oos_m['profit_factor']
        is_pf_str = f"{is_pf:.2f}" if not np.isinf(is_pf) else "inf"
        oos_pf_str = f"{oos_pf:.2f}" if not np.isinf(oos_pf) else "inf"

        both = "JA" if is_pf > 1.0 and oos_pf > 1.0 else "NEIN"
        if both == "JA":
            both_profitable.append(pair)

        # PF Ratio
        if is_pf > 0 and not np.isinf(is_pf):
            pf_rat = f"{oos_pf / is_pf:.2f}x"
        else:
            pf_rat = "-"

        ir = is_rank.get(pair, '-')
        orr = oos_rank.get(pair, '-')

        print(f"  {pair:<10} {is_pf_str:>7} {is_m['win_rate']:>6.1f}% {is_m['total_pnl']:>+8.1f}% {ir:>8} | {oos_pf_str:>7} {oos_m['win_rate']:>6.1f}% {oos_m['total_pnl']:>+8.1f}% {orr:>9} | {both:>7} {pf_rat:>7}")

    print(f"\n  IN BEIDEN PHASEN PROFITABEL: {len(both_profitable)}")
    print(f"    {', '.join(both_profitable)}")

    # Top 5 IS und Top 5 OOS
    top5_is = is_sorted[:5]
    top5_oos = oos_sorted[:5]
    overlap = set(top5_is) & set(top5_oos)
    only_is = set(top5_is) - set(top5_oos)
    only_oos = set(top5_oos) - set(top5_is)

    print(f"\n  TOP 5 IS:  {', '.join(top5_is)}")
    print(f"  TOP 5 OOS: {', '.join(top5_oos)}")
    print(f"  In beiden Top 5: {', '.join(overlap) if overlap else 'KEINE'}")
    print(f"  Nur Top 5 IS:    {', '.join(only_is) if only_is else '-'}")
    print(f"  Nur Top 5 OOS:   {', '.join(only_oos) if only_oos else '-'}")

    # ================================================================
    # GESAMT-METRIKEN
    # ================================================================
    all_is_m = calc_metrics(is_trades, is_eq, is_cap)
    all_oos_m = calc_metrics(oos_trades, oos_eq, oos_cap)

    print("\n" + "=" * 120)
    print("  GESAMT (ALLE 21 PAARE)")
    print("=" * 120)
    print(f"    {'':20} {'IS':>12} {'OOS':>12} {'OOS/IS':>10}")
    print(f"    {'-'*20} {'-'*12} {'-'*12} {'-'*10}")

    def ratio(oos, is_val):
        if is_val == 0 or np.isinf(is_val): return 0
        return oos / is_val

    for label, key, suffix, fmt in [
        ('CAGR', 'cagr', '%', '.1f'), ('Max Drawdown', 'max_drawdown', '%', '.1f'),
        ('Profit Factor', 'profit_factor', '', '.2f'), ('Win Rate', 'win_rate', '%', '.1f'),
        ('Avg R-Multiple', 'avg_r', '', '.4f'), ('Expectancy', 'expectancy', '%', '.4f'),
        ('Trades', 'total_trades', '', 'd'), ('Total Return', 'total_return', '%', '.1f')]:

        iv = all_is_m[key]; ov = all_oos_m[key]
        if key == 'total_trades':
            print(f"    {label:<20} {iv:>9d}{suffix:>3} {ov:>9d}{suffix:>3}")
        else:
            r = ratio(ov, iv)
            iv_str = f"{iv:{fmt}}"
            ov_str = f"{ov:{fmt}}"
            print(f"    {label:<20} {iv_str:>9}{suffix:<3} {ov_str:>9}{suffix:<3} {r:>9.2f}x")

    stab = np.mean([ratio(all_oos_m['cagr'], all_is_m['cagr']),
                     ratio(all_oos_m['win_rate'], all_is_m['win_rate']),
                     ratio(all_oos_m['profit_factor'], all_is_m['profit_factor'])])
    print(f"\n    Gesamt-Stabilitaet: {stab:.2f}x")

    print("\n" + "=" * 120)
    print("  ANALYSE ABGESCHLOSSEN")
    print("=" * 120)


if __name__ == "__main__":
    main()
