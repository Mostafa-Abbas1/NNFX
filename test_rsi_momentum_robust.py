"""
RSI + MOMENTUM(10) C2 AUF 9 ROBUSTEN PAAREN
=============================================
Kombination der zwei besten Optimierungen:
  1. Momentum(10) als C2 (bester C2-Indikator)
  2. 9 robuste Paare (in IS + OOS profitabel)

4 Varianten:
  A) 21 Paare, ohne C2 (Referenz)
  B) 21 Paare, + Momentum C2
  C) 9 Paare, ohne C2
  D) 9 Paare, + Momentum C2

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

RSI_PERIOD = 14
RSI_LONG_THRESHOLD = 55
RSI_SHORT_THRESHOLD = 45
MOMENTUM_PERIOD = 10

ROBUST_PAIRS = ['NZDJPY', 'AUDNZD', 'NZDCAD', 'NZDUSD', 'AUDJPY',
                'USDCHF', 'CADJPY', 'AUDUSD', 'GBPCHF']


def run_rsi_momentum(pairs_data: Dict[str, pd.DataFrame]) -> tuple:
    """RSI + Momentum(10) C2 Strategie."""

    cfg = STRATEGY_CONFIG
    partial_close_pct = 0.5
    initial_capital = config.INITIAL_CAPITAL

    baseline = BASELINES['alma'](period=cfg['baseline']['period'])
    volume = VOLUME_INDICATORS['wae']()

    prepared_data = {}
    for pair, df in pairs_data.items():
        df = df.copy()
        df['atr'] = calculate_atr(df, config.ATR_PERIOD)
        df = baseline.calculate(df)
        df = volume.calculate(df)
        df['rsi'] = calculate_rsi(df['close'], RSI_PERIOD)
        df['momentum'] = df['close'] - df['close'].shift(MOMENTUM_PERIOD)
        prepared_data[pair] = df

    trades: List[Trade] = []
    equity_curve = []
    capital = initial_capital

    all_dates = sorted(set().union(*[set(df.index.tolist()) for df in prepared_data.values()]))
    open_trades: Dict[str, Trade] = {}

    for date in all_dates:
        # Process open trades (identisch)
        for pair in list(open_trades.keys()):
            if pair not in prepared_data:
                continue
            df = prepared_data[pair]
            if date not in df.index:
                continue

            idx = df.index.get_loc(date)
            trade = open_trades[pair]
            high = df['high'].iloc[idx]
            low = df['low'].iloc[idx]
            close = df['close'].iloc[idx]
            current_atr = df['atr'].iloc[idx] if not pd.isna(df['atr'].iloc[idx]) else trade.atr_at_entry

            if trade.state == TradeState.OPEN:
                if trade.direction == Signal.LONG:
                    if low <= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, "stop_loss", cfg['risk_per_trade'])
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue
                    tp_level = trade.entry_price + (trade.atr_at_entry * cfg['partial_tp_atr'])
                    if high >= tp_level:
                        sl_dist = abs(trade.entry_price - trade.initial_sl)
                        profit_dist = tp_level - trade.entry_price
                        r_mult = profit_dist / sl_dist if sl_dist > 0 else 0
                        trade.partial_pnl_percent = (cfg['risk_per_trade'] * r_mult) * partial_close_pct
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL
                        new_trailing_sl = close - (current_atr * cfg['trailing_sl_atr'])
                        if new_trailing_sl > trade.current_sl:
                            trade.current_sl = new_trailing_sl
                else:
                    if high >= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, "stop_loss", cfg['risk_per_trade'])
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue
                    tp_level = trade.entry_price - (trade.atr_at_entry * cfg['partial_tp_atr'])
                    if low <= tp_level:
                        sl_dist = abs(trade.entry_price - trade.initial_sl)
                        profit_dist = trade.entry_price - tp_level
                        r_mult = profit_dist / sl_dist if sl_dist > 0 else 0
                        trade.partial_pnl_percent = (cfg['risk_per_trade'] * r_mult) * partial_close_pct
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL
                        new_trailing_sl = close + (current_atr * cfg['trailing_sl_atr'])
                        if new_trailing_sl < trade.current_sl:
                            trade.current_sl = new_trailing_sl

            elif trade.state == TradeState.PARTIAL:
                if trade.direction == Signal.LONG:
                    if low <= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, "trailing_stop", cfg['risk_per_trade'], partial_close_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue
                    new_trailing_sl = close - (current_atr * cfg['trailing_sl_atr'])
                    if new_trailing_sl > trade.current_sl:
                        trade.current_sl = new_trailing_sl
                else:
                    if high >= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, "trailing_stop", cfg['risk_per_trade'], partial_close_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue
                    new_trailing_sl = close + (current_atr * cfg['trailing_sl_atr'])
                    if new_trailing_sl < trade.current_sl:
                        trade.current_sl = new_trailing_sl

        # Entry Signals
        for pair, df in prepared_data.items():
            if pair in open_trades:
                continue
            if date not in df.index:
                continue

            idx = df.index.get_loc(date)
            if idx < 50:
                continue

            if cfg.get('skip_friday_signals', False) and date.dayofweek == 4:
                continue

            # C1: Baseline Cross
            baseline_signal = baseline.get_signal(df, idx)
            if baseline_signal == Signal.NEUTRAL:
                continue

            # C1: RSI
            rsi_val = df['rsi'].iloc[idx]
            if pd.isna(rsi_val):
                continue
            if baseline_signal == Signal.LONG and rsi_val <= RSI_LONG_THRESHOLD:
                continue
            if baseline_signal == Signal.SHORT and rsi_val >= RSI_SHORT_THRESHOLD:
                continue

            # WAE Volume
            if not volume.has_volume(df, idx):
                continue

            # C2: Momentum(10)
            mom = df['momentum'].iloc[idx]
            if pd.isna(mom):
                continue
            if baseline_signal == Signal.LONG and mom <= 0:
                continue
            if baseline_signal == Signal.SHORT and mom >= 0:
                continue

            # Baseline Distance
            close_price = df['close'].iloc[idx]
            atr = df['atr'].iloc[idx]
            if pd.isna(atr) or atr <= 0:
                continue

            baseline_value = baseline.get_baseline_value(df, idx)
            if pd.isna(baseline_value):
                continue

            distance_atr = abs(close_price - baseline_value) / atr
            if distance_atr > cfg['max_baseline_distance_atr']:
                continue

            if baseline_signal == Signal.LONG:
                sl = close_price - (atr * cfg['sl_atr'])
            else:
                sl = close_price + (atr * cfg['sl_atr'])

            open_trades[pair] = Trade(
                pair=pair, entry_date=date, entry_price=close_price,
                direction=baseline_signal, initial_sl=sl, atr_at_entry=atr
            )

        equity_curve.append({'date': date, 'equity': capital})

    # Close remaining
    for pair, trade in open_trades.items():
        df = prepared_data[pair]
        final_price = df['close'].iloc[-1]
        final_date = df.index[-1]
        if trade.state == TradeState.OPEN:
            _close_trade(trade, final_date, final_price, "end_of_data", cfg['risk_per_trade'])
        else:
            _close_remaining(trade, final_date, final_price, "end_of_data", cfg['risk_per_trade'], partial_close_pct)
        capital += capital * trade.total_pnl_percent
        trades.append(trade)

    return trades, equity_curve, capital


def calc_per_pair(trades):
    if not trades:
        return {}
    trades_df = pd.DataFrame([{
        'pair': t.pair, 'pnl': t.total_pnl_percent * 100, 'r': t.r_multiple
    } for t in trades])
    results = {}
    for pair, group in trades_df.groupby('pair'):
        n = len(group)
        wins = len(group[group['pnl'] > 0])
        wr = wins / n * 100 if n > 0 else 0
        gp = group[group['pnl'] > 0]['pnl'].sum()
        gl = abs(group[group['pnl'] < 0]['pnl'].sum())
        pf = gp / gl if gl > 0 else float('inf')
        results[pair] = {'trades': n, 'win_rate': wr, 'profit_factor': pf, 'total_pnl': group['pnl'].sum()}
    return results


def main():
    cfg = STRATEGY_CONFIG

    print("\n" + "=" * 120)
    print("  RSI + MOMENTUM(10) + ROBUSTE PAARE")
    print("  4 Varianten: 21P/9R x ohne/mit Momentum C2")
    print("=" * 120)
    print(f"  IS: {IS_START} bis {IS_END}  |  OOS: {OOS_START} bis {OOS_END}")
    print(f"  C1: RSI(14) [55/45]  |  C2: Momentum(10) > 0 LONG / < 0 SHORT")
    print(f"  Exit: SL {cfg['sl_atr']} ATR | TP {cfg['partial_tp_atr']} ATR (50%) | Trail {cfg['trailing_sl_atr']} ATR")
    print(f"  Robuste 9: {', '.join(ROBUST_PAIRS)}")
    print("=" * 120)

    # Load
    print("\n[1] Lade Daten...")
    pairs_data = load_all_pairs('data')
    fx_pairs = {k: v for k, v in pairs_data.items()
                if k not in ['BTCUSD', 'ETHUSD', 'BRENTCMDUSD']
                and k not in cfg['excluded_pairs']}
    robust_fx = {k: v for k, v in fx_pairs.items() if k in ROBUST_PAIRS}
    print(f"  {len(fx_pairs)} Paare (alle) | {len(robust_fx)} Paare (robust)")

    # Split
    print("[2] Teile Daten...")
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

    # A) 21 Paare, ohne C2
    print("\n[A] 21 Paare ohne C2 IS...")
    a_is_t, a_is_e, a_is_c = run_strategy_with_rsi(all_is)
    print(f"  {len(a_is_t)} Trades, ${a_is_c:,.0f}")
    print("[A] 21 Paare ohne C2 OOS...")
    a_oos_t, a_oos_e, a_oos_c = run_strategy_with_rsi(all_oos)
    print(f"  {len(a_oos_t)} Trades, ${a_oos_c:,.0f}")

    # B) 21 Paare, + Momentum
    print("\n[B] 21 Paare + Momentum C2 IS...")
    b_is_t, b_is_e, b_is_c = run_rsi_momentum(all_is)
    print(f"  {len(b_is_t)} Trades, ${b_is_c:,.0f}")
    print("[B] 21 Paare + Momentum C2 OOS...")
    b_oos_t, b_oos_e, b_oos_c = run_rsi_momentum(all_oos)
    print(f"  {len(b_oos_t)} Trades, ${b_oos_c:,.0f}")

    # C) 9 Paare, ohne C2
    print("\n[C] 9 Robuste ohne C2 IS...")
    c_is_t, c_is_e, c_is_c = run_strategy_with_rsi(rob_is)
    print(f"  {len(c_is_t)} Trades, ${c_is_c:,.0f}")
    print("[C] 9 Robuste ohne C2 OOS...")
    c_oos_t, c_oos_e, c_oos_c = run_strategy_with_rsi(rob_oos)
    print(f"  {len(c_oos_t)} Trades, ${c_oos_c:,.0f}")

    # D) 9 Paare, + Momentum
    print("\n[D] 9 Robuste + Momentum C2 IS...")
    d_is_t, d_is_e, d_is_c = run_rsi_momentum(rob_is)
    print(f"  {len(d_is_t)} Trades, ${d_is_c:,.0f}")
    print("[D] 9 Robuste + Momentum C2 OOS...")
    d_oos_t, d_oos_e, d_oos_c = run_rsi_momentum(rob_oos)
    print(f"  {len(d_oos_t)} Trades, ${d_oos_c:,.0f}")

    # Metrics
    variants = {
        'A: 21P': (calc_metrics(a_is_t, a_is_e, a_is_c), calc_metrics(a_oos_t, a_oos_e, a_oos_c)),
        'B: 21P+Mom': (calc_metrics(b_is_t, b_is_e, b_is_c), calc_metrics(b_oos_t, b_oos_e, b_oos_c)),
        'C: 9R': (calc_metrics(c_is_t, c_is_e, c_is_c), calc_metrics(c_oos_t, c_oos_e, c_oos_c)),
        'D: 9R+Mom': (calc_metrics(d_is_t, d_is_e, d_is_c), calc_metrics(d_oos_t, d_oos_e, d_oos_c)),
    }

    def ratio(oos, is_val):
        if is_val == 0 or np.isinf(is_val): return 0
        return oos / is_val

    # OOS Vergleich
    print("\n" + "=" * 120)
    print("  OOS VERGLEICH (2019-2025)")
    print("=" * 120)
    print(f"\n  {'Variante':<16} {'Trades':>7} {'CAGR':>7} {'MaxDD':>8} {'PF':>6} {'WR':>7} {'AvgR':>8} {'Expect':>9} {'Return':>9} {'RRR':>6}")
    print(f"  {'-'*16} {'-'*7} {'-'*7} {'-'*8} {'-'*6} {'-'*7} {'-'*8} {'-'*9} {'-'*9} {'-'*6}")

    for name, (is_m, oos_m) in variants.items():
        aw = oos_m['avg_win']; al = abs(oos_m['avg_loss']) if oos_m['avg_loss'] != 0 else 1
        rrr = aw / al
        print(f"  {name:<16} {oos_m['total_trades']:>7} {oos_m['cagr']:>6.1f}% {oos_m['max_drawdown']:>7.1f}% {oos_m['profit_factor']:>6.2f} {oos_m['win_rate']:>6.1f}% {oos_m['avg_r']:>+7.4f} {oos_m['expectancy']:>+8.4f}% {oos_m['total_return']:>+8.1f}% {rrr:>6.2f}")

    # IS Vergleich
    print(f"\n  IS VERGLEICH (2010-2018):")
    print(f"  {'Variante':<16} {'Trades':>7} {'CAGR':>7} {'MaxDD':>8} {'PF':>6} {'WR':>7} {'AvgR':>8} {'Expect':>9} {'Return':>9} {'RRR':>6}")
    print(f"  {'-'*16} {'-'*7} {'-'*7} {'-'*8} {'-'*6} {'-'*7} {'-'*8} {'-'*9} {'-'*9} {'-'*6}")

    for name, (is_m, oos_m) in variants.items():
        aw = is_m['avg_win']; al = abs(is_m['avg_loss']) if is_m['avg_loss'] != 0 else 1
        rrr = aw / al
        print(f"  {name:<16} {is_m['total_trades']:>7} {is_m['cagr']:>6.1f}% {is_m['max_drawdown']:>7.1f}% {is_m['profit_factor']:>6.2f} {is_m['win_rate']:>6.1f}% {is_m['avg_r']:>+7.4f} {is_m['expectancy']:>+8.4f}% {is_m['total_return']:>+8.1f}% {rrr:>6.2f}")

    # Stabilitaet
    print(f"\n  STABILITAET (OOS/IS Ratio):")
    print(f"  {'Variante':<16} {'CAGR':>8} {'WR':>8} {'PF':>8} {'Expect':>8} {'Avg Stab':>10}")
    print(f"  {'-'*16} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*10}")

    stabilities = {}
    for name, (is_m, oos_m) in variants.items():
        r_cagr = ratio(oos_m['cagr'], is_m['cagr'])
        r_wr = ratio(oos_m['win_rate'], is_m['win_rate'])
        r_pf = ratio(oos_m['profit_factor'], is_m['profit_factor'])
        r_exp = ratio(oos_m['expectancy'], is_m['expectancy'])
        avg = np.mean([r_cagr, r_wr, r_pf])
        stabilities[name] = avg
        print(f"  {name:<16} {r_cagr:>7.2f}x {r_wr:>7.2f}x {r_pf:>7.2f}x {r_exp:>7.2f}x {avg:>9.2f}x")

    # Per-pair OOS fuer D (9R+Mom)
    d_oos_pp = calc_per_pair(d_oos_t)
    print(f"\n  9R + MOMENTUM - OOS DETAIL PRO PAAR:")
    print(f"    {'Paar':<10} {'Trades':>7} {'WR':>7} {'PF':>7} {'Tot PnL':>9}")
    print(f"    {'-'*10} {'-'*7} {'-'*7} {'-'*7} {'-'*9}")
    for pair in ROBUST_PAIRS:
        m = d_oos_pp.get(pair, {'trades': 0, 'win_rate': 0, 'profit_factor': 0, 'total_pnl': 0})
        pf_str = f"{m['profit_factor']:.2f}" if not np.isinf(m['profit_factor']) else "inf"
        print(f"    {pair:<10} {m['trades']:>7} {m['win_rate']:>6.1f}% {pf_str:>7} {m['total_pnl']:>+8.1f}%")

    # Exit Reasons fuer D
    d_oos_m = variants['D: 9R+Mom'][1]
    tdf = d_oos_m['trades_df']
    if len(tdf) > 0:
        print(f"\n  EXIT-GRUENDE (9R+Mom OOS):")
        for reason, group in tdf.groupby('exit_reason'):
            pct = len(group) / len(tdf) * 100
            avg_pnl = group['pnl'].mean()
            print(f"    {reason:<20} {len(group):>5} ({pct:>5.1f}%)  Avg PnL: {avg_pnl:>+.2f}%")

    # Ranking
    print(f"\n  GESAMT-RANKING:")
    ranked = sorted(stabilities.items(), key=lambda x: x[1], reverse=True)
    for i, (name, stab) in enumerate(ranked):
        oos_m = variants[name][1]
        print(f"    {i+1}. {name:<16} Stab: {stab:.2f}x | CAGR: {oos_m['cagr']:.1f}% | DD: {oos_m['max_drawdown']:.1f}% | PF: {oos_m['profit_factor']:.2f} | Trades: {oos_m['total_trades']}")

    # Plot
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle('RSI + Momentum C2: 21 Paare vs 9 Robuste - OOS Vergleich', fontsize=14, fontweight='bold')

    plot_data = [
        (axes[0, 0], variants['A: 21P'][1], 'A: 21 Paare (Referenz)', '#2196F3'),
        (axes[0, 1], variants['B: 21P+Mom'][1], 'B: 21P + Momentum C2', '#FF9800'),
        (axes[1, 0], variants['C: 9R'][1], 'C: 9 Robuste', '#4CAF50'),
        (axes[1, 1], variants['D: 9R+Mom'][1], 'D: 9R + Momentum C2', '#E91E63'),
    ]

    for ax, m, title, color in plot_data:
        eq = m['equity_df']
        ax.plot(eq['date'], eq['equity'], color=color, linewidth=1.0)
        ax.fill_between(eq['date'], config.INITIAL_CAPITAL, eq['equity'], alpha=0.1, color=color)
        ax.axhline(y=config.INITIAL_CAPITAL, color='gray', linestyle='--', alpha=0.5)
        ax.set_title(f"{title}\nReturn: {m['total_return']:.1f}% | CAGR: {m['cagr']:.1f}% | "
                     f"DD: {m['max_drawdown']:.1f}% | PF: {m['profit_factor']:.2f}",
                     fontsize=9)
        ax.set_ylabel('Kapital ($)')
        ax.grid(True, alpha=0.3)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, p: f"${x:,.0f}"))
        ax.tick_params(axis='x', rotation=45)

    plt.tight_layout()
    filepath = Path('results') / 'rsi_momentum_robust.png'
    filepath.parent.mkdir(exist_ok=True)
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  Equity Curves gespeichert: {filepath}")

    print("\n" + "=" * 120)
    print("  TEST ABGESCHLOSSEN")
    print("=" * 120)


if __name__ == "__main__":
    main()
