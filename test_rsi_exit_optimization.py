"""
RSI EXIT-OPTIMIERUNG TEST
==========================
Vergleich: RSI(14) [55/45] mit aktuellem Exit vs aggressiverem Exit.

Aktuell:   TP 2.0 ATR, Trailing 2.0 ATR
Optimiert: TP 3.0 ATR, Trailing 2.5 ATR

Alles andere identisch: ALMA(50), WAE, Friday-Filter, Pair-Exclusions, SL 1.5 ATR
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

# Optimierte Exit-Parameter
OPT_PARTIAL_TP_ATR = 3.0    # vorher 2.0
OPT_TRAILING_SL_ATR = 2.5   # vorher 2.0


def run_rsi_optimized_exit(pairs_data: Dict[str, pd.DataFrame]) -> tuple:
    """RSI-Strategie mit optimierten Exit-Parametern: TP 3.0 ATR, Trailing 2.5 ATR."""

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
        prepared_data[pair] = df

    trades: List[Trade] = []
    equity_curve = []
    capital = initial_capital

    all_dates = sorted(set().union(*[set(df.index.tolist()) for df in prepared_data.values()]))
    open_trades: Dict[str, Trade] = {}

    for date in all_dates:
        # ================================================================
        # PROCESS OPEN TRADES - mit optimierten TP/Trailing
        # ================================================================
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
                    # SL Check (unverändert: 1.5 ATR)
                    if low <= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, "stop_loss", cfg['risk_per_trade'])
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue

                    # TP Check: 3.0 ATR statt 2.0
                    tp_level = trade.entry_price + (trade.atr_at_entry * OPT_PARTIAL_TP_ATR)
                    if high >= tp_level:
                        sl_dist = abs(trade.entry_price - trade.initial_sl)
                        profit_dist = tp_level - trade.entry_price
                        r_mult = profit_dist / sl_dist if sl_dist > 0 else 0
                        trade.partial_pnl_percent = (cfg['risk_per_trade'] * r_mult) * partial_close_pct
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL
                        # Trailing: 2.5 ATR statt 2.0
                        new_trailing_sl = close - (current_atr * OPT_TRAILING_SL_ATR)
                        if new_trailing_sl > trade.current_sl:
                            trade.current_sl = new_trailing_sl

                else:  # SHORT
                    if high >= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, "stop_loss", cfg['risk_per_trade'])
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue

                    tp_level = trade.entry_price - (trade.atr_at_entry * OPT_PARTIAL_TP_ATR)
                    if low <= tp_level:
                        sl_dist = abs(trade.entry_price - trade.initial_sl)
                        profit_dist = trade.entry_price - tp_level
                        r_mult = profit_dist / sl_dist if sl_dist > 0 else 0
                        trade.partial_pnl_percent = (cfg['risk_per_trade'] * r_mult) * partial_close_pct
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL
                        new_trailing_sl = close + (current_atr * OPT_TRAILING_SL_ATR)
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
                    # Trailing: 2.5 ATR
                    new_trailing_sl = close - (current_atr * OPT_TRAILING_SL_ATR)
                    if new_trailing_sl > trade.current_sl:
                        trade.current_sl = new_trailing_sl
                else:
                    if high >= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, "trailing_stop", cfg['risk_per_trade'], partial_close_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue
                    new_trailing_sl = close + (current_atr * OPT_TRAILING_SL_ATR)
                    if new_trailing_sl < trade.current_sl:
                        trade.current_sl = new_trailing_sl

        # ================================================================
        # ENTRY SIGNALS - identisch zur RSI-Strategie
        # ================================================================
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

            baseline_signal = baseline.get_signal(df, idx)
            if baseline_signal == Signal.NEUTRAL:
                continue

            rsi_val = df['rsi'].iloc[idx]
            if pd.isna(rsi_val):
                continue

            if baseline_signal == Signal.LONG and rsi_val <= RSI_LONG_THRESHOLD:
                continue
            if baseline_signal == Signal.SHORT and rsi_val >= RSI_SHORT_THRESHOLD:
                continue

            if not volume.has_volume(df, idx):
                continue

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

            # SL bleibt 1.5 ATR
            if baseline_signal == Signal.LONG:
                sl = close_price - (atr * cfg['sl_atr'])
            else:
                sl = close_price + (atr * cfg['sl_atr'])

            open_trades[pair] = Trade(
                pair=pair,
                entry_date=date,
                entry_price=close_price,
                direction=baseline_signal,
                initial_sl=sl,
                atr_at_entry=atr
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


def print_comparison(cur_is, cur_oos, opt_is, opt_oos):
    """Vergleich aktueller Exit vs optimierter Exit."""

    print("\n" + "=" * 100)
    print("  VERGLEICH: RSI AKTUELL (TP 2.0 / Trail 2.0)  vs  RSI OPTIMIERT (TP 3.0 / Trail 2.5)")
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

    header = f"  {'Metrik':<20} {'Aktuell IS':>12} {'Aktuell OOS':>12} {'Optim IS':>12} {'Optim OOS':>12} {'Diff OOS':>10}"
    print(f"\n{header}")
    print(f"  {'-' * 20} {'-' * 12} {'-' * 12} {'-' * 12} {'-' * 12} {'-' * 10}")

    for label, key, suffix, fmt in rows:
        ci = cur_is[key]; co = cur_oos[key]
        oi = opt_is[key]; oo = opt_oos[key]

        if key == 'total_trades':
            diff = oo - co
            print(f"  {label:<20} {ci:>9d}{suffix:>3} {co:>9d}{suffix:>3} {oi:>9d}{suffix:>3} {oo:>9d}{suffix:>3} {diff:>+7d}   ")
        else:
            diff = oo - co
            diff_str = f"{diff:+{fmt}}"
            ci_str = f"{ci:{fmt}}"
            co_str = f"{co:{fmt}}"
            oi_str = f"{oi:{fmt}}"
            oo_str = f"{oo:{fmt}}"
            print(f"  {label:<20} {ci_str:>9}{suffix:<3} {co_str:>9}{suffix:<3} {oi_str:>9}{suffix:<3} {oo_str:>9}{suffix:<3} {diff_str:>10}")

    # OOS/IS Ratio
    def ratio(oos, is_val):
        if is_val == 0 or np.isinf(is_val): return 0
        return oos / is_val

    print(f"\n  OOS/IS RATIO:")
    print(f"    {'Metrik':<20} {'Aktuell OOS/IS':>14} {'Optim OOS/IS':>14} {'Besser?':>10}")
    print(f"    {'-' * 20} {'-' * 14} {'-' * 14} {'-' * 10}")

    for label, key in [('CAGR', 'cagr'), ('Win Rate', 'win_rate'),
                        ('Profit Factor', 'profit_factor'), ('Expectancy', 'expectancy')]:
        cr = ratio(cur_oos[key], cur_is[key])
        orr = ratio(opt_oos[key], opt_is[key])
        better = "JA" if orr > cr else "NEIN"
        print(f"    {label:<20} {cr:>10.2f}x    {orr:>10.2f}x    {better:>10}")

    # RRR Vergleich
    print(f"\n  RISK-REWARD ANALYSE:")
    for label, m in [('Aktuell IS', cur_is), ('Aktuell OOS', cur_oos),
                     ('Optim IS', opt_is), ('Optim OOS', opt_oos)]:
        aw = m['avg_win']
        al = abs(m['avg_loss']) if m['avg_loss'] != 0 else 1
        rrr = aw / al
        print(f"    {label:<16} Avg Win: {m['avg_win']:>+.2f}%  Avg Loss: {m['avg_loss']:>+.2f}%  RRR: {rrr:.2f}")

    # Exit Reasons
    for label, m in [('Aktuell OOS', cur_oos), ('Optimiert OOS', opt_oos)]:
        tdf = m['trades_df']
        if len(tdf) > 0 and 'exit_reason' in tdf.columns:
            print(f"\n  EXIT-GRUENDE ({label}):")
            for reason, group in tdf.groupby('exit_reason'):
                pct = len(group) / len(tdf) * 100
                avg_pnl = group['pnl'].mean()
                print(f"    {reason:<20} {len(group):>5} ({pct:>5.1f}%)  Avg PnL: {avg_pnl:>+.2f}%")

    # Gesamt-Stabilitaet
    cur_stab = np.mean([ratio(cur_oos['cagr'], cur_is['cagr']),
                         ratio(cur_oos['win_rate'], cur_is['win_rate']),
                         ratio(cur_oos['profit_factor'], cur_is['profit_factor'])])
    opt_stab = np.mean([ratio(opt_oos['cagr'], opt_is['cagr']),
                         ratio(opt_oos['win_rate'], opt_is['win_rate']),
                         ratio(opt_oos['profit_factor'], opt_is['profit_factor'])])

    print(f"\n  GESAMT-STABILITAET:")
    print(f"    Aktuell (TP 2.0 / Trail 2.0): {cur_stab:.2f}x")
    print(f"    Optimiert (TP 3.0 / Trail 2.5): {opt_stab:.2f}x")
    if opt_stab > cur_stab:
        print(f"    -> Optimiert ist STABILER ({opt_stab - cur_stab:+.2f}x)")
    else:
        print(f"    -> Aktuell ist STABILER ({cur_stab - opt_stab:+.2f}x)")


def plot_comparison(cur_is, cur_oos, opt_is, opt_oos):
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle('RSI Exit-Optimierung: TP 2.0/Trail 2.0 vs TP 3.0/Trail 2.5', fontsize=14, fontweight='bold')

    plots = [
        (axes[0, 0], cur_is, 'Aktuell (TP 2.0) - In-Sample', '#2196F3'),
        (axes[0, 1], cur_oos, 'Aktuell (TP 2.0) - Out-of-Sample', '#FF9800'),
        (axes[1, 0], opt_is, 'Optimiert (TP 3.0) - In-Sample', '#4CAF50'),
        (axes[1, 1], opt_oos, 'Optimiert (TP 3.0) - Out-of-Sample', '#E91E63'),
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
    filepath = Path('results') / 'rsi_exit_optimization.png'
    filepath.parent.mkdir(exist_ok=True)
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  Equity Curves gespeichert: {filepath}")


def main():
    cfg = STRATEGY_CONFIG

    print("\n" + "=" * 100)
    print("  RSI EXIT-OPTIMIERUNG")
    print(f"  Aktuell: TP {cfg['partial_tp_atr']:.1f} ATR, Trailing {cfg['trailing_sl_atr']:.1f} ATR")
    print(f"  Optimiert: TP {OPT_PARTIAL_TP_ATR:.1f} ATR, Trailing {OPT_TRAILING_SL_ATR:.1f} ATR")
    print("=" * 100)
    print(f"  IS: {IS_START} bis {IS_END}  |  OOS: {OOS_START} bis {OOS_END}")
    print(f"  Entry unveraendert: ALMA(50) + RSI(14) [55/45] + WAE")
    print(f"  SL unveraendert: {cfg['sl_atr']:.1f} ATR  |  Partial Close: 50%")
    print("=" * 100)

    # Load
    print("\n[1/6] Lade Daten...")
    pairs_data = load_all_pairs('data')
    fx_pairs = {k: v for k, v in pairs_data.items()
                if k not in ['BTCUSD', 'ETHUSD', 'BRENTCMDUSD']
                and k not in cfg['excluded_pairs']}
    print(f"  {len(fx_pairs)} Paare")

    # Split
    print("\n[2/6] Teile Daten...")
    is_pairs = {}
    oos_pairs = {}
    for pair, df in fx_pairs.items():
        is_df = filter_date_range(df, IS_START, IS_END)
        oos_df = filter_date_range(df, OOS_START, OOS_END)
        if len(is_df) > 50: is_pairs[pair] = is_df
        if len(oos_df) > 50: oos_pairs[pair] = oos_df
    print(f"  IS: {len(is_pairs)} | OOS: {len(oos_pairs)} Paare")

    # Aktuell IS
    print("\n[3/6] Aktuell (TP 2.0 / Trail 2.0) IS...")
    c_is_t, c_is_e, c_is_c = run_strategy_with_rsi(is_pairs)
    print(f"  {len(c_is_t)} Trades, ${c_is_c:,.0f}")

    # Aktuell OOS
    print("[4/6] Aktuell (TP 2.0 / Trail 2.0) OOS...")
    c_oos_t, c_oos_e, c_oos_c = run_strategy_with_rsi(oos_pairs)
    print(f"  {len(c_oos_t)} Trades, ${c_oos_c:,.0f}")

    # Optimiert IS
    print("[5/6] Optimiert (TP 3.0 / Trail 2.5) IS...")
    o_is_t, o_is_e, o_is_c = run_rsi_optimized_exit(is_pairs)
    print(f"  {len(o_is_t)} Trades, ${o_is_c:,.0f}")

    # Optimiert OOS
    print("[6/6] Optimiert (TP 3.0 / Trail 2.5) OOS...")
    o_oos_t, o_oos_e, o_oos_c = run_rsi_optimized_exit(oos_pairs)
    print(f"  {len(o_oos_t)} Trades, ${o_oos_c:,.0f}")

    # Metrics
    cur_is = calc_metrics(c_is_t, c_is_e, c_is_c)
    cur_oos = calc_metrics(c_oos_t, c_oos_e, c_oos_c)
    opt_is = calc_metrics(o_is_t, o_is_e, o_is_c)
    opt_oos = calc_metrics(o_oos_t, o_oos_e, o_oos_c)

    # Print
    print_comparison(cur_is, cur_oos, opt_is, opt_oos)

    # Plot
    plot_comparison(cur_is, cur_oos, opt_is, opt_oos)

    print("\n" + "=" * 100)
    print("  TEST ABGESCHLOSSEN")
    print("=" * 100)


if __name__ == "__main__":
    main()
