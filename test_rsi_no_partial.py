"""
RSI OHNE PARTIAL CLOSE TEST
=============================
Vergleich: RSI(14) [55/45] mit 50% Partial Close vs ohne Partial Close.

Aktuell:       50% Close bei 2.0 ATR TP, Rest Trail 2.0 ATR
Ohne Partial:  Kein Partial Close, Breakeven bei 2.0 ATR, Trail 2.0 ATR auf 100%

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


def run_rsi_no_partial(pairs_data: Dict[str, pd.DataFrame]) -> tuple:
    """RSI-Strategie OHNE Partial Close. 100% Position laeuft bis Trailing Stop."""

    cfg = STRATEGY_CONFIG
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
        # PROCESS OPEN TRADES - ohne Partial Close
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
                    # SL Check
                    if low <= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, "stop_loss", cfg['risk_per_trade'])
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue

                    # Breakeven-Trigger bei 2.0 ATR - aber KEIN Partial Close
                    be_level = trade.entry_price + (trade.atr_at_entry * cfg['partial_tp_atr'])
                    if high >= be_level:
                        # Kein Partial Close, nur Breakeven + Trailing starten
                        trade.partial_pnl_percent = 0  # Kein Teilgewinn
                        trade.current_sl = trade.entry_price  # Breakeven
                        trade.state = TradeState.PARTIAL
                        new_trailing_sl = close - (current_atr * cfg['trailing_sl_atr'])
                        if new_trailing_sl > trade.current_sl:
                            trade.current_sl = new_trailing_sl

                else:  # SHORT
                    if high >= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, "stop_loss", cfg['risk_per_trade'])
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue

                    be_level = trade.entry_price - (trade.atr_at_entry * cfg['partial_tp_atr'])
                    if low <= be_level:
                        trade.partial_pnl_percent = 0
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL
                        new_trailing_sl = close + (current_atr * cfg['trailing_sl_atr'])
                        if new_trailing_sl < trade.current_sl:
                            trade.current_sl = new_trailing_sl

            elif trade.state == TradeState.PARTIAL:
                # 100% Position wird per Trailing Stop geschlossen
                if trade.direction == Signal.LONG:
                    if low <= trade.current_sl:
                        # Schliesse 100% per Trailing - berechne vollen PnL
                        sl_dist = abs(trade.entry_price - trade.initial_sl)
                        exit_dist = trade.current_sl - trade.entry_price
                        r_mult = exit_dist / sl_dist if sl_dist > 0 else 0
                        trade.remaining_pnl_percent = cfg['risk_per_trade'] * r_mult
                        trade.total_pnl_percent = trade.remaining_pnl_percent  # 100%, kein Partial
                        trade.r_multiple = r_mult
                        trade.exit_date = date
                        trade.exit_price = trade.current_sl
                        trade.exit_reason = "trailing_stop"
                        trade.holding_days = (date - trade.entry_date).days
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue
                    new_trailing_sl = close - (current_atr * cfg['trailing_sl_atr'])
                    if new_trailing_sl > trade.current_sl:
                        trade.current_sl = new_trailing_sl
                else:
                    if high >= trade.current_sl:
                        sl_dist = abs(trade.entry_price - trade.initial_sl)
                        exit_dist = trade.entry_price - trade.current_sl
                        r_mult = exit_dist / sl_dist if sl_dist > 0 else 0
                        trade.remaining_pnl_percent = cfg['risk_per_trade'] * r_mult
                        trade.total_pnl_percent = trade.remaining_pnl_percent
                        trade.r_multiple = r_mult
                        trade.exit_date = date
                        trade.exit_price = trade.current_sl
                        trade.exit_reason = "trailing_stop"
                        trade.holding_days = (date - trade.entry_date).days
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue
                    new_trailing_sl = close + (current_atr * cfg['trailing_sl_atr'])
                    if new_trailing_sl < trade.current_sl:
                        trade.current_sl = new_trailing_sl

        # ================================================================
        # ENTRY SIGNALS - identisch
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
        sl_dist = abs(trade.entry_price - trade.initial_sl)
        if trade.state == TradeState.OPEN:
            _close_trade(trade, final_date, final_price, "end_of_data", cfg['risk_per_trade'])
        else:
            # 100% close
            exit_dist = (final_price - trade.entry_price) if trade.direction == Signal.LONG else (trade.entry_price - final_price)
            r_mult = exit_dist / sl_dist if sl_dist > 0 else 0
            trade.remaining_pnl_percent = cfg['risk_per_trade'] * r_mult
            trade.total_pnl_percent = trade.remaining_pnl_percent
            trade.r_multiple = r_mult
            trade.exit_date = final_date
            trade.exit_price = final_price
            trade.exit_reason = "end_of_data"
            trade.holding_days = (final_date - trade.entry_date).days
        capital += capital * trade.total_pnl_percent
        trades.append(trade)

    return trades, equity_curve, capital


def print_comparison(cur_is, cur_oos, np_is, np_oos):
    """Vergleich Partial Close vs No Partial."""

    print("\n" + "=" * 100)
    print("  VERGLEICH: 50% PARTIAL CLOSE  vs  KEIN PARTIAL (100% TRAILING)")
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

    header = f"  {'Metrik':<20} {'Part IS':>12} {'Part OOS':>12} {'NoPart IS':>12} {'NoPart OOS':>12} {'Diff OOS':>10}"
    print(f"\n{header}")
    print(f"  {'-' * 20} {'-' * 12} {'-' * 12} {'-' * 12} {'-' * 12} {'-' * 10}")

    for label, key, suffix, fmt in rows:
        ci = cur_is[key]; co = cur_oos[key]
        ni = np_is[key]; no = np_oos[key]

        if key == 'total_trades':
            diff = no - co
            print(f"  {label:<20} {ci:>9d}{suffix:>3} {co:>9d}{suffix:>3} {ni:>9d}{suffix:>3} {no:>9d}{suffix:>3} {diff:>+7d}   ")
        else:
            diff = no - co
            diff_str = f"{diff:+{fmt}}"
            ci_str = f"{ci:{fmt}}"
            co_str = f"{co:{fmt}}"
            ni_str = f"{ni:{fmt}}"
            no_str = f"{no:{fmt}}"
            print(f"  {label:<20} {ci_str:>9}{suffix:<3} {co_str:>9}{suffix:<3} {ni_str:>9}{suffix:<3} {no_str:>9}{suffix:<3} {diff_str:>10}")

    # OOS/IS Ratio
    def ratio(oos, is_val):
        if is_val == 0 or np.isinf(is_val): return 0
        return oos / is_val

    print(f"\n  OOS/IS RATIO:")
    print(f"    {'Metrik':<20} {'Part OOS/IS':>14} {'NoPart OOS/IS':>14} {'Besser?':>10}")
    print(f"    {'-' * 20} {'-' * 14} {'-' * 14} {'-' * 10}")

    for label, key in [('CAGR', 'cagr'), ('Win Rate', 'win_rate'),
                        ('Profit Factor', 'profit_factor'), ('Expectancy', 'expectancy')]:
        cr = ratio(cur_oos[key], cur_is[key])
        nr = ratio(np_oos[key], np_is[key])
        better = "JA" if nr > cr else "NEIN"
        print(f"    {label:<20} {cr:>10.2f}x    {nr:>10.2f}x    {better:>10}")

    # RRR
    print(f"\n  RISK-REWARD ANALYSE:")
    for label, m in [('Partial IS', cur_is), ('Partial OOS', cur_oos),
                     ('NoPartial IS', np_is), ('NoPartial OOS', np_oos)]:
        aw = m['avg_win']
        al = abs(m['avg_loss']) if m['avg_loss'] != 0 else 1
        rrr = aw / al
        print(f"    {label:<16} Avg Win: {m['avg_win']:>+.2f}%  Avg Loss: {m['avg_loss']:>+.2f}%  RRR: {rrr:.2f}")

    # Exit Reasons
    for label, m in [('Partial OOS', cur_oos), ('NoPartial OOS', np_oos)]:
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
    np_stab = np.mean([ratio(np_oos['cagr'], np_is['cagr']),
                        ratio(np_oos['win_rate'], np_is['win_rate']),
                        ratio(np_oos['profit_factor'], np_is['profit_factor'])])

    print(f"\n  GESAMT-STABILITAET:")
    print(f"    50% Partial Close:    {cur_stab:.2f}x")
    print(f"    Kein Partial (100%):  {np_stab:.2f}x")
    if np_stab > cur_stab:
        print(f"    -> Ohne Partial ist STABILER ({np_stab - cur_stab:+.2f}x)")
    elif np_stab == cur_stab:
        print(f"    -> GLEICH stabil")
    else:
        print(f"    -> Partial Close ist STABILER ({cur_stab - np_stab:+.2f}x)")

    print(f"\n  ZIEL-CHECK:")
    print(f"    OOS Stabilitaet >= 0.90x?  {'JA' if np_stab >= 0.90 else 'NEIN'} ({np_stab:.2f}x)")
    print(f"    Avg R besser?              {'JA' if np_oos['avg_r'] > cur_oos['avg_r'] else 'NEIN'} ({np_oos['avg_r']:.4f} vs {cur_oos['avg_r']:.4f})")
    print(f"    Max DD akzeptabel?         {'JA' if np_oos['max_drawdown'] > -50 else 'NEIN'} ({np_oos['max_drawdown']:.1f}%)")


def plot_comparison(cur_is, cur_oos, np_is, np_oos):
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle('50% Partial Close vs Kein Partial (100% Trailing)', fontsize=14, fontweight='bold')

    plots = [
        (axes[0, 0], cur_is, 'Partial Close - In-Sample', '#2196F3'),
        (axes[0, 1], cur_oos, 'Partial Close - Out-of-Sample', '#FF9800'),
        (axes[1, 0], np_is, 'Kein Partial - In-Sample', '#4CAF50'),
        (axes[1, 1], np_oos, 'Kein Partial - Out-of-Sample', '#E91E63'),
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
    filepath = Path('results') / 'rsi_no_partial_comparison.png'
    filepath.parent.mkdir(exist_ok=True)
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  Equity Curves gespeichert: {filepath}")


def main():
    cfg = STRATEGY_CONFIG

    print("\n" + "=" * 100)
    print("  RSI OHNE PARTIAL CLOSE TEST")
    print(f"  Partial:    50% Close bei {cfg['partial_tp_atr']:.1f} ATR, Rest Trail {cfg['trailing_sl_atr']:.1f} ATR")
    print(f"  No Partial: Breakeven bei {cfg['partial_tp_atr']:.1f} ATR, 100% Trail {cfg['trailing_sl_atr']:.1f} ATR")
    print("=" * 100)
    print(f"  IS: {IS_START} bis {IS_END}  |  OOS: {OOS_START} bis {OOS_END}")
    print(f"  Entry: ALMA(50) + RSI(14) [55/45] + WAE")
    print(f"  SL: {cfg['sl_atr']:.1f} ATR  |  Breakeven-Trigger: {cfg['partial_tp_atr']:.1f} ATR")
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

    # Partial IS
    print("\n[3/6] 50% Partial Close IS...")
    c_is_t, c_is_e, c_is_c = run_strategy_with_rsi(is_pairs)
    print(f"  {len(c_is_t)} Trades, ${c_is_c:,.0f}")

    # Partial OOS
    print("[4/6] 50% Partial Close OOS...")
    c_oos_t, c_oos_e, c_oos_c = run_strategy_with_rsi(oos_pairs)
    print(f"  {len(c_oos_t)} Trades, ${c_oos_c:,.0f}")

    # No Partial IS
    print("[5/6] Kein Partial (100% Trailing) IS...")
    n_is_t, n_is_e, n_is_c = run_rsi_no_partial(is_pairs)
    print(f"  {len(n_is_t)} Trades, ${n_is_c:,.0f}")

    # No Partial OOS
    print("[6/6] Kein Partial (100% Trailing) OOS...")
    n_oos_t, n_oos_e, n_oos_c = run_rsi_no_partial(oos_pairs)
    print(f"  {len(n_oos_t)} Trades, ${n_oos_c:,.0f}")

    # Metrics
    cur_is = calc_metrics(c_is_t, c_is_e, c_is_c)
    cur_oos = calc_metrics(c_oos_t, c_oos_e, c_oos_c)
    np_is = calc_metrics(n_is_t, n_is_e, n_is_c)
    np_oos = calc_metrics(n_oos_t, n_oos_e, n_oos_c)

    # Print
    print_comparison(cur_is, cur_oos, np_is, np_oos)

    # Plot
    plot_comparison(cur_is, cur_oos, np_is, np_oos)

    print("\n" + "=" * 100)
    print("  TEST ABGESCHLOSSEN")
    print("=" * 100)


if __name__ == "__main__":
    main()
