"""
RSI DYNAMISCHER TRAILING STOP TEST
====================================
Vergleich: RSI(14) [55/45] mit festem Trail 2.0 ATR vs dynamischem Trail.

Aktuell:   TP 2.0 ATR, Trailing fix 2.0 ATR
Dynamisch: TP 2.0 ATR, Trailing 1.5-2.5 ATR je nach Volatilitaet
  - ATR heute > ATR(14) Durchschnitt → 2.5 ATR (mehr Platz, volatil)
  - ATR heute < ATR(14) Durchschnitt → 1.5 ATR (enger, ruhig)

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

# Dynamische Trailing-Parameter
TRAIL_BASE = 2.0
TRAIL_VOLATILE = 2.5   # ATR > historisch
TRAIL_QUIET = 1.5      # ATR < historisch
ATR_MA_PERIOD = 14     # Gleitender Durchschnitt der ATR


def run_rsi_dynamic_trailing(pairs_data: Dict[str, pd.DataFrame]) -> tuple:
    """RSI-Strategie mit dynamischem Trailing Stop basierend auf ATR-Volatilitaet."""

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
        # Historischer ATR-Durchschnitt (SMA der ATR ueber 14 Tage)
        df['atr_ma'] = df['atr'].rolling(window=ATR_MA_PERIOD).mean()
        prepared_data[pair] = df

    trades: List[Trade] = []
    equity_curve = []
    capital = initial_capital

    all_dates = sorted(set().union(*[set(df.index.tolist()) for df in prepared_data.values()]))
    open_trades: Dict[str, Trade] = {}

    for date in all_dates:
        # ================================================================
        # PROCESS OPEN TRADES - mit dynamischem Trailing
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
            atr_ma = df['atr_ma'].iloc[idx] if not pd.isna(df['atr_ma'].iloc[idx]) else current_atr

            # Dynamisches Trailing-Multiple bestimmen
            if current_atr > atr_ma:
                trail_mult = TRAIL_VOLATILE  # 2.5 - mehr Platz in volatilen Maerkten
            else:
                trail_mult = TRAIL_QUIET     # 1.5 - enger in ruhigen Maerkten

            if trade.state == TradeState.OPEN:
                if trade.direction == Signal.LONG:
                    # SL Check (unveraendert: 1.5 ATR)
                    if low <= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, "stop_loss", cfg['risk_per_trade'])
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue

                    # TP Check: 2.0 ATR (unveraendert)
                    tp_level = trade.entry_price + (trade.atr_at_entry * cfg['partial_tp_atr'])
                    if high >= tp_level:
                        sl_dist = abs(trade.entry_price - trade.initial_sl)
                        profit_dist = tp_level - trade.entry_price
                        r_mult = profit_dist / sl_dist if sl_dist > 0 else 0
                        trade.partial_pnl_percent = (cfg['risk_per_trade'] * r_mult) * partial_close_pct
                        trade.current_sl = trade.entry_price  # Breakeven
                        trade.state = TradeState.PARTIAL
                        # Dynamischer Trailing ab hier
                        new_trailing_sl = close - (current_atr * trail_mult)
                        if new_trailing_sl > trade.current_sl:
                            trade.current_sl = new_trailing_sl

                else:  # SHORT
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
                        trade.current_sl = trade.entry_price  # Breakeven
                        trade.state = TradeState.PARTIAL
                        new_trailing_sl = close + (current_atr * trail_mult)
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
                    # Dynamischer Trailing
                    new_trailing_sl = close - (current_atr * trail_mult)
                    if new_trailing_sl > trade.current_sl:
                        trade.current_sl = new_trailing_sl
                else:
                    if high >= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, "trailing_stop", cfg['risk_per_trade'], partial_close_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue
                    new_trailing_sl = close + (current_atr * trail_mult)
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


def print_comparison(cur_is, cur_oos, dyn_is, dyn_oos):
    """Vergleich fester Trail vs dynamischer Trail."""

    print("\n" + "=" * 100)
    print("  VERGLEICH: RSI FIX (Trail 2.0)  vs  RSI DYNAMISCH (Trail 1.5-2.5)")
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

    header = f"  {'Metrik':<20} {'Fix IS':>12} {'Fix OOS':>12} {'Dyn IS':>12} {'Dyn OOS':>12} {'Diff OOS':>10}"
    print(f"\n{header}")
    print(f"  {'-' * 20} {'-' * 12} {'-' * 12} {'-' * 12} {'-' * 12} {'-' * 10}")

    for label, key, suffix, fmt in rows:
        ci = cur_is[key]; co = cur_oos[key]
        di = dyn_is[key]; do_ = dyn_oos[key]

        if key == 'total_trades':
            diff = do_ - co
            print(f"  {label:<20} {ci:>9d}{suffix:>3} {co:>9d}{suffix:>3} {di:>9d}{suffix:>3} {do_:>9d}{suffix:>3} {diff:>+7d}   ")
        else:
            diff = do_ - co
            diff_str = f"{diff:+{fmt}}"
            ci_str = f"{ci:{fmt}}"
            co_str = f"{co:{fmt}}"
            di_str = f"{di:{fmt}}"
            do_str = f"{do_:{fmt}}"
            print(f"  {label:<20} {ci_str:>9}{suffix:<3} {co_str:>9}{suffix:<3} {di_str:>9}{suffix:<3} {do_str:>9}{suffix:<3} {diff_str:>10}")

    # OOS/IS Ratio
    def ratio(oos, is_val):
        if is_val == 0 or np.isinf(is_val): return 0
        return oos / is_val

    print(f"\n  OOS/IS RATIO:")
    print(f"    {'Metrik':<20} {'Fix OOS/IS':>14} {'Dyn OOS/IS':>14} {'Besser?':>10}")
    print(f"    {'-' * 20} {'-' * 14} {'-' * 14} {'-' * 10}")

    for label, key in [('CAGR', 'cagr'), ('Win Rate', 'win_rate'),
                        ('Profit Factor', 'profit_factor'), ('Expectancy', 'expectancy')]:
        cr = ratio(cur_oos[key], cur_is[key])
        dr = ratio(dyn_oos[key], dyn_is[key])
        better = "JA" if dr > cr else "NEIN"
        print(f"    {label:<20} {cr:>10.2f}x    {dr:>10.2f}x    {better:>10}")

    # RRR Vergleich
    print(f"\n  RISK-REWARD ANALYSE:")
    for label, m in [('Fix IS', cur_is), ('Fix OOS', cur_oos),
                     ('Dynamisch IS', dyn_is), ('Dynamisch OOS', dyn_oos)]:
        aw = m['avg_win']
        al = abs(m['avg_loss']) if m['avg_loss'] != 0 else 1
        rrr = aw / al
        print(f"    {label:<16} Avg Win: {m['avg_win']:>+.2f}%  Avg Loss: {m['avg_loss']:>+.2f}%  RRR: {rrr:.2f}")

    # Exit Reasons
    for label, m in [('Fix OOS', cur_oos), ('Dynamisch OOS', dyn_oos)]:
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
    dyn_stab = np.mean([ratio(dyn_oos['cagr'], dyn_is['cagr']),
                         ratio(dyn_oos['win_rate'], dyn_is['win_rate']),
                         ratio(dyn_oos['profit_factor'], dyn_is['profit_factor'])])

    print(f"\n  GESAMT-STABILITAET:")
    print(f"    Fix (Trail 2.0):          {cur_stab:.2f}x")
    print(f"    Dynamisch (Trail 1.5-2.5): {dyn_stab:.2f}x")
    if dyn_stab > cur_stab:
        print(f"    -> Dynamisch ist STABILER ({dyn_stab - cur_stab:+.2f}x)")
    elif dyn_stab == cur_stab:
        print(f"    -> GLEICH stabil")
    else:
        print(f"    -> Fix ist STABILER ({cur_stab - dyn_stab:+.2f}x)")

    # Ziel-Check
    print(f"\n  ZIEL-CHECK:")
    print(f"    OOS Stabilitaet >= 0.90x?  {'JA' if dyn_stab >= 0.90 else 'NEIN'} ({dyn_stab:.2f}x)")
    print(f"    Avg R-Multiple besser?     {'JA' if dyn_oos['avg_r'] > cur_oos['avg_r'] else 'NEIN'} ({dyn_oos['avg_r']:.4f} vs {cur_oos['avg_r']:.4f})")
    print(f"    Win Rate gehalten?         {'JA' if dyn_oos['win_rate'] >= cur_oos['win_rate'] - 2 else 'NEIN'} ({dyn_oos['win_rate']:.1f}% vs {cur_oos['win_rate']:.1f}%)")
    print(f"    PF gehalten?               {'JA' if dyn_oos['profit_factor'] >= cur_oos['profit_factor'] - 0.02 else 'NEIN'} ({dyn_oos['profit_factor']:.2f} vs {cur_oos['profit_factor']:.2f})")


def plot_comparison(cur_is, cur_oos, dyn_is, dyn_oos):
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle('RSI Trail Fix 2.0 vs Dynamisch 1.5-2.5 ATR', fontsize=14, fontweight='bold')

    plots = [
        (axes[0, 0], cur_is, 'Fix (Trail 2.0) - In-Sample', '#2196F3'),
        (axes[0, 1], cur_oos, 'Fix (Trail 2.0) - Out-of-Sample', '#FF9800'),
        (axes[1, 0], dyn_is, 'Dynamisch (1.5-2.5) - In-Sample', '#4CAF50'),
        (axes[1, 1], dyn_oos, 'Dynamisch (1.5-2.5) - Out-of-Sample', '#E91E63'),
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
    filepath = Path('results') / 'rsi_dynamic_trailing.png'
    filepath.parent.mkdir(exist_ok=True)
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  Equity Curves gespeichert: {filepath}")


def main():
    cfg = STRATEGY_CONFIG

    print("\n" + "=" * 100)
    print("  RSI DYNAMISCHER TRAILING STOP")
    print(f"  Fix:      TP {cfg['partial_tp_atr']:.1f} ATR, Trailing {cfg['trailing_sl_atr']:.1f} ATR")
    print(f"  Dynamisch: TP {cfg['partial_tp_atr']:.1f} ATR, Trailing {TRAIL_QUIET}-{TRAIL_VOLATILE} ATR (ATR vs SMA(ATR,{ATR_MA_PERIOD}))")
    print("=" * 100)
    print(f"  IS: {IS_START} bis {IS_END}  |  OOS: {OOS_START} bis {OOS_END}")
    print(f"  Entry unveraendert: ALMA(50) + RSI(14) [55/45] + WAE")
    print(f"  SL unveraendert: {cfg['sl_atr']:.1f} ATR  |  TP: {cfg['partial_tp_atr']:.1f} ATR  |  Partial Close: 50%")
    print(f"  Logik: ATR > SMA(ATR,14) -> Trail {TRAIL_VOLATILE} ATR | ATR < SMA(ATR,14) -> Trail {TRAIL_QUIET} ATR")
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

    # Fix IS
    print("\n[3/6] Fix (Trail 2.0) IS...")
    c_is_t, c_is_e, c_is_c = run_strategy_with_rsi(is_pairs)
    print(f"  {len(c_is_t)} Trades, ${c_is_c:,.0f}")

    # Fix OOS
    print("[4/6] Fix (Trail 2.0) OOS...")
    c_oos_t, c_oos_e, c_oos_c = run_strategy_with_rsi(oos_pairs)
    print(f"  {len(c_oos_t)} Trades, ${c_oos_c:,.0f}")

    # Dynamisch IS
    print("[5/6] Dynamisch (Trail 1.5-2.5) IS...")
    d_is_t, d_is_e, d_is_c = run_rsi_dynamic_trailing(is_pairs)
    print(f"  {len(d_is_t)} Trades, ${d_is_c:,.0f}")

    # Dynamisch OOS
    print("[6/6] Dynamisch (Trail 1.5-2.5) OOS...")
    d_oos_t, d_oos_e, d_oos_c = run_rsi_dynamic_trailing(oos_pairs)
    print(f"  {len(d_oos_t)} Trades, ${d_oos_c:,.0f}")

    # Metrics
    cur_is = calc_metrics(c_is_t, c_is_e, c_is_c)
    cur_oos = calc_metrics(c_oos_t, c_oos_e, c_oos_c)
    dyn_is = calc_metrics(d_is_t, d_is_e, d_is_c)
    dyn_oos = calc_metrics(d_oos_t, d_oos_e, d_oos_c)

    # Print
    print_comparison(cur_is, cur_oos, dyn_is, dyn_oos)

    # Plot
    plot_comparison(cur_is, cur_oos, dyn_is, dyn_oos)

    print("\n" + "=" * 100)
    print("  TEST ABGESCHLOSSEN")
    print("=" * 100)


if __name__ == "__main__":
    main()
