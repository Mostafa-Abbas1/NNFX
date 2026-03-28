"""
RSI + ALMA HARD EXIT TEST
===========================
RSI-Strategie mit zusaetzlichem Hard Exit:
  LONG: Schliesse wenn Close < ALMA(50)
  SHORT: Schliesse wenn Close > ALMA(50)

Vergleich: RSI ohne Hard Exit vs RSI mit Hard Exit
IS: 2010-2018 | OOS: 2019-2025
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from dataclasses import dataclass
from enum import Enum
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
import config

# Re-import the RSI backtest from previous test
from test_rsi_confirmation import run_strategy_with_rsi


# ============================================================================
# PARAMETERS
# ============================================================================
RSI_PERIOD = 14
RSI_LONG_THRESHOLD = 55
RSI_SHORT_THRESHOLD = 45

IS_START = '2010-01-01'
IS_END = '2018-12-31'
OOS_START = '2019-01-01'
OOS_END = '2025-12-31'


# ============================================================================
# BACKTEST MIT RSI + ALMA HARD EXIT
# ============================================================================
def run_rsi_with_hard_exit(pairs_data: Dict[str, pd.DataFrame]) -> tuple:
    """RSI-Strategie + ALMA Hard Exit."""

    cfg = STRATEGY_CONFIG
    partial_close_pct = 0.5
    initial_capital = config.INITIAL_CAPITAL

    baseline = BASELINES['alma'](period=cfg['baseline']['period'])
    volume = VOLUME_INDICATORS['wae']()

    # Prepare data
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
        # PROCESS OPEN TRADES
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

            # ==============================================
            # NEU: ALMA HARD EXIT
            # LONG: Close < ALMA -> sofort raus
            # SHORT: Close > ALMA -> sofort raus
            # ==============================================
            alma_value = baseline.get_baseline_value(df, idx)
            if not pd.isna(alma_value):
                if trade.direction == Signal.LONG and close < alma_value:
                    if trade.state == TradeState.OPEN:
                        _close_trade(trade, date, close, "alma_hard_exit", cfg['risk_per_trade'])
                    else:
                        _close_remaining(trade, date, close, "alma_hard_exit",
                                         cfg['risk_per_trade'], partial_close_pct)
                    capital += capital * trade.total_pnl_percent
                    trades.append(trade)
                    del open_trades[pair]
                    continue

                if trade.direction == Signal.SHORT and close > alma_value:
                    if trade.state == TradeState.OPEN:
                        _close_trade(trade, date, close, "alma_hard_exit", cfg['risk_per_trade'])
                    else:
                        _close_remaining(trade, date, close, "alma_hard_exit",
                                         cfg['risk_per_trade'], partial_close_pct)
                    capital += capital * trade.total_pnl_percent
                    trades.append(trade)
                    del open_trades[pair]
                    continue

            # ==============================================
            # SL / TP / TRAILING (identisch)
            # ==============================================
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
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL
                        new_trailing_sl = close + (current_atr * cfg['trailing_sl_atr'])
                        if new_trailing_sl < trade.current_sl:
                            trade.current_sl = new_trailing_sl

            elif trade.state == TradeState.PARTIAL:
                if trade.direction == Signal.LONG:
                    if low <= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, "trailing_stop",
                                         cfg['risk_per_trade'], partial_close_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue
                    new_trailing_sl = close - (current_atr * cfg['trailing_sl_atr'])
                    if new_trailing_sl > trade.current_sl:
                        trade.current_sl = new_trailing_sl
                else:
                    if high >= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, "trailing_stop",
                                         cfg['risk_per_trade'], partial_close_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue
                    new_trailing_sl = close + (current_atr * cfg['trailing_sl_atr'])
                    if new_trailing_sl < trade.current_sl:
                        trade.current_sl = new_trailing_sl

        # ================================================================
        # ENTRY SIGNALS (identisch zu RSI-Strategie)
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
            _close_remaining(trade, final_date, final_price, "end_of_data",
                             cfg['risk_per_trade'], partial_close_pct)
        capital += capital * trade.total_pnl_percent
        trades.append(trade)

    return trades, equity_curve, capital


# ============================================================================
# METRICS
# ============================================================================
def calc_metrics(trades, equity_curve, final_capital):
    initial_capital = config.INITIAL_CAPITAL
    trades_df = pd.DataFrame([{
        'pair': t.pair, 'direction': t.direction.name,
        'entry_date': t.entry_date, 'exit_date': t.exit_date,
        'exit_reason': t.exit_reason,
        'pnl': t.total_pnl_percent * 100,
        'r': t.r_multiple, 'holding_days': t.holding_days
    } for t in trades])

    equity_df = pd.DataFrame(equity_curve)
    n = len(trades_df)
    if n == 0:
        return {'total_return': 0, 'cagr': 0, 'max_drawdown': 0, 'profit_factor': 0,
                'win_rate': 0, 'total_trades': 0, 'avg_r': 0, 'avg_win': 0,
                'avg_loss': 0, 'expectancy': 0, 'equity_df': equity_df,
                'trades_df': trades_df, 'final_capital': initial_capital, 'years': 0}

    wins = len(trades_df[trades_df['pnl'] > 0])
    losses = len(trades_df[trades_df['pnl'] < 0])
    wr = wins / n * 100
    lr = 100 - wr
    tr = (final_capital - initial_capital) / initial_capital * 100
    yrs = (equity_df['date'].iloc[-1] - equity_df['date'].iloc[0]).days / 365.25
    cagr = ((final_capital / initial_capital) ** (1 / yrs) - 1) * 100 if yrs > 0 else 0
    equity_df['peak'] = equity_df['equity'].cummax()
    equity_df['dd'] = (equity_df['equity'] - equity_df['peak']) / equity_df['peak'] * 100
    max_dd = equity_df['dd'].min()
    gp = trades_df[trades_df['pnl'] > 0]['pnl'].sum()
    gl = abs(trades_df[trades_df['pnl'] < 0]['pnl'].sum())
    pf = gp / gl if gl > 0 else float('inf')
    avg_r = trades_df['r'].mean()
    avg_win = trades_df[trades_df['pnl'] > 0]['pnl'].mean() if wins > 0 else 0
    avg_loss = trades_df[trades_df['pnl'] < 0]['pnl'].mean() if losses > 0 else 0
    exp = (wr / 100) * avg_win + (lr / 100) * avg_loss

    return {
        'total_return': tr, 'cagr': cagr, 'max_drawdown': max_dd,
        'profit_factor': pf, 'win_rate': wr, 'total_trades': n,
        'avg_r': avg_r, 'avg_win': avg_win, 'avg_loss': avg_loss,
        'expectancy': exp, 'equity_df': equity_df, 'trades_df': trades_df,
        'final_capital': final_capital, 'years': yrs,
    }


# ============================================================================
# PRINT
# ============================================================================
def print_comparison(rsi_is, rsi_oos, exit_is, exit_oos):

    print("\n" + "=" * 100)
    print("  VERGLEICH: RSI OHNE HARD EXIT  vs  RSI + ALMA HARD EXIT")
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
    ]

    header = f"  {'Metrik':<20} {'RSI IS':>12} {'RSI OOS':>12} {'Exit IS':>12} {'Exit OOS':>12} {'Diff OOS':>10}"
    print(f"\n{header}")
    print(f"  {'-' * 20} {'-' * 12} {'-' * 12} {'-' * 12} {'-' * 12} {'-' * 10}")

    for label, key, suffix, fmt in rows:
        ri = rsi_is[key]; ro = rsi_oos[key]
        ei = exit_is[key]; eo = exit_oos[key]

        if key == 'total_trades':
            diff = eo - ro
            print(f"  {label:<20} {ri:>9d}{suffix:>3} {ro:>9d}{suffix:>3} {ei:>9d}{suffix:>3} {eo:>9d}{suffix:>3} {diff:>+7d}   ")
        else:
            diff = eo - ro
            diff_str = f"{diff:+{fmt}}"
            ri_str = f"{ri:{fmt}}"
            ro_str = f"{ro:{fmt}}"
            ei_str = f"{ei:{fmt}}"
            eo_str = f"{eo:{fmt}}"
            print(f"  {label:<20} {ri_str:>9}{suffix:<3} {ro_str:>9}{suffix:<3} {ei_str:>9}{suffix:<3} {eo_str:>9}{suffix:<3} {diff_str:>10}")

    # OOS/IS Ratio
    def ratio(oos, is_val):
        if is_val == 0 or np.isinf(is_val): return 0
        return oos / is_val

    print(f"\n  OOS/IS RATIO:")
    print(f"    {'Metrik':<20} {'RSI OOS/IS':>14} {'Exit OOS/IS':>14} {'Besser?':>10}")
    print(f"    {'-' * 20} {'-' * 14} {'-' * 14} {'-' * 10}")

    for label, key in [('CAGR', 'cagr'), ('Win Rate', 'win_rate'),
                        ('Profit Factor', 'profit_factor'), ('Expectancy', 'expectancy')]:
        rr = ratio(rsi_oos[key], rsi_is[key])
        er = ratio(exit_oos[key], exit_is[key])
        better = "JA" if er > rr else "NEIN"
        print(f"    {label:<20} {rr:>10.2f}x    {er:>10.2f}x    {better:>10}")

    # Exit reason breakdown for Hard Exit version
    exit_df = exit_oos['trades_df']
    if len(exit_df) > 0:
        print(f"\n  EXIT-GRUENDE (Hard Exit, OOS):")
        exit_counts = exit_df['exit_reason'].value_counts()
        for reason, count in exit_counts.items():
            pct = count / len(exit_df) * 100
            avg_pnl = exit_df[exit_df['exit_reason'] == reason]['pnl'].mean()
            print(f"    {reason:<22} {count:>5} ({pct:>5.1f}%)  Avg PnL: {avg_pnl:>+.2f}%")

    # Avg stability
    rsi_stab = np.mean([ratio(rsi_oos['cagr'], rsi_is['cagr']),
                         ratio(rsi_oos['win_rate'], rsi_is['win_rate']),
                         ratio(rsi_oos['profit_factor'], rsi_is['profit_factor'])])
    exit_stab = np.mean([ratio(exit_oos['cagr'], exit_is['cagr']),
                          ratio(exit_oos['win_rate'], exit_is['win_rate']),
                          ratio(exit_oos['profit_factor'], exit_is['profit_factor'])])

    print(f"\n  GESAMT-STABILITAET:")
    print(f"    RSI ohne Hard Exit:  {rsi_stab:.2f}x")
    print(f"    RSI + Hard Exit:     {exit_stab:.2f}x")
    if exit_stab > rsi_stab:
        print(f"    -> Hard Exit ist STABILER ({exit_stab - rsi_stab:+.2f}x)")
    else:
        print(f"    -> Ohne Hard Exit ist STABILER ({rsi_stab - exit_stab:+.2f}x)")


def plot_comparison(rsi_is, rsi_oos, exit_is, exit_oos):
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle('RSI ohne Hard Exit vs RSI + ALMA Hard Exit', fontsize=14, fontweight='bold')

    plots = [
        (axes[0, 0], rsi_is, 'RSI - In-Sample', '#2196F3'),
        (axes[0, 1], rsi_oos, 'RSI - Out-of-Sample', '#FF9800'),
        (axes[1, 0], exit_is, 'RSI + Hard Exit - In-Sample', '#4CAF50'),
        (axes[1, 1], exit_oos, 'RSI + Hard Exit - Out-of-Sample', '#E91E63'),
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
    filepath = Path('results') / 'rsi_hard_exit_comparison.png'
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  Equity Curves gespeichert: {filepath}")


# ============================================================================
# MAIN
# ============================================================================
def main():
    cfg = STRATEGY_CONFIG

    print("\n" + "=" * 100)
    print("  ALMA HARD EXIT TEST")
    print("  RSI(14) [55/45]  vs  RSI(14) [55/45] + ALMA Hard Exit")
    print("=" * 100)
    print(f"  IS: {IS_START} bis {IS_END}  |  OOS: {OOS_START} bis {OOS_END}")
    print(f"  Hard Exit: LONG -> Close < ALMA = Exit | SHORT -> Close > ALMA = Exit")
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

    # RSI ohne Hard Exit
    print("\n[3/6] RSI IS...")
    r_is_t, r_is_e, r_is_c = run_strategy_with_rsi(is_pairs)
    print(f"  {len(r_is_t)} Trades, ${r_is_c:,.0f}")

    print("[4/6] RSI OOS...")
    r_oos_t, r_oos_e, r_oos_c = run_strategy_with_rsi(oos_pairs)
    print(f"  {len(r_oos_t)} Trades, ${r_oos_c:,.0f}")

    # RSI mit Hard Exit
    print("[5/6] RSI + Hard Exit IS...")
    e_is_t, e_is_e, e_is_c = run_rsi_with_hard_exit(is_pairs)
    print(f"  {len(e_is_t)} Trades, ${e_is_c:,.0f}")

    print("[6/6] RSI + Hard Exit OOS...")
    e_oos_t, e_oos_e, e_oos_c = run_rsi_with_hard_exit(oos_pairs)
    print(f"  {len(e_oos_t)} Trades, ${e_oos_c:,.0f}")

    # Metrics
    rsi_is = calc_metrics(r_is_t, r_is_e, r_is_c)
    rsi_oos = calc_metrics(r_oos_t, r_oos_e, r_oos_c)
    exit_is = calc_metrics(e_is_t, e_is_e, e_is_c)
    exit_oos = calc_metrics(e_oos_t, e_oos_e, e_oos_c)

    # Print + Plot
    print_comparison(rsi_is, rsi_oos, exit_is, exit_oos)
    plot_comparison(rsi_is, rsi_oos, exit_is, exit_oos)

    print("\n" + "=" * 100)
    print("  TEST ABGESCHLOSSEN")
    print("=" * 100)


if __name__ == "__main__":
    main()
