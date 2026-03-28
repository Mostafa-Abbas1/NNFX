"""
RSI CONFIRMATION TEST
======================
Base-Strategie mit RSI(14) statt Stochastic als Confirmation.

Entry Long:  Baseline Cross + RSI(14) > 55 + WAE Volume
Entry Short: Baseline Cross + RSI(14) < 45 + WAE Volume

Alle anderen Parameter identisch zur Base-Strategie.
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
    run_strategy_backtest, STRATEGY_CONFIG,
    Trade, TradeState, _close_trade, _close_remaining
)
import config


# ============================================================================
# RSI PARAMETERS
# ============================================================================
RSI_PERIOD = 14
RSI_LONG_THRESHOLD = 55
RSI_SHORT_THRESHOLD = 45

IS_START = '2010-01-01'
IS_END = '2018-12-31'
OOS_START = '2019-01-01'
OOS_END = '2025-12-31'


# ============================================================================
# BACKTEST MIT RSI CONFIRMATION
# ============================================================================
def run_strategy_with_rsi(pairs_data: Dict[str, pd.DataFrame]) -> tuple:
    """Base-Strategie mit RSI statt Stochastic."""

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
        # PROCESS OPEN TRADES (identisch zur Base)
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

        # ================================================================
        # ENTRY SIGNALS - RSI statt Stochastic
        # ================================================================
        for pair, df in prepared_data.items():
            if pair in open_trades:
                continue
            if date not in df.index:
                continue

            idx = df.index.get_loc(date)
            if idx < 50:
                continue

            # Skip Friday
            if cfg.get('skip_friday_signals', False) and date.dayofweek == 4:
                continue

            # 1. Baseline Cross (Trigger)
            baseline_signal = baseline.get_signal(df, idx)
            if baseline_signal == Signal.NEUTRAL:
                continue

            # 2. RSI Confirmation (statt Stochastic)
            rsi_val = df['rsi'].iloc[idx]
            if pd.isna(rsi_val):
                continue

            if baseline_signal == Signal.LONG and rsi_val <= RSI_LONG_THRESHOLD:
                continue
            if baseline_signal == Signal.SHORT and rsi_val >= RSI_SHORT_THRESHOLD:
                continue

            # 3. WAE Volume
            if not volume.has_volume(df, idx):
                continue

            # 4. Baseline Distance Filter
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

            # Open trade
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
def print_comparison(base_is, base_oos, rsi_is, rsi_oos):
    """Vergleich Base (Stochastic) vs RSI."""

    print("\n" + "=" * 100)
    print("  VERGLEICH: STOCHASTIC vs RSI(14) [55/45] ALS CONFIRMATION")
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

    header = f"  {'Metrik':<20} {'Stoch IS':>12} {'Stoch OOS':>12} {'RSI IS':>12} {'RSI OOS':>12} {'Diff OOS':>10}"
    print(f"\n{header}")
    print(f"  {'-' * 20} {'-' * 12} {'-' * 12} {'-' * 12} {'-' * 12} {'-' * 10}")

    for label, key, suffix, fmt in rows:
        bis = base_is[key]
        boos = base_oos[key]
        ris = rsi_is[key]
        roos = rsi_oos[key]

        if key == 'total_trades':
            diff = roos - boos
            print(f"  {label:<20} {bis:>9d}{suffix:>3} {boos:>9d}{suffix:>3} {ris:>9d}{suffix:>3} {roos:>9d}{suffix:>3} {diff:>+7d}   ")
        else:
            diff = roos - boos
            bis_s = f"{bis:>{fmt}}{suffix}"
            boos_s = f"{boos:>{fmt}}{suffix}"
            ris_s = f"{ris:>{fmt}}{suffix}"
            roos_s = f"{roos:>{fmt}}{suffix}"
            diff_s = f"{diff:>+{fmt}}"
            print(f"  {label:<20} {bis_s:>12} {boos_s:>12} {ris_s:>12} {roos_s:>12} {diff_s:>10}")

    # OOS Stability
    def ratio(oos, is_val):
        if is_val == 0 or np.isinf(is_val): return 0
        return oos / is_val

    print(f"\n  OOS STABILITAET (OOS/IS Ratio):")
    print(f"    {'Metrik':<20} {'Stoch OOS/IS':>14} {'RSI OOS/IS':>14} {'Besser?':>10}")
    print(f"    {'-' * 20} {'-' * 14} {'-' * 14} {'-' * 10}")

    for label, key in [('CAGR', 'cagr'), ('Win Rate', 'win_rate'),
                        ('Profit Factor', 'profit_factor'), ('Expectancy', 'expectancy')]:
        br = ratio(base_oos[key], base_is[key])
        rr = ratio(rsi_oos[key], rsi_is[key])
        better = "JA" if rr > br else "NEIN"
        print(f"    {label:<20} {br:>10.2f}x    {rr:>10.2f}x    {better:>10}")

    # Trade reduction
    print(f"\n  TRADE-VERGLEICH:")
    print(f"    Stochastic IS:  {base_is['total_trades']} Trades")
    print(f"    RSI IS:         {rsi_is['total_trades']} Trades ({rsi_is['total_trades'] - base_is['total_trades']:+d})")
    print(f"    Stochastic OOS: {base_oos['total_trades']} Trades")
    print(f"    RSI OOS:        {rsi_oos['total_trades']} Trades ({rsi_oos['total_trades'] - base_oos['total_trades']:+d})")

    # Verdict
    print(f"\n  KERNFRAGE: Ist RSI Momentum-Confirmation stabiler als Stochastic-Crossover?")
    stoch_stability = np.mean([ratio(base_oos['cagr'], base_is['cagr']),
                                ratio(base_oos['win_rate'], base_is['win_rate']),
                                ratio(base_oos['profit_factor'], base_is['profit_factor'])])
    rsi_stability = np.mean([ratio(rsi_oos['cagr'], rsi_is['cagr']),
                              ratio(rsi_oos['win_rate'], rsi_is['win_rate']),
                              ratio(rsi_oos['profit_factor'], rsi_is['profit_factor'])])
    print(f"    Stochastic avg Stabilitaet: {stoch_stability:.2f}x")
    print(f"    RSI avg Stabilitaet:        {rsi_stability:.2f}x")
    if rsi_stability > stoch_stability:
        print(f"    -> RSI ist STABILER ({rsi_stability - stoch_stability:+.2f}x)")
    else:
        print(f"    -> Stochastic ist STABILER ({stoch_stability - rsi_stability:+.2f}x)")


def plot_comparison(base_is, base_oos, rsi_is, rsi_oos):
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle('Stochastic vs RSI(14) [55/45]: IS/OOS Vergleich', fontsize=14, fontweight='bold')

    plots = [
        (axes[0, 0], base_is, 'Stochastic - In-Sample', '#2196F3'),
        (axes[0, 1], base_oos, 'Stochastic - Out-of-Sample', '#FF9800'),
        (axes[1, 0], rsi_is, 'RSI(14) - In-Sample', '#4CAF50'),
        (axes[1, 1], rsi_oos, 'RSI(14) - Out-of-Sample', '#E91E63'),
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
    filepath = Path('results') / 'rsi_vs_stochastic_comparison.png'
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  Equity Curves gespeichert: {filepath}")


# ============================================================================
# MAIN
# ============================================================================
def main():
    cfg = STRATEGY_CONFIG

    print("\n" + "=" * 100)
    print("  RSI CONFIRMATION TEST")
    print("  Base (Stochastic)  vs  RSI(14) > 55 / < 45")
    print("=" * 100)
    print(f"  IS:  {IS_START} bis {IS_END}  |  OOS: {OOS_START} bis {OOS_END}")
    print(f"  RSI: Periode {RSI_PERIOD}, LONG > {RSI_LONG_THRESHOLD}, SHORT < {RSI_SHORT_THRESHOLD}")
    print(f"  Alles andere identisch: ALMA(50), WAE, Trailing, Friday-Filter, Pair-Exclusions")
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

    # Base IS
    print("\n[3/6] Stochastic IS...")
    b_is_t, b_is_e, b_is_c = run_strategy_backtest(is_pairs)
    print(f"  {len(b_is_t)} Trades, ${b_is_c:,.0f}")

    # Base OOS
    print("[4/6] Stochastic OOS...")
    b_oos_t, b_oos_e, b_oos_c = run_strategy_backtest(oos_pairs)
    print(f"  {len(b_oos_t)} Trades, ${b_oos_c:,.0f}")

    # RSI IS
    print("[5/6] RSI IS...")
    r_is_t, r_is_e, r_is_c = run_strategy_with_rsi(is_pairs)
    print(f"  {len(r_is_t)} Trades, ${r_is_c:,.0f}")

    # RSI OOS
    print("[6/6] RSI OOS...")
    r_oos_t, r_oos_e, r_oos_c = run_strategy_with_rsi(oos_pairs)
    print(f"  {len(r_oos_t)} Trades, ${r_oos_c:,.0f}")

    # Metrics
    base_is = calc_metrics(b_is_t, b_is_e, b_is_c)
    base_oos = calc_metrics(b_oos_t, b_oos_e, b_oos_c)
    rsi_is = calc_metrics(r_is_t, r_is_e, r_is_c)
    rsi_oos = calc_metrics(r_oos_t, r_oos_e, r_oos_c)

    # Print
    print_comparison(base_is, base_oos, rsi_is, rsi_oos)

    # Plot
    plot_comparison(base_is, base_oos, rsi_is, rsi_oos)

    print("\n" + "=" * 100)
    print("  TEST ABGESCHLOSSEN")
    print("=" * 100)


if __name__ == "__main__":
    main()
