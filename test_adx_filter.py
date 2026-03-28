"""
ADX TRENDSTAERKE-FILTER TEST
==============================
Vergleicht die Base-Strategie (ALMA + Stochastic + WAE) mit und ohne ADX-Filter.

Aenderung: Trade nur wenn ADX(14) > 20
Alle anderen Parameter bleiben identisch.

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
from indicators.base import Signal, calculate_atr
from indicators.baselines import BASELINES
from indicators.confirmations import CONFIRMATIONS
from indicators.volume import VOLUME_INDICATORS
from current_strategy_summary import (
    run_strategy_backtest, STRATEGY_CONFIG,
    Trade, TradeState, _close_trade, _close_remaining
)
import config


# ============================================================================
# ADX PARAMETERS
# ============================================================================
ADX_PERIOD = 14
ADX_THRESHOLD = 20

IS_START = '2010-01-01'
IS_END = '2018-12-31'
OOS_START = '2019-01-01'
OOS_END = '2025-12-31'


# ============================================================================
# BACKTEST MIT ADX FILTER
# ============================================================================
def run_strategy_with_adx(pairs_data: Dict[str, pd.DataFrame]) -> tuple:
    """Identisch zur Base-Strategie, aber mit ADX > 20 Filter."""

    cfg = STRATEGY_CONFIG
    partial_close_pct = 0.5
    initial_capital = config.INITIAL_CAPITAL

    baseline = BASELINES['alma'](period=cfg['baseline']['period'])
    c1 = CONFIRMATIONS['stochastic'](
        k_period=cfg['c1']['k_period'],
        d_period=cfg['c1']['d_period']
    )
    volume = VOLUME_INDICATORS['wae']()
    adx_indicator = CONFIRMATIONS['adx'](period=ADX_PERIOD, threshold=ADX_THRESHOLD)

    # Prepare data
    prepared_data = {}
    for pair, df in pairs_data.items():
        df = df.copy()
        df['atr'] = calculate_atr(df, config.ATR_PERIOD)
        df = baseline.calculate(df)
        df = c1.calculate(df)
        df = volume.calculate(df)
        df = adx_indicator.calculate(df)
        prepared_data[pair] = df

    trades: List[Trade] = []
    equity_curve = []
    capital = initial_capital

    all_dates = sorted(set().union(*[set(df.index.tolist()) for df in prepared_data.values()]))
    open_trades: Dict[str, Trade] = {}

    for date in all_dates:
        # Process open trades (identisch zur Base-Strategie)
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

                else:  # SHORT
                    if high >= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, "trailing_stop", cfg['risk_per_trade'], partial_close_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue

                    new_trailing_sl = close + (current_atr * cfg['trailing_sl_atr'])
                    if new_trailing_sl < trade.current_sl:
                        trade.current_sl = new_trailing_sl

        # Check for new signals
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

            baseline_signal = baseline.get_signal(df, idx)
            if baseline_signal == Signal.NEUTRAL:
                continue

            c1_signal = c1.get_signal(df, idx)
            if c1_signal != baseline_signal:
                continue

            if not volume.has_volume(df, idx):
                continue

            # ==========================================
            # NEU: ADX TRENDSTAERKE FILTER
            # Trade nur wenn ADX > 20
            # ==========================================
            adx_val = df['adx'].iloc[idx]
            if pd.isna(adx_val) or adx_val < ADX_THRESHOLD:
                continue

            close_price = df['close'].iloc[idx]
            atr = df['atr'].iloc[idx]
            if pd.isna(atr) or atr <= 0:
                continue

            baseline_value = baseline.get_baseline_value(df, idx)
            if pd.isna(baseline_value):
                continue

            distance = abs(close_price - baseline_value)
            distance_atr = distance / atr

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

    # Close remaining trades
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
# COMPARISON TABLE
# ============================================================================
def print_full_comparison(base_is, base_oos, adx_is, adx_oos):
    """4-Wege Vergleich: Base IS/OOS vs ADX IS/OOS."""

    print("\n" + "=" * 100)
    print("  VERGLEICH: BASE vs BASE + ADX(14) > 20")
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

    header = f"  {'Metrik':<20} {'Base IS':>12} {'Base OOS':>12} {'ADX IS':>12} {'ADX OOS':>12} {'Diff OOS':>10}"
    print(f"\n{header}")
    print(f"  {'-' * 20} {'-' * 12} {'-' * 12} {'-' * 12} {'-' * 12} {'-' * 10}")

    for label, key, suffix, fmt in rows:
        bis = base_is[key]
        boos = base_oos[key]
        ais = adx_is[key]
        aoos = adx_oos[key]

        if key == 'total_trades':
            diff = aoos - boos
            diff_str = f"{diff:>+7d}"
            print(f"  {label:<20} {bis:>9d}{suffix:>3} {boos:>9d}{suffix:>3} {ais:>9d}{suffix:>3} {aoos:>9d}{suffix:>3} {diff_str:>10}")
        else:
            diff = aoos - boos
            bis_s = f"{bis:>{fmt}}{suffix}"
            boos_s = f"{boos:>{fmt}}{suffix}"
            ais_s = f"{ais:>{fmt}}{suffix}"
            aoos_s = f"{aoos:>{fmt}}{suffix}"
            diff_s = f"{diff:>+{fmt}}"
            print(f"  {label:<20} {bis_s:>12} {boos_s:>12} {ais_s:>12} {aoos_s:>12} {diff_s:>10}")

    # Trade reduction
    base_is_trades = base_is['total_trades']
    adx_is_trades = adx_is['total_trades']
    base_oos_trades = base_oos['total_trades']
    adx_oos_trades = adx_oos['total_trades']
    is_reduction = base_is_trades - adx_is_trades
    oos_reduction = base_oos_trades - adx_oos_trades
    is_pct = is_reduction / base_is_trades * 100 if base_is_trades > 0 else 0
    oos_pct = oos_reduction / base_oos_trades * 100 if base_oos_trades > 0 else 0

    print(f"\n  TRADE REDUKTION DURCH ADX-FILTER:")
    print(f"    IS:  {base_is_trades} -> {adx_is_trades} ({is_reduction} Trades entfernt, -{is_pct:.1f}%)")
    print(f"    OOS: {base_oos_trades} -> {adx_oos_trades} ({oos_reduction} Trades entfernt, -{oos_pct:.1f}%)")

    # OOS Stability comparison
    print(f"\n  OOS STABILITAET (OOS/IS Ratio):")

    def ratio(oos, is_val):
        if is_val == 0 or np.isinf(is_val):
            return 0
        return oos / is_val

    def rate(r):
        if r >= 0.85: return "STABIL"
        elif r >= 0.65: return "AKZEPTABEL"
        else: return "INSTABIL"

    metrics_to_check = [
        ('CAGR',           'cagr'),
        ('Win Rate',       'win_rate'),
        ('Profit Factor',  'profit_factor'),
        ('Expectancy',     'expectancy'),
    ]

    print(f"    {'Metrik':<20} {'Base OOS/IS':>14} {'ADX OOS/IS':>14} {'Besser?':>10}")
    print(f"    {'-' * 20} {'-' * 14} {'-' * 14} {'-' * 10}")

    for label, key in metrics_to_check:
        br = ratio(base_oos[key], base_is[key])
        ar = ratio(adx_oos[key], adx_is[key])
        better = "JA" if ar > br else "NEIN"
        print(f"    {label:<20} {br:>10.2f}x    {ar:>10.2f}x    {better:>10}")

    # Final verdict
    base_oos_pf = base_oos['profit_factor']
    adx_oos_pf = adx_oos['profit_factor']
    pf_improved = adx_oos_pf > base_oos_pf

    print(f"\n  KERNFRAGE: Hat sich der OOS Profit Factor verbessert?")
    print(f"    Base OOS PF:  {base_oos_pf:.2f}")
    print(f"    ADX OOS PF:   {adx_oos_pf:.2f}")
    if pf_improved:
        print(f"    -> JA, Profit Factor hat sich um {adx_oos_pf - base_oos_pf:+.2f} verbessert!")
    else:
        print(f"    -> NEIN, Profit Factor hat sich um {adx_oos_pf - base_oos_pf:+.2f} verschlechtert.")


def plot_comparison(base_is, base_oos, adx_is, adx_oos):
    """4 Equity Curves nebeneinander."""

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle('Base vs Base + ADX(14) > 20: IS/OOS Vergleich', fontsize=14, fontweight='bold')

    plots = [
        (axes[0, 0], base_is, 'Base - In-Sample', '#2196F3'),
        (axes[0, 1], base_oos, 'Base - Out-of-Sample', '#FF9800'),
        (axes[1, 0], adx_is, 'ADX Filter - In-Sample', '#4CAF50'),
        (axes[1, 1], adx_oos, 'ADX Filter - Out-of-Sample', '#E91E63'),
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
    filepath = Path('results') / 'adx_filter_comparison.png'
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  Equity Curves gespeichert: {filepath}")


# ============================================================================
# MAIN
# ============================================================================
def main():
    cfg = STRATEGY_CONFIG

    print("\n" + "=" * 100)
    print("  ADX TRENDSTAERKE-FILTER TEST")
    print("  Base: ALMA(50) + Stochastic + WAE  vs  Base + ADX(14) > 20")
    print("=" * 100)
    print(f"  IS:  {IS_START} bis {IS_END}  |  OOS: {OOS_START} bis {OOS_END}")
    print(f"  ADX Filter: Periode {ADX_PERIOD}, Threshold > {ADX_THRESHOLD}")
    print("=" * 100)

    # Load data
    print("\n[1/6] Lade Daten...")
    pairs_data = load_all_pairs('data')
    fx_pairs = {k: v for k, v in pairs_data.items()
                if k not in ['BTCUSD', 'ETHUSD', 'BRENTCMDUSD']
                and k not in cfg['excluded_pairs']}
    print(f"  {len(fx_pairs)} Paare geladen")

    # Split
    print("\n[2/6] Teile Daten...")
    is_pairs = {}
    oos_pairs = {}
    for pair, df in fx_pairs.items():
        is_df = filter_date_range(df, IS_START, IS_END)
        oos_df = filter_date_range(df, OOS_START, OOS_END)
        if len(is_df) > 50:
            is_pairs[pair] = is_df
        if len(oos_df) > 50:
            oos_pairs[pair] = oos_df
    print(f"  IS: {len(is_pairs)} Paare | OOS: {len(oos_pairs)} Paare")

    # Base IS
    print("\n[3/6] Base Strategie IS...")
    b_is_trades, b_is_eq, b_is_cap = run_strategy_backtest(is_pairs)
    print(f"  {len(b_is_trades)} Trades, ${b_is_cap:,.0f}")

    # Base OOS
    print("[4/6] Base Strategie OOS...")
    b_oos_trades, b_oos_eq, b_oos_cap = run_strategy_backtest(oos_pairs)
    print(f"  {len(b_oos_trades)} Trades, ${b_oos_cap:,.0f}")

    # ADX IS
    print("[5/6] ADX Filter IS...")
    a_is_trades, a_is_eq, a_is_cap = run_strategy_with_adx(is_pairs)
    print(f"  {len(a_is_trades)} Trades, ${a_is_cap:,.0f}")

    # ADX OOS
    print("[6/6] ADX Filter OOS...")
    a_oos_trades, a_oos_eq, a_oos_cap = run_strategy_with_adx(oos_pairs)
    print(f"  {len(a_oos_trades)} Trades, ${a_oos_cap:,.0f}")

    # Calculate metrics
    base_is = calc_metrics(b_is_trades, b_is_eq, b_is_cap)
    base_oos = calc_metrics(b_oos_trades, b_oos_eq, b_oos_cap)
    adx_is = calc_metrics(a_is_trades, a_is_eq, a_is_cap)
    adx_oos = calc_metrics(a_oos_trades, a_oos_eq, a_oos_cap)

    # Print comparison
    print_full_comparison(base_is, base_oos, adx_is, adx_oos)

    # Plot
    plot_comparison(base_is, base_oos, adx_is, adx_oos)

    print("\n" + "=" * 100)
    print("  TEST ABGESCHLOSSEN")
    print("=" * 100)


if __name__ == "__main__":
    main()
