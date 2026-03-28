"""
STOCHASTIC vs RSI - VOLLER VERGLEICH AUF ALLEN PAAREN
======================================================
A: Original Strategie (Stochastic K>D, kein C2, 1.5% Risiko, SL 1.5 ATR)
B: Finale Strategie   (RSI 55/45, Momentum C2, 2% Risiko, SL 1.75 ATR)

Auf allen FX-Paaren, IS/OOS, mit durchschnittlich offenen Trades pro Tag.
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
from indicators.confirmations import CONFIRMATIONS
from indicators.volume import VOLUME_INDICATORS
from current_strategy_summary import (
    STRATEGY_CONFIG, Trade, TradeState, _close_trade, _close_remaining
)
from test_rsi_confirmation import calc_metrics
import config


IS_START = '2010-01-01'
IS_END = '2018-12-31'
OOS_START = '2019-01-01'
OOS_END = '2025-12-31'

# Alle FX Paare (kein Crypto/Commodities)
ALL_FX_PAIRS = [
    'AUDCAD', 'AUDCHF', 'AUDJPY', 'AUDNZD', 'AUDUSD',
    'CADCHF', 'CADJPY', 'CHFJPY',
    'EURAUD', 'EURCAD', 'EURCHF', 'EURGBP', 'EURJPY', 'EURNZD', 'EURUSD',
    'GBPAUD', 'GBPCAD', 'GBPCHF', 'GBPJPY', 'GBPNZD', 'GBPUSD',
    'NZDCAD', 'NZDCHF', 'NZDJPY', 'NZDUSD',
    'USDCAD', 'USDCHF', 'USDJPY',
]


def run_stochastic_strategy(pairs_data: Dict[str, pd.DataFrame]) -> tuple:
    """Original Strategie: Stochastic K>D, kein C2, 1.5% Risiko, SL 1.5 ATR."""

    cfg = STRATEGY_CONFIG
    partial_close_pct = 0.5
    initial_capital = config.INITIAL_CAPITAL
    risk_pct = 0.015
    sl_atr = 1.5

    baseline = BASELINES['alma'](period=50)
    stoch = CONFIRMATIONS['stochastic'](k_period=14, d_period=3)
    volume = VOLUME_INDICATORS['wae']()

    prepared_data = {}
    for pair, df in pairs_data.items():
        df = df.copy()
        df['atr'] = calculate_atr(df, config.ATR_PERIOD)
        df = baseline.calculate(df)
        df = stoch.calculate(df)
        df = volume.calculate(df)
        prepared_data[pair] = df

    trades: List[Trade] = []
    equity_curve = []
    capital = initial_capital
    daily_open_counts = []

    all_dates = sorted(set().union(*[set(df.index.tolist()) for df in prepared_data.values()]))
    open_trades: Dict[str, Trade] = {}

    for date in all_dates:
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
                        _close_trade(trade, date, trade.current_sl, "stop_loss", risk_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue
                    tp_level = trade.entry_price + (trade.atr_at_entry * cfg['partial_tp_atr'])
                    if high >= tp_level:
                        sl_dist = abs(trade.entry_price - trade.initial_sl)
                        profit_dist = tp_level - trade.entry_price
                        r_mult = profit_dist / sl_dist if sl_dist > 0 else 0
                        trade.partial_pnl_percent = (risk_pct * r_mult) * partial_close_pct
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL
                        new_trailing_sl = close - (current_atr * cfg['trailing_sl_atr'])
                        if new_trailing_sl > trade.current_sl:
                            trade.current_sl = new_trailing_sl
                else:
                    if high >= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, "stop_loss", risk_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue
                    tp_level = trade.entry_price - (trade.atr_at_entry * cfg['partial_tp_atr'])
                    if low <= tp_level:
                        sl_dist = abs(trade.entry_price - trade.initial_sl)
                        profit_dist = trade.entry_price - tp_level
                        r_mult = profit_dist / sl_dist if sl_dist > 0 else 0
                        trade.partial_pnl_percent = (risk_pct * r_mult) * partial_close_pct
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL
                        new_trailing_sl = close + (current_atr * cfg['trailing_sl_atr'])
                        if new_trailing_sl < trade.current_sl:
                            trade.current_sl = new_trailing_sl

            elif trade.state == TradeState.PARTIAL:
                if trade.direction == Signal.LONG:
                    if low <= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, "trailing_stop", risk_pct, partial_close_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue
                    new_trailing_sl = close - (current_atr * cfg['trailing_sl_atr'])
                    if new_trailing_sl > trade.current_sl:
                        trade.current_sl = new_trailing_sl
                else:
                    if high >= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, "trailing_stop", risk_pct, partial_close_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue
                    new_trailing_sl = close + (current_atr * cfg['trailing_sl_atr'])
                    if new_trailing_sl < trade.current_sl:
                        trade.current_sl = new_trailing_sl

        # Entry
        for pair, df in prepared_data.items():
            if pair in open_trades:
                continue
            if date not in df.index:
                continue
            idx = df.index.get_loc(date)
            if idx < 50:
                continue
            if date.dayofweek == 4:
                continue

            baseline_signal = baseline.get_signal(df, idx)
            if baseline_signal == Signal.NEUTRAL:
                continue

            stoch_signal = stoch.get_signal(df, idx)
            if stoch_signal != baseline_signal:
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
                sl = close_price - (atr * sl_atr)
            else:
                sl = close_price + (atr * sl_atr)

            open_trades[pair] = Trade(
                pair=pair, entry_date=date, entry_price=close_price,
                direction=baseline_signal, initial_sl=sl, atr_at_entry=atr
            )

        daily_open_counts.append(len(open_trades))
        equity_curve.append({'date': date, 'equity': capital})

    for pair, trade in open_trades.items():
        df = prepared_data[pair]
        final_price = df['close'].iloc[-1]
        final_date = df.index[-1]
        if trade.state == TradeState.OPEN:
            _close_trade(trade, final_date, final_price, "end_of_data", risk_pct)
        else:
            _close_remaining(trade, final_date, final_price, "end_of_data", risk_pct, partial_close_pct)
        capital += capital * trade.total_pnl_percent
        trades.append(trade)

    avg_open = np.mean(daily_open_counts) if daily_open_counts else 0
    max_open = max(daily_open_counts) if daily_open_counts else 0

    return trades, equity_curve, capital, avg_open, max_open


def run_rsi_strategy(pairs_data: Dict[str, pd.DataFrame]) -> tuple:
    """Finale Strategie: RSI 55/45, Momentum C2, 2% Risiko, SL 1.75 ATR."""

    cfg = STRATEGY_CONFIG
    partial_close_pct = 0.5
    initial_capital = config.INITIAL_CAPITAL
    risk_pct = 0.02
    sl_atr = 1.75

    baseline = BASELINES['alma'](period=50)
    volume = VOLUME_INDICATORS['wae']()

    prepared_data = {}
    for pair, df in pairs_data.items():
        df = df.copy()
        df['atr'] = calculate_atr(df, config.ATR_PERIOD)
        df = baseline.calculate(df)
        df = volume.calculate(df)
        df['rsi'] = calculate_rsi(df['close'], 14)
        df['momentum'] = df['close'] - df['close'].shift(10)
        prepared_data[pair] = df

    trades: List[Trade] = []
    equity_curve = []
    capital = initial_capital
    daily_open_counts = []

    all_dates = sorted(set().union(*[set(df.index.tolist()) for df in prepared_data.values()]))
    open_trades: Dict[str, Trade] = {}

    for date in all_dates:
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
                        _close_trade(trade, date, trade.current_sl, "stop_loss", risk_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue
                    tp_level = trade.entry_price + (trade.atr_at_entry * cfg['partial_tp_atr'])
                    if high >= tp_level:
                        sl_dist = abs(trade.entry_price - trade.initial_sl)
                        profit_dist = tp_level - trade.entry_price
                        r_mult = profit_dist / sl_dist if sl_dist > 0 else 0
                        trade.partial_pnl_percent = (risk_pct * r_mult) * partial_close_pct
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL
                        new_trailing_sl = close - (current_atr * cfg['trailing_sl_atr'])
                        if new_trailing_sl > trade.current_sl:
                            trade.current_sl = new_trailing_sl
                else:
                    if high >= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, "stop_loss", risk_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue
                    tp_level = trade.entry_price - (trade.atr_at_entry * cfg['partial_tp_atr'])
                    if low <= tp_level:
                        sl_dist = abs(trade.entry_price - trade.initial_sl)
                        profit_dist = trade.entry_price - tp_level
                        r_mult = profit_dist / sl_dist if sl_dist > 0 else 0
                        trade.partial_pnl_percent = (risk_pct * r_mult) * partial_close_pct
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL
                        new_trailing_sl = close + (current_atr * cfg['trailing_sl_atr'])
                        if new_trailing_sl < trade.current_sl:
                            trade.current_sl = new_trailing_sl

            elif trade.state == TradeState.PARTIAL:
                if trade.direction == Signal.LONG:
                    if low <= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, "trailing_stop", risk_pct, partial_close_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue
                    new_trailing_sl = close - (current_atr * cfg['trailing_sl_atr'])
                    if new_trailing_sl > trade.current_sl:
                        trade.current_sl = new_trailing_sl
                else:
                    if high >= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, "trailing_stop", risk_pct, partial_close_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue
                    new_trailing_sl = close + (current_atr * cfg['trailing_sl_atr'])
                    if new_trailing_sl < trade.current_sl:
                        trade.current_sl = new_trailing_sl

        # Entry
        for pair, df in prepared_data.items():
            if pair in open_trades:
                continue
            if date not in df.index:
                continue
            idx = df.index.get_loc(date)
            if idx < 50:
                continue
            if date.dayofweek == 4:
                continue

            baseline_signal = baseline.get_signal(df, idx)
            if baseline_signal == Signal.NEUTRAL:
                continue

            rsi_val = df['rsi'].iloc[idx]
            if pd.isna(rsi_val):
                continue
            if baseline_signal == Signal.LONG and rsi_val <= 55:
                continue
            if baseline_signal == Signal.SHORT and rsi_val >= 45:
                continue

            mom_val = df['momentum'].iloc[idx]
            if pd.isna(mom_val):
                continue
            if baseline_signal == Signal.LONG and mom_val <= 0:
                continue
            if baseline_signal == Signal.SHORT and mom_val >= 0:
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
                sl = close_price - (atr * sl_atr)
            else:
                sl = close_price + (atr * sl_atr)

            open_trades[pair] = Trade(
                pair=pair, entry_date=date, entry_price=close_price,
                direction=baseline_signal, initial_sl=sl, atr_at_entry=atr
            )

        daily_open_counts.append(len(open_trades))
        equity_curve.append({'date': date, 'equity': capital})

    for pair, trade in open_trades.items():
        df = prepared_data[pair]
        final_price = df['close'].iloc[-1]
        final_date = df.index[-1]
        if trade.state == TradeState.OPEN:
            _close_trade(trade, final_date, final_price, "end_of_data", risk_pct)
        else:
            _close_remaining(trade, final_date, final_price, "end_of_data", risk_pct, partial_close_pct)
        capital += capital * trade.total_pnl_percent
        trades.append(trade)

    avg_open = np.mean(daily_open_counts) if daily_open_counts else 0
    max_open = max(daily_open_counts) if daily_open_counts else 0

    return trades, equity_curve, capital, avg_open, max_open


def main():
    print("=" * 120)
    print("  STOCHASTIC vs RSI - VOLLER VERGLEICH AUF ALLEN 28 FX-PAAREN")
    print("=" * 120)
    print(f"  A: Original  -> ALMA(50) + Stochastic(14,3) K>D + WAE | 1.5% Risiko | SL 1.5 ATR")
    print(f"  B: Finale    -> ALMA(50) + RSI(14) [55/45] + Momentum(10) + WAE | 2% Risiko | SL 1.75 ATR")
    print(f"  IS: {IS_START} bis {IS_END}  |  OOS: {OOS_START} bis {OOS_END}")
    print(f"  {len(ALL_FX_PAIRS)} FX-Paare")
    print("=" * 120)

    # Load data
    print("\n[1] Lade Daten...")
    all_data = load_all_pairs('data')
    fx_pairs = {k: v for k, v in all_data.items() if k in ALL_FX_PAIRS}
    print(f"  {len(fx_pairs)} Paare geladen")

    is_pairs = {}
    oos_pairs = {}
    for pair, df in fx_pairs.items():
        is_df = filter_date_range(df, IS_START, IS_END)
        oos_df = filter_date_range(df, OOS_START, OOS_END)
        if len(is_df) > 50:
            is_pairs[pair] = is_df
        if len(oos_df) > 50:
            oos_pairs[pair] = oos_df
    print(f"  IS: {len(is_pairs)} | OOS: {len(oos_pairs)}")

    # A: Stochastic
    print("\n[2] A: Stochastic IS...")
    a_is_t, a_is_e, a_is_c, a_is_avg, a_is_max = run_stochastic_strategy(is_pairs)
    a_is_m = calc_metrics(a_is_t, a_is_e, a_is_c)
    print(f"  {len(a_is_t)} Trades, ${a_is_c:,.0f}, Avg Open: {a_is_avg:.1f}, Max Open: {a_is_max}")

    print("[3] A: Stochastic OOS...")
    a_oos_t, a_oos_e, a_oos_c, a_oos_avg, a_oos_max = run_stochastic_strategy(oos_pairs)
    a_oos_m = calc_metrics(a_oos_t, a_oos_e, a_oos_c)
    print(f"  {len(a_oos_t)} Trades, ${a_oos_c:,.0f}, Avg Open: {a_oos_avg:.1f}, Max Open: {a_oos_max}")

    # B: RSI
    print("\n[4] B: RSI + Momentum IS...")
    b_is_t, b_is_e, b_is_c, b_is_avg, b_is_max = run_rsi_strategy(is_pairs)
    b_is_m = calc_metrics(b_is_t, b_is_e, b_is_c)
    print(f"  {len(b_is_t)} Trades, ${b_is_c:,.0f}, Avg Open: {b_is_avg:.1f}, Max Open: {b_is_max}")

    print("[5] B: RSI + Momentum OOS...")
    b_oos_t, b_oos_e, b_oos_c, b_oos_avg, b_oos_max = run_rsi_strategy(oos_pairs)
    b_oos_m = calc_metrics(b_oos_t, b_oos_e, b_oos_c)
    print(f"  {len(b_oos_t)} Trades, ${b_oos_c:,.0f}, Avg Open: {b_oos_avg:.1f}, Max Open: {b_oos_max}")

    # ================================================================
    # RESULTS
    # ================================================================
    print("\n" + "=" * 120)
    print("  OOS ERGEBNISSE (2019-2025) - ALLE 28 FX-PAARE")
    print("=" * 120)
    print(f"\n  {'Strategie':<35} {'Trades':>7} {'CAGR':>8} {'MaxDD':>8} {'PF':>7} {'WR':>7} {'Expect':>9} {'CAGR/DD':>8} {'AvgOpen':>8} {'MaxOpen':>8}")
    print(f"  {'-'*35} {'-'*7} {'-'*8} {'-'*8} {'-'*7} {'-'*7} {'-'*9} {'-'*8} {'-'*8} {'-'*8}")

    a_cagr_dd = a_oos_m['cagr'] / abs(a_oos_m['max_drawdown']) if a_oos_m['max_drawdown'] != 0 else 0
    b_cagr_dd = b_oos_m['cagr'] / abs(b_oos_m['max_drawdown']) if b_oos_m['max_drawdown'] != 0 else 0

    print(f"  {'A: Stoch(14) 1.5% SL1.5':<35} {a_oos_m['total_trades']:>7} {a_oos_m['cagr']:>7.1f}% {a_oos_m['max_drawdown']:>7.1f}% {a_oos_m['profit_factor']:>6.2f} {a_oos_m['win_rate']:>6.1f}% {a_oos_m['expectancy']:>+8.4f}% {a_cagr_dd:>7.2f}x {a_oos_avg:>7.1f} {a_oos_max:>8}")
    print(f"  {'B: RSI(14)+Mom(10) 2% SL1.75':<35} {b_oos_m['total_trades']:>7} {b_oos_m['cagr']:>7.1f}% {b_oos_m['max_drawdown']:>7.1f}% {b_oos_m['profit_factor']:>6.2f} {b_oos_m['win_rate']:>6.1f}% {b_oos_m['expectancy']:>+8.4f}% {b_cagr_dd:>7.2f}x {b_oos_avg:>7.1f} {b_oos_max:>8}")

    print(f"\n  IS ERGEBNISSE (2010-2018) - ALLE 28 FX-PAARE:")
    print(f"  {'Strategie':<35} {'Trades':>7} {'CAGR':>8} {'MaxDD':>8} {'PF':>7} {'WR':>7} {'Expect':>9} {'CAGR/DD':>8} {'AvgOpen':>8} {'MaxOpen':>8}")
    print(f"  {'-'*35} {'-'*7} {'-'*8} {'-'*8} {'-'*7} {'-'*7} {'-'*9} {'-'*8} {'-'*8} {'-'*8}")

    a_is_cagr_dd = a_is_m['cagr'] / abs(a_is_m['max_drawdown']) if a_is_m['max_drawdown'] != 0 else 0
    b_is_cagr_dd = b_is_m['cagr'] / abs(b_is_m['max_drawdown']) if b_is_m['max_drawdown'] != 0 else 0

    print(f"  {'A: Stoch(14) 1.5% SL1.5':<35} {a_is_m['total_trades']:>7} {a_is_m['cagr']:>7.1f}% {a_is_m['max_drawdown']:>7.1f}% {a_is_m['profit_factor']:>6.2f} {a_is_m['win_rate']:>6.1f}% {a_is_m['expectancy']:>+8.4f}% {a_is_cagr_dd:>7.2f}x {a_is_avg:>7.1f} {a_is_max:>8}")
    print(f"  {'B: RSI(14)+Mom(10) 2% SL1.75':<35} {b_is_m['total_trades']:>7} {b_is_m['cagr']:>7.1f}% {b_is_m['max_drawdown']:>7.1f}% {b_is_m['profit_factor']:>6.2f} {b_is_m['win_rate']:>6.1f}% {b_is_m['expectancy']:>+8.4f}% {b_is_cagr_dd:>7.2f}x {b_is_avg:>7.1f} {b_is_max:>8}")

    # Stability
    print(f"\n  STABILITAET (OOS/IS Ratio):")
    print(f"  {'Strategie':<35} {'CAGR':>9} {'WR':>9} {'PF':>9} {'Avg Stab':>10}")
    print(f"  {'-'*35} {'-'*9} {'-'*9} {'-'*9} {'-'*10}")

    for label, is_m, oos_m in [("A: Stoch(14) 1.5% SL1.5", a_is_m, a_oos_m),
                                ("B: RSI(14)+Mom(10) 2% SL1.75", b_is_m, b_oos_m)]:
        cagr_r = oos_m['cagr'] / is_m['cagr'] if is_m['cagr'] != 0 else 0
        wr_r = oos_m['win_rate'] / is_m['win_rate'] if is_m['win_rate'] != 0 else 0
        pf_r = oos_m['profit_factor'] / is_m['profit_factor'] if is_m['profit_factor'] != 0 else 0
        avg = np.mean([cagr_r, wr_r, pf_r])
        print(f"  {label:<35} {cagr_r:>8.2f}x {wr_r:>8.2f}x {pf_r:>8.2f}x {avg:>9.2f}x")

    # Trade Exposure
    print(f"\n  TRADE EXPOSURE (Durchschnitt offene Trades pro Tag):")
    print(f"  {'Strategie':<35} {'IS Avg':>8} {'IS Max':>8} {'OOS Avg':>8} {'OOS Max':>8}")
    print(f"  {'-'*35} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")
    print(f"  {'A: Stoch(14) 1.5% SL1.5':<35} {a_is_avg:>7.1f} {a_is_max:>8} {a_oos_avg:>7.1f} {a_oos_max:>8}")
    print(f"  {'B: RSI(14)+Mom(10) 2% SL1.75':<35} {b_is_avg:>7.1f} {b_is_max:>8} {b_oos_avg:>7.1f} {b_oos_max:>8}")

    # Max simultaneous risk
    print(f"\n  MAX GLEICHZEITIGES RISIKO:")
    print(f"  A: {a_oos_max} Trades x 1.5% = {a_oos_max * 1.5:.1f}% Risiko gleichzeitig (OOS Max)")
    print(f"  B: {b_oos_max} Trades x 2.0% = {b_oos_max * 2.0:.1f}% Risiko gleichzeitig (OOS Max)")

    # Exit breakdown
    print(f"\n  EXIT VERTEILUNG (OOS):")
    print(f"  {'Strategie':<35} {'SL':>5} {'SL%':>6} {'Trail':>6} {'Tr%':>6} {'EOD':>5}")
    print(f"  {'-'*35} {'-'*5} {'-'*6} {'-'*6} {'-'*6} {'-'*5}")
    for label, trades_list in [("A: Stoch(14)", a_oos_t), ("B: RSI+Mom", b_oos_t)]:
        sl = len([t for t in trades_list if t.exit_reason == 'stop_loss'])
        tr = len([t for t in trades_list if t.exit_reason == 'trailing_stop'])
        eod = len([t for t in trades_list if t.exit_reason == 'end_of_data'])
        total = len(trades_list)
        print(f"  {label:<35} {sl:>5} {sl/total*100:>5.1f}% {tr:>6} {tr/total*100:>5.1f}% {eod:>5}")

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    fig.suptitle('Stochastic vs RSI - Alle 28 FX-Paare', fontsize=14, fontweight='bold')

    for ax_idx, (phase, label) in enumerate([('oos', 'OOS (2019-2025)'), ('is', 'IS (2010-2018)')]):
        ax = axes[ax_idx]
        if phase == 'oos':
            a_eq = a_oos_m['equity_df']
            b_eq = b_oos_m['equity_df']
            a_m, b_m = a_oos_m, b_oos_m
        else:
            a_eq = a_is_m['equity_df']
            b_eq = b_is_m['equity_df']
            a_m, b_m = a_is_m, b_is_m

        ax.plot(a_eq['date'], a_eq['equity'], color='#FF9800', linewidth=1.5,
                label=f"A: Stoch (CAGR {a_m['cagr']:.1f}%, DD {a_m['max_drawdown']:.1f}%)")
        ax.plot(b_eq['date'], b_eq['equity'], color='#2196F3', linewidth=1.5,
                label=f"B: RSI+Mom (CAGR {b_m['cagr']:.1f}%, DD {b_m['max_drawdown']:.1f}%)")
        ax.axhline(y=config.INITIAL_CAPITAL, color='gray', linestyle='--', alpha=0.5)
        ax.set_title(label)
        ax.set_ylabel('Kapital ($)')
        ax.legend(loc='upper left', fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, p: f"${x:,.0f}"))
        ax.tick_params(axis='x', rotation=45)

    plt.tight_layout()
    filepath = Path('results') / 'stoch_vs_rsi_full.png'
    filepath.parent.mkdir(exist_ok=True)
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  Equity Curves gespeichert: {filepath}")

    print("\n" + "=" * 120)
    print("  TEST ABGESCHLOSSEN")
    print("=" * 120)


if __name__ == "__main__":
    main()
