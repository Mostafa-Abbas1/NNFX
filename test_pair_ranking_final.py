"""
PAIR RANKING - FINALE STRATEGIE
================================
Teste alle 21 FX-Paare einzeln mit der finalen Strategie.

Strategie: ALMA(50), RSI(14) [55/45], Momentum(10), WAE, 2% Risiko, SL 1.75 ATR
IS: 2010-2018 | OOS: 2019-2025
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np
from typing import Dict, List

from data.loader import load_all_pairs, filter_date_range
from indicators.base import Signal, calculate_atr, calculate_rsi
from indicators.baselines import BASELINES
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

RSI_PERIOD = 14
RSI_LONG_THRESHOLD = 55
RSI_SHORT_THRESHOLD = 45
MOMENTUM_PERIOD = 10
RISK_PCT = 0.02
SL_ATR = 1.75

FX_PAIRS = [
    'AUDCAD', 'AUDCHF', 'AUDJPY', 'AUDNZD', 'AUDUSD',
    'CADCHF', 'CADJPY', 'CHFJPY',
    'EURAUD', 'EURCAD', 'EURCHF', 'EURGBP', 'EURJPY', 'EURNZD', 'EURUSD',
    'GBPAUD', 'GBPCAD', 'GBPCHF', 'GBPJPY', 'GBPNZD', 'GBPUSD',
    'NZDCAD', 'NZDCHF', 'NZDJPY', 'NZDUSD',
    'USDCAD', 'USDCHF', 'USDJPY',
]


def run_single_pair(pair_data: Dict[str, pd.DataFrame],
                     trade_start: str = None, trade_end: str = None) -> tuple:
    """Finale Strategie auf einem einzelnen Paar.
    Indikatoren auf vollen Daten, Trades nur in trade_start..trade_end."""

    cfg = STRATEGY_CONFIG
    partial_close_pct = 0.5
    initial_capital = config.INITIAL_CAPITAL

    baseline = BASELINES['alma'](period=50)
    volume = VOLUME_INDICATORS['wae']()

    prepared_data = {}
    for pair, df in pair_data.items():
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
    trade_start_ts = pd.Timestamp(trade_start) if trade_start else None
    trade_end_ts = pd.Timestamp(trade_end) if trade_end else None
    open_trades: Dict[str, Trade] = {}
    pending_signals: Dict[str, Signal] = {}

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
                        _close_trade(trade, date, trade.current_sl, "stop_loss", RISK_PCT)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue
                    tp_level = trade.entry_price + (trade.atr_at_entry * cfg['partial_tp_atr'])
                    if high >= tp_level:
                        sl_dist = abs(trade.entry_price - trade.initial_sl)
                        profit_dist = tp_level - trade.entry_price
                        r_mult = profit_dist / sl_dist if sl_dist > 0 else 0
                        trade.partial_pnl_percent = (RISK_PCT * r_mult) * partial_close_pct
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL
                        new_trailing_sl = close - (current_atr * cfg['trailing_sl_atr'])
                        if new_trailing_sl > trade.current_sl:
                            trade.current_sl = new_trailing_sl
                else:
                    if high >= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, "stop_loss", RISK_PCT)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue
                    tp_level = trade.entry_price - (trade.atr_at_entry * cfg['partial_tp_atr'])
                    if low <= tp_level:
                        sl_dist = abs(trade.entry_price - trade.initial_sl)
                        profit_dist = trade.entry_price - tp_level
                        r_mult = profit_dist / sl_dist if sl_dist > 0 else 0
                        trade.partial_pnl_percent = (RISK_PCT * r_mult) * partial_close_pct
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL
                        new_trailing_sl = close + (current_atr * cfg['trailing_sl_atr'])
                        if new_trailing_sl < trade.current_sl:
                            trade.current_sl = new_trailing_sl

            elif trade.state == TradeState.PARTIAL:
                if trade.direction == Signal.LONG:
                    if low <= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, "trailing_stop", RISK_PCT, partial_close_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue
                    new_trailing_sl = close - (current_atr * cfg['trailing_sl_atr'])
                    if new_trailing_sl > trade.current_sl:
                        trade.current_sl = new_trailing_sl
                else:
                    if high >= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, "trailing_stop", RISK_PCT, partial_close_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue
                    new_trailing_sl = close + (current_atr * cfg['trailing_sl_atr'])
                    if new_trailing_sl < trade.current_sl:
                        trade.current_sl = new_trailing_sl

        # --- ENTRY: ALMA Cross setzt Richtung, dann warten auf Confirmations ---
        for pair, df in prepared_data.items():
            if pair in open_trades:
                if pair in pending_signals:
                    del pending_signals[pair]
                continue
            if date not in df.index:
                continue
            idx = df.index.get_loc(date)

            # ALMA cross auch VOR der Trade-Periode tracken (Warmup)
            baseline_signal = baseline.get_signal(df, idx)
            if baseline_signal != Signal.NEUTRAL:
                pending_signals[pair] = baseline_signal

            if pair not in pending_signals:
                continue

            direction = pending_signals[pair]

            # Preis noch auf richtiger Seite?
            trend = baseline.get_trend(df, idx)
            if trend != direction:
                del pending_signals[pair]
                continue

            # Nur in der Trade-Periode tatsaechlich Trades oeffnen
            if trade_start_ts and date < trade_start_ts:
                continue
            if trade_end_ts and date > trade_end_ts:
                continue

            if date.dayofweek == 4:
                continue

            rsi_val = df['rsi'].iloc[idx]
            if pd.isna(rsi_val):
                continue
            if direction == Signal.LONG and rsi_val <= RSI_LONG_THRESHOLD:
                continue
            if direction == Signal.SHORT and rsi_val >= RSI_SHORT_THRESHOLD:
                continue

            mom_val = df['momentum'].iloc[idx]
            if pd.isna(mom_val):
                continue
            if direction == Signal.LONG and mom_val <= 0:
                continue
            if direction == Signal.SHORT and mom_val >= 0:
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

            if direction == Signal.LONG:
                sl = close_price - (atr * SL_ATR)
            else:
                sl = close_price + (atr * SL_ATR)

            open_trades[pair] = Trade(
                pair=pair,
                entry_date=date,
                entry_price=close_price,
                direction=direction,
                initial_sl=sl,
                atr_at_entry=atr
            )
            del pending_signals[pair]

        equity_curve.append({'date': date, 'equity': capital})

    for pair, trade in open_trades.items():
        df = prepared_data[pair]
        final_price = df['close'].iloc[-1]
        final_date = df.index[-1]
        if trade.state == TradeState.OPEN:
            _close_trade(trade, final_date, final_price, "end_of_data", RISK_PCT)
        else:
            _close_remaining(trade, final_date, final_price, "end_of_data", RISK_PCT, partial_close_pct)
        capital += capital * trade.total_pnl_percent
        trades.append(trade)

    return trades, equity_curve, capital


def main():
    print("=" * 130)
    print("  PAIR RANKING - FINALE STRATEGIE")
    print("=" * 130)
    print(f"  ALMA(50) + RSI(14) [55/45] + Momentum(10) + WAE | 2% Risiko | SL 1.75 ATR | TP 2.0 ATR | Trail 2.0 ATR")
    print(f"  IS: {IS_START} bis {IS_END}  |  OOS: {OOS_START} bis {OOS_END}")
    print("=" * 130)

    # Load data
    print("\n[1] Lade Daten...")
    all_data = load_all_pairs('data')
    fx_pairs = {k: v for k, v in all_data.items() if k in FX_PAIRS}
    print(f"  {len(fx_pairs)} FX-Paare geladen")

    # Test each pair individually
    pair_results = {}
    step = 2
    for pair in sorted(fx_pairs.keys()):
        df = fx_pairs[pair]

        if len(df) < 100:
            print(f"  [{step}] {pair} - zu wenig Daten, uebersprungen")
            step += 1
            continue

        # IS - volle Daten, Trades nur in IS-Periode
        is_t, is_e, is_c = run_single_pair({pair: df}, trade_start=IS_START, trade_end=IS_END)
        is_m = calc_metrics(is_t, is_e, is_c)

        # OOS - volle Daten, Trades nur in OOS-Periode
        oos_t, oos_e, oos_c = run_single_pair({pair: df}, trade_start=OOS_START, trade_end=OOS_END)
        oos_m = calc_metrics(oos_t, oos_e, oos_c)

        pair_results[pair] = {'is': is_m, 'oos': oos_m}
        print(f"  [{step}] {pair:>7}: IS {len(is_t):>3}T PF {is_m['profit_factor']:>5.2f} | OOS {len(oos_t):>3}T PF {oos_m['profit_factor']:>5.2f}")
        step += 1

    # ================================================================
    # COMPLETE TABLE
    # ================================================================
    robust_pairs = ['NZDJPY', 'AUDNZD', 'NZDCAD', 'NZDUSD', 'AUDJPY',
                    'USDCHF', 'CADJPY', 'AUDUSD', 'GBPCHF']

    print("\n" + "=" * 130)
    print("  ALLE PAARE - IS UND OOS ERGEBNISSE")
    print("=" * 130)
    print(f"\n  {'Pair':<9} {'|':>1} {'IS Tr':>6} {'IS CAGR':>8} {'IS DD':>8} {'IS PF':>7} {'IS WR':>7} {'|':>1} {'OOS Tr':>7} {'OOS CAGR':>9} {'OOS DD':>8} {'OOS PF':>7} {'OOS WR':>7} {'|':>1} {'Stab':>6} {'Status':>10}")
    print(f"  {'-'*9} {'-':>1} {'-'*6} {'-'*8} {'-'*8} {'-'*7} {'-'*7} {'-':>1} {'-'*7} {'-'*9} {'-'*8} {'-'*7} {'-'*7} {'-':>1} {'-'*6} {'-'*10}")

    pair_summary = []
    for pair in sorted(pair_results.keys()):
        is_m = pair_results[pair]['is']
        oos_m = pair_results[pair]['oos']

        is_pf = is_m['profit_factor']
        oos_pf = oos_m['profit_factor']
        is_profitable = is_pf > 1.0
        oos_profitable = oos_pf > 1.0

        # Stability
        if is_m['cagr'] != 0:
            stab = oos_m['cagr'] / is_m['cagr']
        else:
            stab = 0

        if is_profitable and oos_profitable:
            status = "ROBUST"
        elif is_profitable:
            status = "nur IS"
        elif oos_profitable:
            status = "nur OOS"
        else:
            status = "SCHLECHT"

        is_robust = pair in robust_pairs
        marker = " *" if is_robust else ""

        pair_summary.append((pair, is_m, oos_m, stab, status, is_robust))

        print(f"  {pair:<9} | {is_m['total_trades']:>5} {is_m['cagr']:>7.1f}% {is_m['max_drawdown']:>7.1f}% {is_pf:>6.2f} {is_m['win_rate']:>6.1f}% | {oos_m['total_trades']:>6} {oos_m['cagr']:>8.1f}% {oos_m['max_drawdown']:>7.1f}% {oos_pf:>6.2f} {oos_m['win_rate']:>6.1f}% | {stab:>5.2f}x {status:>10}{marker}")

    # ================================================================
    # SUMMARY BY STATUS
    # ================================================================
    print(f"\n  ZUSAMMENFASSUNG:")
    robust = [p for p in pair_summary if p[4] == "ROBUST"]
    nur_is = [p for p in pair_summary if p[4] == "nur IS"]
    nur_oos = [p for p in pair_summary if p[4] == "nur OOS"]
    schlecht = [p for p in pair_summary if p[4] == "SCHLECHT"]

    print(f"  ROBUST (IS+OOS profitabel): {len(robust)} Paare -> {', '.join(p[0] for p in robust)}")
    print(f"  nur IS profitabel:          {len(nur_is)} Paare -> {', '.join(p[0] for p in nur_is)}")
    print(f"  nur OOS profitabel:         {len(nur_oos)} Paare -> {', '.join(p[0] for p in nur_oos)}")
    print(f"  SCHLECHT (beide negativ):   {len(schlecht)} Paare -> {', '.join(p[0] for p in schlecht)}")

    # Sorted by OOS PF
    print(f"\n  RANKING NACH OOS PROFIT FACTOR:")
    print(f"  {'Rang':<6} {'Pair':<9} {'OOS PF':>7} {'OOS CAGR':>9} {'OOS DD':>8} {'IS PF':>7} {'IS CAGR':>8} {'Status':>10}")
    print(f"  {'-'*6} {'-'*9} {'-'*7} {'-'*9} {'-'*8} {'-'*7} {'-'*8} {'-'*10}")

    sorted_pairs = sorted(pair_summary, key=lambda x: x[2]['profit_factor'], reverse=True)
    for i, (pair, is_m, oos_m, stab, status, is_robust) in enumerate(sorted_pairs, 1):
        marker = " *" if is_robust else ""
        print(f"  #{i:<5} {pair:<9} {oos_m['profit_factor']:>6.2f} {oos_m['cagr']:>8.1f}% {oos_m['max_drawdown']:>7.1f}% {is_m['profit_factor']:>6.2f} {is_m['cagr']:>7.1f}% {status:>10}{marker}")

    print(f"\n  * = aktuell in den 9 robusten Paaren")

    print("\n" + "=" * 130)
    print("  TEST ABGESCHLOSSEN")
    print("=" * 130)


if __name__ == "__main__":
    main()
