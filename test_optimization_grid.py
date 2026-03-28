"""
NNFX STRATEGIE-OPTIMIERUNG - GRID TEST
========================================
Systematischer Test von C2-Indikatoren, Exit-Indikatoren und Risk-Parametern.

Basis: ALMA(50) + RSI(14)[55/45] + Momentum(10) + WAE
14 Robuste Paare, IS: 2010-2018 | OOS: 2019-2025

Phase 1: C2-Indikator finden
Phase 2: Exit-Indikator finden (mit bestem C2)
Phase 3: Risk-Parameter optimieren (mit bestem C2 + Exit)
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from datetime import datetime

from data.loader import load_all_pairs, filter_date_range
from indicators.base import Signal, calculate_atr, calculate_rsi
from indicators.baselines import BASELINES
from indicators.confirmations import CONFIRMATIONS
from indicators.volume import VOLUME_INDICATORS
from indicators.exits import EXIT_INDICATORS
from current_strategy_summary import Trade, TradeState, _close_trade, _close_remaining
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

ROBUST_14_PAIRS = sorted(['NZDJPY', 'AUDNZD', 'NZDCAD', 'GBPJPY', 'EURCHF',
                           'GBPUSD', 'AUDCAD', 'CADJPY', 'CHFJPY', 'GBPNZD',
                           'AUDUSD', 'EURGBP', 'EURNZD', 'USDJPY'])


def run_strategy_configurable(pairs_data: Dict[str, pd.DataFrame],
                               trade_start: str = None, trade_end: str = None,
                               c2_indicator=None,
                               exit_indicator=None,
                               sl_atr: float = 1.75,
                               tp_atr: float = 2.0,
                               trail_atr: float = 2.0,
                               risk_pct: float = 0.02,
                               max_distance_atr: float = 2.5,
                               skip_friday: bool = True) -> tuple:
    """Konfigurierbarer Backtest mit optionalem C2 und Exit-Indikator."""

    partial_close_pct = 0.5
    initial_capital = config.INITIAL_CAPITAL

    baseline = BASELINES['alma'](period=50)
    volume = VOLUME_INDICATORS['wae']()

    prepared_data = {}
    for pair, df in pairs_data.items():
        df = df.copy()
        df['atr'] = calculate_atr(df, config.ATR_PERIOD)
        df = baseline.calculate(df)
        df = volume.calculate(df)
        df['rsi'] = calculate_rsi(df['close'], RSI_PERIOD)
        df['momentum'] = df['close'] - df['close'].shift(MOMENTUM_PERIOD)

        if c2_indicator is not None:
            df = c2_indicator.calculate(df)
        if exit_indicator is not None:
            df = exit_indicator.calculate(df)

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
        # --- TRADE MANAGEMENT ---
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

            # --- EXIT INDICATOR CHECK (vor SL/TP) ---
            if exit_indicator is not None:
                if exit_indicator.should_exit(df, idx, trade.direction):
                    if trade.state == TradeState.OPEN:
                        _close_trade(trade, date, close, "exit_signal", risk_pct)
                    else:
                        _close_remaining(trade, date, close, "exit_signal", risk_pct, partial_close_pct)
                    capital += capital * trade.total_pnl_percent
                    trades.append(trade)
                    del open_trades[pair]
                    continue

            if trade.state == TradeState.OPEN:
                if trade.direction == Signal.LONG:
                    if low <= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, "stop_loss", risk_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue
                    tp_level = trade.entry_price + (trade.atr_at_entry * tp_atr)
                    if high >= tp_level:
                        sl_dist = abs(trade.entry_price - trade.initial_sl)
                        profit_dist = tp_level - trade.entry_price
                        r_mult = profit_dist / sl_dist if sl_dist > 0 else 0
                        trade.partial_pnl_percent = (risk_pct * r_mult) * partial_close_pct
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL
                        new_trailing_sl = close - (current_atr * trail_atr)
                        if new_trailing_sl > trade.current_sl:
                            trade.current_sl = new_trailing_sl
                else:
                    if high >= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, "stop_loss", risk_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue
                    tp_level = trade.entry_price - (trade.atr_at_entry * tp_atr)
                    if low <= tp_level:
                        sl_dist = abs(trade.entry_price - trade.initial_sl)
                        profit_dist = trade.entry_price - tp_level
                        r_mult = profit_dist / sl_dist if sl_dist > 0 else 0
                        trade.partial_pnl_percent = (risk_pct * r_mult) * partial_close_pct
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL
                        new_trailing_sl = close + (current_atr * trail_atr)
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
                    new_trailing_sl = close - (current_atr * trail_atr)
                    if new_trailing_sl > trade.current_sl:
                        trade.current_sl = new_trailing_sl
                else:
                    if high >= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, "trailing_stop", risk_pct, partial_close_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue
                    new_trailing_sl = close + (current_atr * trail_atr)
                    if new_trailing_sl < trade.current_sl:
                        trade.current_sl = new_trailing_sl

        # --- ENTRY LOGIC ---
        for pair, df in prepared_data.items():
            if pair in open_trades:
                if pair in pending_signals:
                    del pending_signals[pair]
                continue
            if date not in df.index:
                continue
            idx = df.index.get_loc(date)

            # ALMA cross (auch vor Trade-Periode tracken)
            baseline_signal = baseline.get_signal(df, idx)
            if baseline_signal != Signal.NEUTRAL:
                pending_signals[pair] = baseline_signal

            if pair not in pending_signals:
                continue

            direction = pending_signals[pair]

            # Preis auf richtiger Seite von ALMA?
            trend = baseline.get_trend(df, idx)
            if trend != direction:
                del pending_signals[pair]
                continue

            # Nur in Trade-Periode Trades oeffnen
            if trade_start_ts and date < trade_start_ts:
                continue
            if trade_end_ts and date > trade_end_ts:
                continue

            # Freitag skip
            if skip_friday and date.dayofweek == 4:
                continue

            # C1: RSI Check
            rsi_val = df['rsi'].iloc[idx]
            if pd.isna(rsi_val):
                continue
            if direction == Signal.LONG and rsi_val <= RSI_LONG_THRESHOLD:
                continue
            if direction == Signal.SHORT and rsi_val >= RSI_SHORT_THRESHOLD:
                continue

            # C1: Momentum Check
            mom_val = df['momentum'].iloc[idx]
            if pd.isna(mom_val):
                continue
            if direction == Signal.LONG and mom_val <= 0:
                continue
            if direction == Signal.SHORT and mom_val >= 0:
                continue

            # C2 Check (NEU)
            if c2_indicator is not None:
                c2_signal = c2_indicator.get_signal(df, idx)
                if c2_signal != direction:
                    continue

            # Volume Check
            if not volume.has_volume(df, idx):
                continue

            # Baseline Distance Check
            close_price = df['close'].iloc[idx]
            atr = df['atr'].iloc[idx]
            if pd.isna(atr) or atr <= 0:
                continue

            baseline_value = baseline.get_baseline_value(df, idx)
            if pd.isna(baseline_value):
                continue
            distance_atr = abs(close_price - baseline_value) / atr
            if distance_atr > max_distance_atr:
                continue

            # ENTRY
            if direction == Signal.LONG:
                sl = close_price - (atr * sl_atr)
            else:
                sl = close_price + (atr * sl_atr)

            trade = Trade(
                pair=pair, entry_date=date, entry_price=close_price,
                direction=direction, initial_sl=sl, atr_at_entry=atr
            )
            open_trades[pair] = trade
            del pending_signals[pair]

        equity_curve.append({'date': date, 'equity': capital})

    # Close remaining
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

    return trades, equity_curve, capital


def run_is_oos(pairs_data, c2_indicator=None, exit_indicator=None,
               sl_atr=1.75, tp_atr=2.0, trail_atr=2.0, risk_pct=0.02,
               max_distance_atr=2.5, skip_friday=True):
    """Fuehre IS und OOS Backtest durch und gib Metriken zurueck."""

    is_trades, is_eq, is_cap = run_strategy_configurable(
        pairs_data, IS_START, IS_END,
        c2_indicator=c2_indicator, exit_indicator=exit_indicator,
        sl_atr=sl_atr, tp_atr=tp_atr, trail_atr=trail_atr,
        risk_pct=risk_pct, max_distance_atr=max_distance_atr,
        skip_friday=skip_friday
    )
    oos_trades, oos_eq, oos_cap = run_strategy_configurable(
        pairs_data, OOS_START, OOS_END,
        c2_indicator=c2_indicator, exit_indicator=exit_indicator,
        sl_atr=sl_atr, tp_atr=tp_atr, trail_atr=trail_atr,
        risk_pct=risk_pct, max_distance_atr=max_distance_atr,
        skip_friday=skip_friday
    )

    is_m = calc_metrics(is_trades, is_eq, is_cap)
    oos_m = calc_metrics(oos_trades, oos_eq, oos_cap)

    return is_m, oos_m


def weighted_score(oos_m, is_m):
    """Gewichteter Score: 40% OOS CAGR, 25% Stabilitaet, 20% DD, 15% PF."""
    oos_cagr = oos_m['cagr']
    is_cagr = is_m['cagr']
    stability = oos_cagr / is_cagr if is_cagr > 0 else 0
    stability = min(stability, 2.0)  # Cap bei 2x

    oos_dd = oos_m['max_drawdown']  # negativ
    dd_score = max(0, 100 + oos_dd)  # 0-100, hoeher = weniger DD

    oos_pf = min(oos_m['profit_factor'], 3.0)  # Cap bei 3

    score = (0.40 * oos_cagr +
             0.25 * stability * 10 +
             0.20 * dd_score * 0.1 +
             0.15 * oos_pf * 5)
    return score


def phase1_c2_grid(pairs_data):
    """Phase 1: Teste alle C2-Indikatoren."""

    print("\n" + "=" * 110)
    print("  PHASE 1: C2-INDIKATOR GRID TEST")
    print("=" * 110)

    # Baseline (kein C2)
    c2_candidates = [
        ("Kein C2", None),
        ("CCI(20)", CONFIRMATIONS['cci'](period=20)),
        ("MACD(12,26,9)", CONFIRMATIONS['macd']()),
        ("Stochastic(14,3)", CONFIRMATIONS['stochastic']()),
        ("AO(5,34)", CONFIRMATIONS['ao']()),
        ("ADX(14,25)", CONFIRMATIONS['adx'](period=14, threshold=25)),
        ("Fisher(10)", CONFIRMATIONS['fisher'](period=10)),
    ]

    results = []
    for name, c2 in c2_candidates:
        print(f"\n  Teste C2: {name} ...", end=" ", flush=True)
        is_m, oos_m = run_is_oos(pairs_data, c2_indicator=c2)
        score = weighted_score(oos_m, is_m)

        results.append({
            'name': name,
            'c2': c2,
            'is_trades': is_m['total_trades'],
            'is_wr': is_m['win_rate'],
            'is_pf': is_m['profit_factor'],
            'is_cagr': is_m['cagr'],
            'is_dd': is_m['max_drawdown'],
            'oos_trades': oos_m['total_trades'],
            'oos_wr': oos_m['win_rate'],
            'oos_pf': oos_m['profit_factor'],
            'oos_cagr': oos_m['cagr'],
            'oos_dd': oos_m['max_drawdown'],
            'score': score,
        })
        print(f"IS: {is_m['cagr']:.1f}% CAGR, OOS: {oos_m['cagr']:.1f}% CAGR, Score: {score:.1f}")

    # Sortiere nach Score
    results.sort(key=lambda x: x['score'], reverse=True)

    print("\n" + "-" * 110)
    print(f"  {'C2':<18} | {'IS Tr':>5} {'IS WR':>6} {'IS PF':>6} {'IS CAGR':>8} {'IS DD':>7} | "
          f"{'OOS Tr':>6} {'OOS WR':>7} {'OOS PF':>7} {'OOS CAGR':>9} {'OOS DD':>7} | {'Score':>6}")
    print(f"  {'-'*18} | {'-'*5} {'-'*6} {'-'*6} {'-'*8} {'-'*7} | "
          f"{'-'*6} {'-'*7} {'-'*7} {'-'*9} {'-'*7} | {'-'*6}")

    for r in results:
        print(f"  {r['name']:<18} | {r['is_trades']:>5} {r['is_wr']:>5.1f}% {r['is_pf']:>6.2f} "
              f"{r['is_cagr']:>7.1f}% {r['is_dd']:>6.1f}% | {r['oos_trades']:>6} {r['oos_wr']:>6.1f}% "
              f"{r['oos_pf']:>7.2f} {r['oos_cagr']:>8.1f}% {r['oos_dd']:>6.1f}% | {r['score']:>6.1f}")

    best = results[0]
    print(f"\n  BESTER C2: {best['name']} (Score: {best['score']:.1f})")
    return best


def phase2_exit_grid(pairs_data, best_c2_indicator):
    """Phase 2: Teste alle Exit-Indikatoren mit bestem C2."""

    print("\n" + "=" * 110)
    print(f"  PHASE 2: EXIT-INDIKATOR GRID TEST (mit C2: {best_c2_indicator})")
    print("=" * 110)

    exit_candidates = [
        ("Kein Exit", None),
        ("Rex(14,14)", EXIT_INDICATORS['rex'](period=14, signal_period=14)),
        ("ASH(9,2)", EXIT_INDICATORS['ash'](period=9, smooth=2)),
        ("SSL(10)", EXIT_INDICATORS['ssl'](period=10)),
        ("HalfTrend(2,2)", EXIT_INDICATORS['halftrend'](amplitude=2, channel_deviation=2.0)),
    ]

    results = []
    for name, exit_ind in exit_candidates:
        print(f"\n  Teste Exit: {name} ...", end=" ", flush=True)
        is_m, oos_m = run_is_oos(pairs_data, c2_indicator=best_c2_indicator,
                                  exit_indicator=exit_ind)
        score = weighted_score(oos_m, is_m)

        results.append({
            'name': name,
            'exit': exit_ind,
            'is_trades': is_m['total_trades'],
            'is_wr': is_m['win_rate'],
            'is_pf': is_m['profit_factor'],
            'is_cagr': is_m['cagr'],
            'is_dd': is_m['max_drawdown'],
            'oos_trades': oos_m['total_trades'],
            'oos_wr': oos_m['win_rate'],
            'oos_pf': oos_m['profit_factor'],
            'oos_cagr': oos_m['cagr'],
            'oos_dd': oos_m['max_drawdown'],
            'score': score,
        })
        print(f"IS: {is_m['cagr']:.1f}% CAGR, OOS: {oos_m['cagr']:.1f}% CAGR, Score: {score:.1f}")

    results.sort(key=lambda x: x['score'], reverse=True)

    print("\n" + "-" * 110)
    print(f"  {'Exit':<18} | {'IS Tr':>5} {'IS WR':>6} {'IS PF':>6} {'IS CAGR':>8} {'IS DD':>7} | "
          f"{'OOS Tr':>6} {'OOS WR':>7} {'OOS PF':>7} {'OOS CAGR':>9} {'OOS DD':>7} | {'Score':>6}")
    print(f"  {'-'*18} | {'-'*5} {'-'*6} {'-'*6} {'-'*8} {'-'*7} | "
          f"{'-'*6} {'-'*7} {'-'*7} {'-'*9} {'-'*7} | {'-'*6}")

    for r in results:
        print(f"  {r['name']:<18} | {r['is_trades']:>5} {r['is_wr']:>5.1f}% {r['is_pf']:>6.2f} "
              f"{r['is_cagr']:>7.1f}% {r['is_dd']:>6.1f}% | {r['oos_trades']:>6} {r['oos_wr']:>6.1f}% "
              f"{r['oos_pf']:>7.2f} {r['oos_cagr']:>8.1f}% {r['oos_dd']:>6.1f}% | {r['score']:>6.1f}")

    best = results[0]
    print(f"\n  BESTER EXIT: {best['name']} (Score: {best['score']:.1f})")
    return best


def phase3_risk_grid(pairs_data, best_c2_indicator, best_exit_indicator):
    """Phase 3: Optimiere Risk-Parameter."""

    print("\n" + "=" * 110)
    print(f"  PHASE 3: RISK-PARAMETER OPTIMIERUNG")
    print("=" * 110)

    sl_values = [1.0, 1.25, 1.5, 1.75, 2.0, 2.5]
    tp_values = [1.0, 1.5, 2.0, 2.5, 3.0]
    trail_values = [1.5, 2.0, 2.5, 3.0]
    risk_values = [0.015, 0.02, 0.025, 0.03]

    total_combos = len(sl_values) * len(tp_values) * len(trail_values) * len(risk_values)
    print(f"  {total_combos} Kombinationen zu testen...")

    results = []
    count = 0

    for sl in sl_values:
        for tp in tp_values:
            for trail in trail_values:
                for risk in risk_values:
                    count += 1
                    if count % 20 == 0:
                        print(f"  {count}/{total_combos} ...", flush=True)

                    is_m, oos_m = run_is_oos(
                        pairs_data,
                        c2_indicator=best_c2_indicator,
                        exit_indicator=best_exit_indicator,
                        sl_atr=sl, tp_atr=tp, trail_atr=trail, risk_pct=risk
                    )
                    score = weighted_score(oos_m, is_m)

                    results.append({
                        'sl': sl, 'tp': tp, 'trail': trail, 'risk': risk,
                        'is_trades': is_m['total_trades'],
                        'is_wr': is_m['win_rate'],
                        'is_pf': is_m['profit_factor'],
                        'is_cagr': is_m['cagr'],
                        'is_dd': is_m['max_drawdown'],
                        'oos_trades': oos_m['total_trades'],
                        'oos_wr': oos_m['win_rate'],
                        'oos_pf': oos_m['profit_factor'],
                        'oos_cagr': oos_m['cagr'],
                        'oos_dd': oos_m['max_drawdown'],
                        'score': score,
                    })

    results.sort(key=lambda x: x['score'], reverse=True)

    # Top 20
    print("\n" + "-" * 130)
    print(f"  {'SL':>4} {'TP':>4} {'Trail':>5} {'Risk':>5} | "
          f"{'IS Tr':>5} {'IS WR':>6} {'IS PF':>6} {'IS CAGR':>8} {'IS DD':>7} | "
          f"{'OOS Tr':>6} {'OOS WR':>7} {'OOS PF':>7} {'OOS CAGR':>9} {'OOS DD':>7} | {'Score':>6}")
    print(f"  {'-'*4} {'-'*4} {'-'*5} {'-'*5} | "
          f"{'-'*5} {'-'*6} {'-'*6} {'-'*8} {'-'*7} | "
          f"{'-'*6} {'-'*7} {'-'*7} {'-'*9} {'-'*7} | {'-'*6}")

    for r in results[:20]:
        print(f"  {r['sl']:>4.2f} {r['tp']:>4.1f} {r['trail']:>5.1f} {r['risk']*100:>4.1f}% | "
              f"{r['is_trades']:>5} {r['is_wr']:>5.1f}% {r['is_pf']:>6.2f} "
              f"{r['is_cagr']:>7.1f}% {r['is_dd']:>6.1f}% | {r['oos_trades']:>6} {r['oos_wr']:>6.1f}% "
              f"{r['oos_pf']:>7.2f} {r['oos_cagr']:>8.1f}% {r['oos_dd']:>6.1f}% | {r['score']:>6.1f}")

    best = results[0]
    print(f"\n  BESTE PARAMETER: SL={best['sl']:.2f} TP={best['tp']:.1f} "
          f"Trail={best['trail']:.1f} Risk={best['risk']*100:.1f}%")
    return best


def print_per_pair_results(pairs_data, c2_indicator, exit_indicator,
                            sl_atr, tp_atr, trail_atr, risk_pct):
    """Zeige finale Ergebnisse pro Paar."""

    print("\n" + "=" * 110)
    print("  FINALE ERGEBNISSE - PRO PAAR")
    print("=" * 110)

    print(f"\n  {'Pair':<10} | {'IS Tr':>5} {'IS WR':>6} {'IS PF':>6} {'IS CAGR':>8} {'IS DD':>7} | "
          f"{'OOS Tr':>6} {'OOS WR':>7} {'OOS PF':>7} {'OOS CAGR':>9} {'OOS DD':>7}")
    print(f"  {'-'*10} | {'-'*5} {'-'*6} {'-'*6} {'-'*8} {'-'*7} | "
          f"{'-'*6} {'-'*7} {'-'*7} {'-'*9} {'-'*7}")

    total_is_trades = 0
    total_oos_trades = 0

    for pair in ROBUST_14_PAIRS:
        pair_data = {pair: pairs_data[pair]}

        is_t, is_eq, is_cap = run_strategy_configurable(
            pair_data, IS_START, IS_END,
            c2_indicator=c2_indicator, exit_indicator=exit_indicator,
            sl_atr=sl_atr, tp_atr=tp_atr, trail_atr=trail_atr, risk_pct=risk_pct
        )
        oos_t, oos_eq, oos_cap = run_strategy_configurable(
            pair_data, OOS_START, OOS_END,
            c2_indicator=c2_indicator, exit_indicator=exit_indicator,
            sl_atr=sl_atr, tp_atr=tp_atr, trail_atr=trail_atr, risk_pct=risk_pct
        )

        is_m = calc_metrics(is_t, is_eq, is_cap)
        oos_m = calc_metrics(oos_t, oos_eq, oos_cap)

        total_is_trades += is_m['total_trades']
        total_oos_trades += oos_m['total_trades']

        print(f"  {pair:<10} | {is_m['total_trades']:>5} {is_m['win_rate']:>5.1f}% {is_m['profit_factor']:>6.2f} "
              f"{is_m['cagr']:>7.1f}% {is_m['max_drawdown']:>6.1f}% | "
              f"{oos_m['total_trades']:>6} {oos_m['win_rate']:>6.1f}% {oos_m['profit_factor']:>7.2f} "
              f"{oos_m['cagr']:>8.1f}% {oos_m['max_drawdown']:>6.1f}%")

    print(f"\n  Total IS Trades:  {total_is_trades}")
    print(f"  Total OOS Trades: {total_oos_trades}")


def main():
    print("=" * 110)
    print("  NNFX STRATEGIE-OPTIMIERUNG")
    print(f"  Basis: ALMA(50) + RSI(14)[55/45] + Momentum(10) + WAE")
    print(f"  14 Paare | IS: 2010-2018 | OOS: 2019-2025")
    print(f"  Gestartet: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("=" * 110)

    # Lade Daten
    print("\n  Lade Daten...")
    all_pairs = load_all_pairs('data')
    pairs_data = {}
    for pair in ROBUST_14_PAIRS:
        if pair in all_pairs:
            pairs_data[pair] = all_pairs[pair]
    print(f"  {len(pairs_data)} Paare geladen: {', '.join(sorted(pairs_data.keys()))}")

    # Phase 1: C2
    best_c2 = phase1_c2_grid(pairs_data)

    # Phase 2: Exit (mit bestem C2)
    best_exit = phase2_exit_grid(pairs_data, best_c2['c2'])

    # Phase 3: Risk (mit bestem C2 + Exit)
    best_risk = phase3_risk_grid(pairs_data, best_c2['c2'], best_exit['exit'])

    # Finale Zusammenfassung
    print("\n" + "=" * 110)
    print("  OPTIMIERTE STRATEGIE")
    print("=" * 110)
    print(f"  Baseline:  ALMA(50)")
    print(f"  C1:        RSI(14) [55/45] + Momentum(10)")
    print(f"  C2:        {best_c2['name']}")
    print(f"  Volume:    WAE")
    print(f"  Exit:      {best_exit['name']}")
    print(f"  SL:        {best_risk['sl']:.2f} ATR")
    print(f"  TP:        {best_risk['tp']:.1f} ATR (50% Partial)")
    print(f"  Trail:     {best_risk['trail']:.1f} ATR")
    print(f"  Risk:      {best_risk['risk']*100:.1f}%")
    print(f"\n  OOS CAGR:  {best_risk['oos_cagr']:.1f}%")
    print(f"  OOS DD:    {best_risk['oos_dd']:.1f}%")
    print(f"  OOS PF:    {best_risk['oos_pf']:.2f}")
    print(f"  OOS WR:    {best_risk['oos_wr']:.1f}%")

    # Pro-Paar Ergebnisse mit finaler Konfiguration
    # Indikatoren muessen neu erstellt werden fuer saubere Berechnung
    final_c2 = best_c2['c2']
    final_exit = best_exit['exit']
    if final_c2 is not None:
        # Neu erstellen fuer frische Berechnung
        final_c2 = type(final_c2)(**final_c2.params)
    if final_exit is not None:
        final_exit = type(final_exit)(**final_exit.params)

    print_per_pair_results(pairs_data, final_c2, final_exit,
                           best_risk['sl'], best_risk['tp'],
                           best_risk['trail'], best_risk['risk'])

    print(f"\n  Fertig: {datetime.now().strftime('%Y-%m-%d %H:%M')}")


if __name__ == "__main__":
    main()
