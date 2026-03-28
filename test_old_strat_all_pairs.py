"""
ALTE STRATEGIE - ALLE 28 PAARE IS/OOS TEST
============================================
ALMA(50) + Stochastic Crossover(K:14, D:3) + WAE
Same-bar Entry (alle Bedingungen am ALMA Cross-Tag)
SL: 1.5 ATR | TP: 2.0 ATR (50%) | Trail: 2.0 ATR | Risk: 1.5%
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np
from typing import Dict, List
from datetime import datetime

from data.loader import load_all_pairs, filter_date_range
from indicators.base import Signal, calculate_atr
from indicators.baselines import BASELINES
from indicators.confirmations import CONFIRMATIONS
from indicators.volume import VOLUME_INDICATORS
from current_strategy_summary import Trade, TradeState, _close_trade, _close_remaining
from test_rsi_confirmation import calc_metrics
import config

IS_START = '2010-01-01'
IS_END = '2018-12-31'
OOS_START = '2019-01-01'
OOS_END = '2025-12-31'

# Alte Strategie Parameter
RISK_PCT = 0.015  # 1.5%
SL_ATR = 1.5
TP_ATR = 2.0
TRAIL_ATR = 2.0
MAX_DIST = 2.5

ALL_28_PAIRS = sorted([
    "EURUSD", "GBPUSD", "AUDUSD", "NZDUSD", "USDCAD", "USDCHF", "USDJPY",
    "EURGBP", "EURAUD", "EURNZD", "EURCAD", "EURCHF", "EURJPY",
    "GBPAUD", "GBPNZD", "GBPCAD", "GBPCHF", "GBPJPY",
    "AUDNZD", "AUDCAD", "AUDCHF", "AUDJPY",
    "NZDCAD", "NZDCHF", "NZDJPY",
    "CADCHF", "CADJPY", "CHFJPY",
])


def run_old_strategy(pairs_data, trade_start, trade_end):
    """Alte Strategie: Same-bar Entry (alle Bedingungen am ALMA Cross-Tag).
    Daten werden erst auf Periode gefiltert, dann Indikatoren berechnet."""

    partial_pct = 0.5
    capital = config.INITIAL_CAPITAL

    baseline = BASELINES['alma'](period=50)
    c1 = CONFIRMATIONS['stochastic'](k_period=14, d_period=3, smooth=3)
    volume = VOLUME_INDICATORS['wae']()

    # Daten auf Periode filtern, dann Indikatoren berechnen (wie original)
    prepared = {}
    for pair, df in pairs_data.items():
        df = filter_date_range(df, trade_start, trade_end)
        df = df.copy()
        df['atr'] = calculate_atr(df, config.ATR_PERIOD)
        df = baseline.calculate(df)
        df = c1.calculate(df)
        df = volume.calculate(df)
        prepared[pair] = df

    trades = []
    eq = []
    open_t = {}

    all_dates = sorted(set().union(*[set(df.index.tolist()) for df in prepared.values()]))

    for date in all_dates:
        # Trade Management
        for pair in list(open_t.keys()):
            if pair not in prepared:
                continue
            df = prepared[pair]
            if date not in df.index:
                continue
            idx = df.index.get_loc(date)
            trade = open_t[pair]
            high = df['high'].iloc[idx]
            low = df['low'].iloc[idx]
            close = df['close'].iloc[idx]
            cur_atr = df['atr'].iloc[idx] if not pd.isna(df['atr'].iloc[idx]) else trade.atr_at_entry

            if trade.state == TradeState.OPEN:
                if trade.direction == Signal.LONG:
                    if low <= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, 'stop_loss', RISK_PCT)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue
                    tp = trade.entry_price + trade.atr_at_entry * TP_ATR
                    if high >= tp:
                        sl_d = abs(trade.entry_price - trade.initial_sl)
                        r = (tp - trade.entry_price) / sl_d if sl_d > 0 else 0
                        trade.partial_pnl_percent = RISK_PCT * r * partial_pct
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL
                        ns = close - cur_atr * TRAIL_ATR
                        if ns > trade.current_sl:
                            trade.current_sl = ns
                else:
                    if high >= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, 'stop_loss', RISK_PCT)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue
                    tp = trade.entry_price - trade.atr_at_entry * TP_ATR
                    if low <= tp:
                        sl_d = abs(trade.entry_price - trade.initial_sl)
                        r = (trade.entry_price - tp) / sl_d if sl_d > 0 else 0
                        trade.partial_pnl_percent = RISK_PCT * r * partial_pct
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL
                        ns = close + cur_atr * TRAIL_ATR
                        if ns < trade.current_sl:
                            trade.current_sl = ns

            elif trade.state == TradeState.PARTIAL:
                if trade.direction == Signal.LONG:
                    if low <= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, 'trailing_stop', RISK_PCT, partial_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue
                    ns = close - cur_atr * TRAIL_ATR
                    if ns > trade.current_sl:
                        trade.current_sl = ns
                else:
                    if high >= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, 'trailing_stop', RISK_PCT, partial_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue
                    ns = close + cur_atr * TRAIL_ATR
                    if ns < trade.current_sl:
                        trade.current_sl = ns

        # ENTRY: Same-bar - ALMA Cross + Stochastic + WAE muessen ALLE am selben Tag stimmen
        for pair, df in prepared.items():
            if pair in open_t:
                continue
            if date not in df.index:
                continue
            idx = df.index.get_loc(date)
            if idx < 50:
                continue

            # Freitag skip
            if date.dayofweek == 4:
                continue

            # 1. ALMA Cross (muss HEUTE kreuzen)
            baseline_signal = baseline.get_signal(df, idx)
            if baseline_signal == Signal.NEUTRAL:
                continue  # Kein Cross heute -> skip

            # 2. Stochastic muss gleiche Richtung bestaetigen
            c1_signal = c1.get_signal(df, idx)
            if c1_signal != baseline_signal:
                continue

            # 3. WAE Volume
            if not volume.has_volume(df, idx):
                continue

            # 4. Baseline Distance
            cp = df['close'].iloc[idx]
            atr = df['atr'].iloc[idx]
            if pd.isna(atr) or atr <= 0:
                continue
            bv = baseline.get_baseline_value(df, idx)
            if pd.isna(bv):
                continue
            if abs(cp - bv) / atr > MAX_DIST:
                continue

            # ENTRY
            sl = cp - atr * SL_ATR if baseline_signal == Signal.LONG else cp + atr * SL_ATR
            open_t[pair] = Trade(pair=pair, entry_date=date, entry_price=cp,
                                  direction=baseline_signal, initial_sl=sl, atr_at_entry=atr)

        eq.append({'date': date, 'equity': capital})

    for pair, trade in open_t.items():
        df = prepared[pair]
        fp = df['close'].iloc[-1]
        fd = df.index[-1]
        if trade.state == TradeState.OPEN:
            _close_trade(trade, fd, fp, 'end_of_data', RISK_PCT)
        else:
            _close_remaining(trade, fd, fp, 'end_of_data', RISK_PCT, partial_pct)
        capital += capital * trade.total_pnl_percent
        trades.append(trade)

    return trades, eq, capital


def main():
    print("=" * 110)
    print("  ALTE STRATEGIE - ALLE 28 PAARE IS/OOS")
    print("  ALMA(50) + Stochastic Crossover(K:14, D:3) + WAE")
    print("  Same-bar Entry | SL: 1.5 ATR | TP: 2.0 ATR (50%) | Trail: 2.0 ATR | Risk: 1.5%")
    print("=" * 110)

    print("\n  ENTRY LOGIK (Same-bar):")
    print("  Alle Bedingungen muessen am SELBEN Tag wie der ALMA Cross erfuellt sein:")
    print("    1. ALMA Cross: Preis kreuzt HEUTE ueber/unter ALMA(50)")
    print("    2. Stochastic: K > D und K > 20 (LONG) oder K < D und K < 80 (SHORT)")
    print("    3. WAE: Explosion Line > Dead Zone (genuegend Volatilitaet)")
    print("    4. Baseline Distance: Preis max 2.5 ATR von ALMA entfernt")
    print("    5. Kein Freitag (dayofweek != 4)")
    print("    6. Mindestens 50 Bars Historie")
    print("    -> Wenn eine Bedingung NICHT stimmt: Signal wird VERWORFEN (kein Warten!)")

    print("\n  Lade Daten...")
    all_pairs = load_all_pairs('data')

    print(f"\n  {'Pair':<10} | {'IS Tr':>5} {'IS WR':>6} {'IS PF':>6} {'IS CAGR':>8} {'IS DD':>7} | "
          f"{'OOS Tr':>6} {'OOS WR':>7} {'OOS PF':>7} {'OOS CAGR':>9} {'OOS DD':>7}")
    print(f"  {'-'*10} | {'-'*5} {'-'*6} {'-'*6} {'-'*8} {'-'*7} | "
          f"{'-'*6} {'-'*7} {'-'*7} {'-'*9} {'-'*7}")

    pair_results = []

    for pair in ALL_28_PAIRS:
        if pair not in all_pairs:
            continue
        pdata = {pair: all_pairs[pair]}

        is_t, is_eq, is_cap = run_old_strategy(pdata, IS_START, IS_END)
        oos_t, oos_eq, oos_cap = run_old_strategy(pdata, OOS_START, OOS_END)

        is_m = calc_metrics(is_t, is_eq, is_cap)
        oos_m = calc_metrics(oos_t, oos_eq, oos_cap)

        r = {
            'pair': pair,
            'is_tr': is_m['total_trades'], 'is_wr': is_m['win_rate'],
            'is_pf': is_m['profit_factor'], 'is_cagr': is_m['cagr'],
            'is_dd': is_m['max_drawdown'],
            'oos_tr': oos_m['total_trades'], 'oos_wr': oos_m['win_rate'],
            'oos_pf': oos_m['profit_factor'], 'oos_cagr': oos_m['cagr'],
            'oos_dd': oos_m['max_drawdown'],
        }
        pair_results.append(r)

        print(f"  {pair:<10} | {r['is_tr']:>5} {r['is_wr']:>5.1f}% {r['is_pf']:>6.2f} "
              f"{r['is_cagr']:>7.1f}% {r['is_dd']:>6.1f}% | "
              f"{r['oos_tr']:>6} {r['oos_wr']:>6.1f}% {r['oos_pf']:>7.2f} "
              f"{r['oos_cagr']:>8.1f}% {r['oos_dd']:>6.1f}%")

    # Sortiert nach OOS CAGR
    pair_results.sort(key=lambda x: x['oos_cagr'], reverse=True)

    print(f"\n\n  === RANKING NACH OOS CAGR ===")
    print(f"  {'#':>2} {'Pair':<10} | {'IS CAGR':>8} {'IS WR':>6} {'IS PF':>6} | "
          f"{'OOS CAGR':>9} {'OOS WR':>7} {'OOS PF':>7} {'OOS DD':>7} | Stabil")
    print(f"  -- {'-'*10} | {'-'*8} {'-'*6} {'-'*6} | "
          f"{'-'*9} {'-'*7} {'-'*7} {'-'*7} | ------")

    for i, r in enumerate(pair_results, 1):
        stab = r['oos_cagr'] / r['is_cagr'] if r['is_cagr'] > 0 else -1
        stab_str = f"{stab:.2f}x" if stab > 0 else "  neg"
        marker = " +" if r['oos_cagr'] > 0 else ""
        print(f"  {i:>2} {r['pair']:<10} | {r['is_cagr']:>7.1f}% {r['is_wr']:>5.1f}% {r['is_pf']:>6.2f} | "
              f"{r['oos_cagr']:>8.1f}% {r['oos_wr']:>6.1f}% {r['oos_pf']:>7.2f} {r['oos_dd']:>6.1f}% | {stab_str}{marker}")

    oos_pos = [r for r in pair_results if r['oos_cagr'] > 0]
    oos_neg = [r for r in pair_results if r['oos_cagr'] <= 0]
    print(f"\n  OOS positiv: {len(oos_pos)} Paare")
    print(f"  OOS negativ: {len(oos_neg)} Paare")

    # Portfolio mit allen 28
    print(f"\n\n  === PORTFOLIO TESTS ===")
    all_prep = {p: all_pairs[p] for p in ALL_28_PAIRS if p in all_pairs}

    is_t, is_eq, is_cap = run_old_strategy(all_prep, IS_START, IS_END)
    oos_t, oos_eq, oos_cap = run_old_strategy(all_prep, OOS_START, OOS_END)
    is_m = calc_metrics(is_t, is_eq, is_cap)
    oos_m = calc_metrics(oos_t, oos_eq, oos_cap)
    print(f"  Alle 28:  IS CAGR={is_m['cagr']:.1f}% DD={is_m['max_drawdown']:.1f}% | "
          f"OOS CAGR={oos_m['cagr']:.1f}% DD={oos_m['max_drawdown']:.1f}%")

    # Portfolio mit nur OOS-positiven
    if oos_pos:
        pos_pairs = {r['pair']: all_pairs[r['pair']] for r in oos_pos}
        is_t, is_eq, is_cap = run_old_strategy(pos_pairs, IS_START, IS_END)
        oos_t, oos_eq, oos_cap = run_old_strategy(pos_pairs, OOS_START, OOS_END)
        is_m = calc_metrics(is_t, is_eq, is_cap)
        oos_m = calc_metrics(oos_t, oos_eq, oos_cap)
        print(f"  OOS+ ({len(oos_pos)}):  IS CAGR={is_m['cagr']:.1f}% DD={is_m['max_drawdown']:.1f}% | "
              f"OOS CAGR={oos_m['cagr']:.1f}% DD={oos_m['max_drawdown']:.1f}%")


if __name__ == "__main__":
    main()
