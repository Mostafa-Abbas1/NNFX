"""
STOCHASTIC CROSSOVER STRATEGIE - IS/OOS TEST
==============================================
ALMA(50) + Stochastic Crossover(K:14, D:3) + WAE
14 Paare | IS: 2010-2018 | OOS: 2019-2025
SL: 1.75 ATR, TP: 2.0 ATR, Trail: 2.0 ATR, Risk: 2%
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np
from typing import Dict, List
from datetime import datetime

from data.loader import load_all_pairs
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

SL_ATR = 1.75
TP_ATR = 2.0
TRAIL_ATR = 2.0
RISK_PCT = 0.02
MAX_DIST = 2.5

PAIRS = sorted([
    "EURUSD", "GBPUSD", "AUDUSD", "NZDUSD", "USDCAD", "USDCHF", "USDJPY",
    "EURGBP", "EURAUD", "EURNZD", "EURCAD", "EURCHF", "EURJPY",
    "GBPAUD", "GBPNZD", "GBPCAD", "GBPCHF", "GBPJPY",
    "AUDNZD", "AUDCAD", "AUDCHF", "AUDJPY",
    "NZDCAD", "NZDCHF", "NZDJPY",
    "CADCHF", "CADJPY", "CHFJPY",
])


def backtest(prepared, all_dates, date_idx_maps, baseline, c1, volume,
             trade_start, trade_end):
    partial_pct = 0.5
    capital = config.INITIAL_CAPITAL
    ts = pd.Timestamp(trade_start)
    te = pd.Timestamp(trade_end)

    trades = []
    eq = []
    open_t = {}
    pending = {}

    for date in all_dates:
        # --- TRADE MANAGEMENT ---
        for pair in list(open_t.keys()):
            dim = date_idx_maps[pair]
            if date not in dim:
                continue
            idx = dim[date]
            df = prepared[pair]
            trade = open_t[pair]
            high = df['high'].iat[idx]
            low = df['low'].iat[idx]
            close = df['close'].iat[idx]
            cur_atr = df['atr'].iat[idx]
            if cur_atr != cur_atr:
                cur_atr = trade.atr_at_entry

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

        # --- ENTRY ---
        for pair in prepared:
            if pair in open_t:
                pending.pop(pair, None)
                continue
            dim = date_idx_maps[pair]
            if date not in dim:
                continue
            idx = dim[date]
            df = prepared[pair]

            # ALMA cross -> pending signal
            bs = baseline.get_signal(df, idx)
            if bs != Signal.NEUTRAL:
                pending[pair] = bs
            if pair not in pending:
                continue
            d = pending[pair]

            # Preis auf richtiger Seite?
            if baseline.get_trend(df, idx) != d:
                del pending[pair]
                continue

            # Nur in Trade-Periode
            if date < ts or date > te:
                continue
            if date.dayofweek == 4:
                continue

            # C1: Stochastic Crossover
            c1_signal = c1.get_signal(df, idx)
            if c1_signal != d:
                continue

            # Volume
            if not volume.has_volume(df, idx):
                continue

            # Baseline Distance
            cp = df['close'].iat[idx]
            atr = df['atr'].iat[idx]
            if atr != atr or atr <= 0:
                continue
            bv = baseline.get_baseline_value(df, idx)
            if bv != bv:
                continue
            if abs(cp - bv) / atr > MAX_DIST:
                continue

            # ENTRY
            sl = cp - atr * SL_ATR if d == Signal.LONG else cp + atr * SL_ATR
            open_t[pair] = Trade(pair=pair, entry_date=date, entry_price=cp,
                                  direction=d, initial_sl=sl, atr_at_entry=atr)
            del pending[pair]

        eq.append({'date': date, 'equity': capital})

    # Close remaining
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
    print("=" * 100)
    print("  STOCHASTIC CROSSOVER STRATEGIE - IS/OOS TEST")
    print("  ALMA(50) + Stochastic(K:14, D:3) Crossover + WAE")
    print("  SL: 1.75 ATR | TP: 2.0 ATR (50%) | Trail: 2.0 ATR | Risk: 2%")
    print("=" * 100)

    print("\n  Lade Daten...")
    all_pairs = load_all_pairs('data')

    baseline = BASELINES['alma'](period=50)
    c1 = CONFIRMATIONS['stochastic'](k_period=14, d_period=3, smooth=3)
    volume = VOLUME_INDICATORS['wae']()

    # Pro-Paar Test
    print(f"\n  {'Pair':<10} | {'IS Tr':>5} {'IS WR':>6} {'IS PF':>6} {'IS CAGR':>8} {'IS DD':>7} | "
          f"{'OOS Tr':>6} {'OOS WR':>7} {'OOS PF':>7} {'OOS CAGR':>9} {'OOS DD':>7}")
    print(f"  {'-'*10} | {'-'*5} {'-'*6} {'-'*6} {'-'*8} {'-'*7} | "
          f"{'-'*6} {'-'*7} {'-'*7} {'-'*9} {'-'*7}")

    total_is_tr = 0
    total_oos_tr = 0
    pair_results = []

    for pair in PAIRS:
        df = all_pairs[pair].copy()
        df['atr'] = calculate_atr(df, config.ATR_PERIOD)
        df = baseline.calculate(df)
        df = c1.calculate(df)
        df = volume.calculate(df)

        prep = {pair: df}
        dim = {pair: {d: i for i, d in enumerate(df.index)}}
        ad = sorted(df.index.tolist())

        is_t, is_eq, is_cap = backtest(prep, ad, dim, baseline, c1, volume, IS_START, IS_END)
        oos_t, oos_eq, oos_cap = backtest(prep, ad, dim, baseline, c1, volume, OOS_START, OOS_END)

        is_m = calc_metrics(is_t, is_eq, is_cap)
        oos_m = calc_metrics(oos_t, oos_eq, oos_cap)

        total_is_tr += is_m['total_trades']
        total_oos_tr += oos_m['total_trades']

        pair_results.append({
            'pair': pair,
            'is_tr': is_m['total_trades'], 'is_wr': is_m['win_rate'],
            'is_pf': is_m['profit_factor'], 'is_cagr': is_m['cagr'],
            'is_dd': is_m['max_drawdown'],
            'oos_tr': oos_m['total_trades'], 'oos_wr': oos_m['win_rate'],
            'oos_pf': oos_m['profit_factor'], 'oos_cagr': oos_m['cagr'],
            'oos_dd': oos_m['max_drawdown'],
        })

        print(f"  {pair:<10} | {is_m['total_trades']:>5} {is_m['win_rate']:>5.1f}% {is_m['profit_factor']:>6.2f} "
              f"{is_m['cagr']:>7.1f}% {is_m['max_drawdown']:>6.1f}% | "
              f"{oos_m['total_trades']:>6} {oos_m['win_rate']:>6.1f}% {oos_m['profit_factor']:>7.2f} "
              f"{oos_m['cagr']:>8.1f}% {oos_m['max_drawdown']:>6.1f}%")

    print(f"\n  Total IS Trades:  {total_is_tr}")
    print(f"  Total OOS Trades: {total_oos_tr}")

    # Portfolio-Test (alle 14 Paare gleichzeitig)
    print("\n\n  === PORTFOLIO (alle 14 Paare gleichzeitig) ===")
    all_prep = {}
    all_dim = {}
    for pair in PAIRS:
        df = all_pairs[pair].copy()
        df['atr'] = calculate_atr(df, config.ATR_PERIOD)
        df = baseline.calculate(df)
        df = c1.calculate(df)
        df = volume.calculate(df)
        all_prep[pair] = df
        all_dim[pair] = {d: i for i, d in enumerate(df.index)}

    all_dates = sorted(set().union(*[set(df.index.tolist()) for df in all_prep.values()]))

    is_t, is_eq, is_cap = backtest(all_prep, all_dates, all_dim, baseline, c1, volume, IS_START, IS_END)
    oos_t, oos_eq, oos_cap = backtest(all_prep, all_dates, all_dim, baseline, c1, volume, OOS_START, OOS_END)

    is_m = calc_metrics(is_t, is_eq, is_cap)
    oos_m = calc_metrics(oos_t, oos_eq, oos_cap)

    print(f"  IS:  Trades={is_m['total_trades']}, WR={is_m['win_rate']:.1f}%, "
          f"PF={is_m['profit_factor']:.2f}, CAGR={is_m['cagr']:.1f}%, DD={is_m['max_drawdown']:.1f}%")
    print(f"  OOS: Trades={oos_m['total_trades']}, WR={oos_m['win_rate']:.1f}%, "
          f"PF={oos_m['profit_factor']:.2f}, CAGR={oos_m['cagr']:.1f}%, DD={oos_m['max_drawdown']:.1f}%")

    # Fazit
    oos_positive = [r for r in pair_results if r['oos_cagr'] > 0]
    oos_negative = [r for r in pair_results if r['oos_cagr'] <= 0]

    print(f"\n\n  === FAZIT ===")
    print(f"  OOS positive Paare ({len(oos_positive)}):")
    for r in sorted(oos_positive, key=lambda x: x['oos_cagr'], reverse=True):
        print(f"    {r['pair']:<10} OOS CAGR: {r['oos_cagr']:>6.1f}%, WR: {r['oos_wr']:.1f}%, PF: {r['oos_pf']:.2f}")

    print(f"\n  OOS negative Paare ({len(oos_negative)}):")
    for r in sorted(oos_negative, key=lambda x: x['oos_cagr']):
        print(f"    {r['pair']:<10} OOS CAGR: {r['oos_cagr']:>6.1f}%, WR: {r['oos_wr']:.1f}%, PF: {r['oos_pf']:.2f}")


if __name__ == "__main__":
    main()
