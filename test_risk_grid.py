"""
RISK-MANAGEMENT OPTIMIERUNG
============================
Original System: ALMA(50) + RSI(14)[55/45] + Momentum(10) + WAE, KEIN C2
Teste verschiedene SL/TP/Trail ATR Werte.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np
from typing import Dict, List
from datetime import datetime

from data.loader import load_all_pairs
from indicators.base import Signal, calculate_atr, calculate_rsi
from indicators.baselines import BASELINES
from indicators.volume import VOLUME_INDICATORS
from current_strategy_summary import Trade, TradeState, _close_trade, _close_remaining
from test_rsi_confirmation import calc_metrics
import config

IS_START = '2010-01-01'
IS_END = '2018-12-31'
OOS_START = '2019-01-01'
OOS_END = '2025-12-31'

PAIRS = sorted(['NZDJPY', 'AUDNZD', 'NZDCAD', 'GBPJPY', 'EURCHF',
                 'GBPUSD', 'AUDCAD', 'CADJPY', 'CHFJPY', 'GBPNZD',
                 'AUDUSD', 'EURGBP', 'EURNZD', 'USDJPY'])


def prepare_data():
    """Lade und berechne alle Indikatoren einmalig."""
    print("  Lade Daten...")
    all_pairs = load_all_pairs('data')

    baseline = BASELINES['alma'](period=50)
    volume = VOLUME_INDICATORS['wae']()

    prepared = {}
    date_idx_maps = {}  # date -> integer index pro pair (schneller Lookup)

    for pair in PAIRS:
        df = all_pairs[pair].copy()
        df['atr'] = calculate_atr(df, config.ATR_PERIOD)
        df = baseline.calculate(df)
        df = volume.calculate(df)
        df['rsi'] = calculate_rsi(df['close'], 14)
        df['momentum'] = df['close'] - df['close'].shift(10)
        prepared[pair] = df
        date_idx_maps[pair] = {d: i for i, d in enumerate(df.index)}

    all_dates = sorted(set().union(*[set(df.index.tolist()) for df in prepared.values()]))
    print(f"  {len(PAIRS)} Paare, {len(all_dates)} Dates")
    return prepared, all_dates, date_idx_maps, baseline, volume


def fast_backtest(prepared, all_dates, date_idx_maps, baseline, volume,
                  trade_start, trade_end,
                  sl_atr, tp_atr, trail_atr, risk_pct):
    """Schneller Backtest mit vorberechneten Daten."""
    partial_pct = 0.5
    max_dist = 2.5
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
            if cur_atr != cur_atr:  # NaN check
                cur_atr = trade.atr_at_entry

            if trade.state == TradeState.OPEN:
                if trade.direction == Signal.LONG:
                    if low <= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, 'stop_loss', risk_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue
                    tp = trade.entry_price + trade.atr_at_entry * tp_atr
                    if high >= tp:
                        sl_d = abs(trade.entry_price - trade.initial_sl)
                        r = (tp - trade.entry_price) / sl_d if sl_d > 0 else 0
                        trade.partial_pnl_percent = risk_pct * r * partial_pct
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL
                        ns = close - cur_atr * trail_atr
                        if ns > trade.current_sl:
                            trade.current_sl = ns
                else:
                    if high >= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, 'stop_loss', risk_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue
                    tp = trade.entry_price - trade.atr_at_entry * tp_atr
                    if low <= tp:
                        sl_d = abs(trade.entry_price - trade.initial_sl)
                        r = (trade.entry_price - tp) / sl_d if sl_d > 0 else 0
                        trade.partial_pnl_percent = risk_pct * r * partial_pct
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL
                        ns = close + cur_atr * trail_atr
                        if ns < trade.current_sl:
                            trade.current_sl = ns

            elif trade.state == TradeState.PARTIAL:
                if trade.direction == Signal.LONG:
                    if low <= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, 'trailing_stop', risk_pct, partial_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue
                    ns = close - cur_atr * trail_atr
                    if ns > trade.current_sl:
                        trade.current_sl = ns
                else:
                    if high >= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, 'trailing_stop', risk_pct, partial_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue
                    ns = close + cur_atr * trail_atr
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

            bs = baseline.get_signal(df, idx)
            if bs != Signal.NEUTRAL:
                pending[pair] = bs
            if pair not in pending:
                continue
            d = pending[pair]
            if baseline.get_trend(df, idx) != d:
                del pending[pair]
                continue
            if date < ts or date > te:
                continue
            if date.dayofweek == 4:
                continue

            rsi_v = df['rsi'].iat[idx]
            if rsi_v != rsi_v:
                continue
            if d == Signal.LONG and rsi_v <= 55:
                continue
            if d == Signal.SHORT and rsi_v >= 45:
                continue

            mom_v = df['momentum'].iat[idx]
            if mom_v != mom_v:
                continue
            if d == Signal.LONG and mom_v <= 0:
                continue
            if d == Signal.SHORT and mom_v >= 0:
                continue

            if not volume.has_volume(df, idx):
                continue

            cp = df['close'].iat[idx]
            atr = df['atr'].iat[idx]
            if atr != atr or atr <= 0:
                continue
            bv = baseline.get_baseline_value(df, idx)
            if bv != bv:
                continue
            if abs(cp - bv) / atr > max_dist:
                continue

            sl = cp - atr * sl_atr if d == Signal.LONG else cp + atr * sl_atr
            open_t[pair] = Trade(pair=pair, entry_date=date, entry_price=cp,
                                  direction=d, initial_sl=sl, atr_at_entry=atr)
            del pending[pair]

        eq.append({'date': date, 'equity': capital})

    for pair, trade in open_t.items():
        df = prepared[pair]
        fp = df['close'].iloc[-1]
        fd = df.index[-1]
        if trade.state == TradeState.OPEN:
            _close_trade(trade, fd, fp, 'end_of_data', risk_pct)
        else:
            _close_remaining(trade, fd, fp, 'end_of_data', risk_pct, partial_pct)
        capital += capital * trade.total_pnl_percent
        trades.append(trade)

    return trades, eq, capital


def main():
    prepared, all_dates, date_idx_maps, baseline, volume = prepare_data()

    # Grid: SL x TP x Trail (Risk fix bei 2%)
    sl_vals = [1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0]
    tp_vals = [1.0, 1.5, 2.0, 2.5, 3.0]
    trail_vals = [1.5, 2.0, 2.5, 3.0]
    risk = 0.02  # Fix 2%

    total = len(sl_vals) * len(tp_vals) * len(trail_vals)
    print(f"\n  {total} ATR-Kombinationen (SL x TP x Trail), Risk fix 2%")

    results = []
    count = 0
    t0 = datetime.now()

    for sl in sl_vals:
        for tp in tp_vals:
            for trail in trail_vals:
                count += 1
                if count % 10 == 0:
                    el = (datetime.now() - t0).total_seconds()
                    eta = el / count * (total - count)
                    print(f"  {count}/{total} ({el:.0f}s, ~{eta:.0f}s ETA)", flush=True)

                is_t, is_eq, is_cap = fast_backtest(
                    prepared, all_dates, date_idx_maps, baseline, volume,
                    IS_START, IS_END, sl, tp, trail, risk)
                oos_t, oos_eq, oos_cap = fast_backtest(
                    prepared, all_dates, date_idx_maps, baseline, volume,
                    OOS_START, OOS_END, sl, tp, trail, risk)

                is_m = calc_metrics(is_t, is_eq, is_cap)
                oos_m = calc_metrics(oos_t, oos_eq, oos_cap)

                results.append({
                    'sl': sl, 'tp': tp, 'trail': trail,
                    'is_tr': is_m['total_trades'], 'is_wr': is_m['win_rate'],
                    'is_pf': is_m['profit_factor'], 'is_cagr': is_m['cagr'],
                    'is_dd': is_m['max_drawdown'],
                    'oos_tr': oos_m['total_trades'], 'oos_wr': oos_m['win_rate'],
                    'oos_pf': oos_m['profit_factor'], 'oos_cagr': oos_m['cagr'],
                    'oos_dd': oos_m['max_drawdown'],
                })

    # Sortiere nach OOS CAGR
    results.sort(key=lambda x: x['oos_cagr'], reverse=True)

    print(f"\n  Fertig in {(datetime.now() - t0).total_seconds():.0f}s")
    print()
    print("=" * 120)
    print("  TOP 25 ATR-KOMBINATIONEN (sortiert nach OOS CAGR)")
    print("  System: ALMA(50) + RSI(14)[55/45] + Momentum(10) + WAE | Risk: 2%")
    print("=" * 120)
    print(f"  {'SL':>4} {'TP':>4} {'Trl':>4} | {'IS Tr':>5} {'IS WR':>6} {'IS PF':>6} {'IS CAGR':>8} {'IS DD':>7} | "
          f"{'OOS Tr':>6} {'OOS WR':>7} {'OOS PF':>7} {'OOS CAGR':>9} {'OOS DD':>7}")
    print(f"  ---- ---- ---- | ----- ------ ------ -------- ------- | ------ ------- ------- --------- -------")

    for r in results[:25]:
        print(f"  {r['sl']:>4.2f} {r['tp']:>4.1f} {r['trail']:>4.1f} | "
              f"{r['is_tr']:>5} {r['is_wr']:>5.1f}% {r['is_pf']:>6.2f} {r['is_cagr']:>7.1f}% {r['is_dd']:>6.1f}% | "
              f"{r['oos_tr']:>6} {r['oos_wr']:>6.1f}% {r['oos_pf']:>7.2f} {r['oos_cagr']:>8.1f}% {r['oos_dd']:>6.1f}%")

    # Auch Bottom 5
    print(f"\n  BOTTOM 5:")
    for r in results[-5:]:
        print(f"  {r['sl']:>4.2f} {r['tp']:>4.1f} {r['trail']:>4.1f} | "
              f"{r['is_tr']:>5} {r['is_wr']:>5.1f}% {r['is_pf']:>6.2f} {r['is_cagr']:>7.1f}% {r['is_dd']:>6.1f}% | "
              f"{r['oos_tr']:>6} {r['oos_wr']:>6.1f}% {r['oos_pf']:>7.2f} {r['oos_cagr']:>8.1f}% {r['oos_dd']:>6.1f}%")

    b = results[0]
    print(f"\n  BESTE KOMBI: SL={b['sl']:.2f} ATR, TP={b['tp']:.1f} ATR, Trail={b['trail']:.1f} ATR")
    print(f"  IS:  CAGR={b['is_cagr']:.1f}%, DD={b['is_dd']:.1f}%, PF={b['is_pf']:.2f}, WR={b['is_wr']:.1f}%, Trades={b['is_tr']}")
    print(f"  OOS: CAGR={b['oos_cagr']:.1f}%, DD={b['oos_dd']:.1f}%, PF={b['oos_pf']:.2f}, WR={b['oos_wr']:.1f}%, Trades={b['oos_tr']}")

    # Aktuell zum Vergleich
    curr = [r for r in results if r['sl'] == 1.75 and r['tp'] == 2.0 and r['trail'] == 2.0][0]
    print(f"\n  AKTUELL (1.75/2.0/2.0): IS CAGR={curr['is_cagr']:.1f}%, OOS CAGR={curr['oos_cagr']:.1f}%")

    # Pro-Paar Detail fuer beste Kombi
    print(f"\n\n  === PRO-PAAR ERGEBNIS MIT BESTER KOMBI (SL={b['sl']:.2f}, TP={b['tp']:.1f}, Trail={b['trail']:.1f}) ===")
    print(f"  {'Pair':<10} | {'IS Tr':>5} {'IS WR':>6} {'IS CAGR':>8} {'IS DD':>7} | "
          f"{'OOS Tr':>6} {'OOS WR':>7} {'OOS CAGR':>9} {'OOS DD':>7}")
    print(f"  {'-'*10} | {'-'*5} {'-'*6} {'-'*8} {'-'*7} | {'-'*6} {'-'*7} {'-'*9} {'-'*7}")

    for pair in PAIRS:
        pair_prep = {pair: prepared[pair]}
        pair_dim = {pair: date_idx_maps[pair]}
        is_t, is_eq, is_cap = fast_backtest(
            pair_prep, all_dates, pair_dim, baseline, volume,
            IS_START, IS_END, b['sl'], b['tp'], b['trail'], risk)
        oos_t, oos_eq, oos_cap = fast_backtest(
            pair_prep, all_dates, pair_dim, baseline, volume,
            OOS_START, OOS_END, b['sl'], b['tp'], b['trail'], risk)
        is_m = calc_metrics(is_t, is_eq, is_cap)
        oos_m = calc_metrics(oos_t, oos_eq, oos_cap)

        print(f"  {pair:<10} | {is_m['total_trades']:>5} {is_m['win_rate']:>5.1f}% {is_m['cagr']:>7.1f}% {is_m['max_drawdown']:>6.1f}% | "
              f"{oos_m['total_trades']:>6} {oos_m['win_rate']:>6.1f}% {oos_m['cagr']:>8.1f}% {oos_m['max_drawdown']:>6.1f}%")


if __name__ == "__main__":
    main()
