"""
TOP 20 - PENDING SIGNAL TEST
==============================
Basis: ALMA(60) + CCI(20) + Stochastic(14,3,5) + WAE
SL=1.5, TP=2.0, Risk=2.0%, Full Close, MaxDist=3.0, Top 20 Paare

Vergleich: Same-bar Entry vs Pending Signal (1-7 Tage Fenster)

Same-bar: ALMA Cross + C1 + C2 + WAE muessen alle am SELBEN Tag auftreten
Pending:  ALMA Cross setzt Signal, C1 + C2 + WAE muessen innerhalb von X Tagen bestaetigen
          Preis muss weiterhin auf richtiger Seite der Baseline sein
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np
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

TOP_20 = sorted([
    "GBPJPY", "AUDNZD", "USDCHF", "EURAUD", "NZDCAD", "NZDJPY", "AUDJPY",
    "AUDUSD", "GBPCAD", "NZDUSD", "CADJPY", "AUDCAD", "USDCAD", "EURNZD",
    "EURCAD", "GBPNZD", "EURGBP", "CADCHF", "GBPCHF", "EURUSD",
])

SL_ATR = 1.5
TP_ATR = 2.0
RISK_PCT = 0.02
MAX_DIST = 3.0


def backtest_pending(prepared, all_dates, date_idx_maps, baseline, c1, volume, c2,
                     trade_start, trade_end, pending_window):
    """
    Backtest with pending signal logic.

    pending_window=1: Same-bar (equivalent to current strategy)
    pending_window=N: ALMA cross sets pending signal, confirmations must fire within N days
    """
    capital = config.INITIAL_CAPITAL
    ts = pd.Timestamp(trade_start)
    te = pd.Timestamp(trade_end)
    trades = []
    eq = []
    open_t = {}

    # Track pending signals per pair: {pair: (direction, days_remaining)}
    pending = {}

    for date in all_dates:
        if date < ts or date > te:
            continue

        # === MANAGE OPEN TRADES ===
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
                        trade.partial_pnl_percent = RISK_PCT * r * 1.0
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL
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
                        trade.partial_pnl_percent = RISK_PCT * r * 1.0
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL

            elif trade.state == TradeState.PARTIAL:
                if trade.direction == Signal.LONG:
                    if low <= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, 'trailing_stop', RISK_PCT, 1.0)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue
                    ns = close - cur_atr * 2.0
                    if ns > trade.current_sl:
                        trade.current_sl = ns
                else:
                    if high >= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, 'trailing_stop', RISK_PCT, 1.0)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue
                    ns = close + cur_atr * 2.0
                    if ns < trade.current_sl:
                        trade.current_sl = ns

        # === CHECK FOR NEW ENTRIES ===
        for pair in prepared:
            if pair in open_t:
                continue
            dim = date_idx_maps[pair]
            if date not in dim:
                continue
            idx = dim[date]
            if idx < 70:
                continue
            df = prepared[pair]
            if date.dayofweek == 4:
                continue

            # Check for new ALMA cross (sets/resets pending signal)
            bs = baseline.get_signal(df, idx)
            if bs != Signal.NEUTRAL:
                if pending_window == 1:
                    # Same-bar mode: cross must be confirmed immediately
                    pending[pair] = (bs, 1)
                else:
                    # Pending mode: cross sets signal for N days
                    pending[pair] = (bs, pending_window)

            # Check if we have a pending signal for this pair
            if pair not in pending:
                continue

            p_dir, p_days = pending[pair]

            if p_days <= 0:
                # Expired
                del pending[pair]
                continue

            # Price must still be on correct side of baseline
            cp = df['close'].iat[idx]
            bv = baseline.get_baseline_value(df, idx)
            if bv != bv:
                continue
            if p_dir == Signal.LONG and cp <= bv:
                # Price fell back below baseline - cancel pending
                if pending_window > 1:
                    del pending[pair]
                continue
            if p_dir == Signal.SHORT and cp >= bv:
                # Price rose back above baseline - cancel pending
                if pending_window > 1:
                    del pending[pair]
                continue

            # Check confirmations
            c1_sig = c1.get_signal(df, idx)
            if c1_sig != p_dir:
                # Decrement pending days (only if not same-bar mode)
                if pending_window > 1:
                    pending[pair] = (p_dir, p_days - 1)
                else:
                    del pending[pair]
                continue

            c2_sig = c2.get_signal(df, idx)
            if c2_sig != p_dir:
                if pending_window > 1:
                    pending[pair] = (p_dir, p_days - 1)
                else:
                    del pending[pair]
                continue

            if not volume.has_volume(df, idx):
                if pending_window > 1:
                    pending[pair] = (p_dir, p_days - 1)
                else:
                    del pending[pair]
                continue

            # All conditions met!
            atr = df['atr'].iat[idx]
            if atr != atr or atr <= 0:
                continue

            # MaxDist check (use current price, not cross price)
            if abs(cp - bv) / atr > MAX_DIST:
                if pending_window > 1:
                    pending[pair] = (p_dir, p_days - 1)
                else:
                    del pending[pair]
                continue

            sl = cp - atr * SL_ATR if p_dir == Signal.LONG else cp + atr * SL_ATR
            open_t[pair] = Trade(pair=pair, entry_date=date, entry_price=cp,
                                  direction=p_dir, initial_sl=sl, atr_at_entry=atr)
            # Signal consumed
            del pending[pair]

        # Decrement all remaining pending signals at end of day
        if pending_window > 1:
            expired = []
            for pair in pending:
                if pair in open_t:
                    expired.append(pair)
                    continue
                p_dir, p_days = pending[pair]
                pending[pair] = (p_dir, p_days - 1)
                if p_days - 1 <= 0:
                    expired.append(pair)
            for pair in expired:
                del pending[pair]

        eq.append({'date': date, 'equity': capital})

    for pair, trade in open_t.items():
        df = prepared[pair]
        fp = df['close'].iloc[-1]
        fd = df.index[-1]
        if trade.state == TradeState.OPEN:
            _close_trade(trade, fd, fp, 'end_of_data', RISK_PCT)
        else:
            _close_remaining(trade, fd, fp, 'end_of_data', RISK_PCT, 1.0)
        capital += capital * trade.total_pnl_percent
        trades.append(trade)

    return trades, eq, capital


def main():
    print("=" * 130)
    print("  PENDING SIGNAL TEST")
    print("  ALMA(60) + CCI(20) + Stochastic(14,3,5) + WAE | SL=1.5, TP=2.0, Risk=2.0%")
    print("  Top 20 Paare | Full Close | MaxDist=3.0")
    print("=" * 130)

    print("\n  Lade Daten...")
    all_pairs = load_all_pairs('data')

    baseline = BASELINES['alma'](period=60)
    c1 = CONFIRMATIONS['cci'](period=20)
    c2 = CONFIRMATIONS['stochastic'](k_period=14, d_period=3, smooth=5)
    volume = VOLUME_INDICATORS['wae']()

    prepared = {}
    date_idx_maps = {}
    for pair in TOP_20:
        if pair not in all_pairs:
            continue
        df = all_pairs[pair].copy()
        df['atr'] = calculate_atr(df, config.ATR_PERIOD)
        df = baseline.calculate(df)
        df = c1.calculate(df)
        df = c2.calculate(df)
        df = volume.calculate(df)
        prepared[pair] = df
        date_idx_maps[pair] = {d: i for i, d in enumerate(df.index)}

    all_dates = sorted(set().union(*[set(df.index.tolist()) for df in prepared.values()]))
    print(f"  {len(prepared)} Paare geladen\n")

    # =========================================================================
    # TEST: Verschiedene Pending Windows
    # =========================================================================
    windows = [1, 2, 3, 5, 7, 10]

    print(f"  Teste {len(windows)} Pending-Fenster...\n")

    results = []
    for w in windows:
        label = "Same-bar" if w == 1 else f"Pending({w}d)"

        is_t, is_eq, is_cap = backtest_pending(prepared, all_dates, date_idx_maps,
                                                baseline, c1, volume, c2,
                                                IS_START, IS_END, w)
        oos_t, oos_eq, oos_cap = backtest_pending(prepared, all_dates, date_idx_maps,
                                                    baseline, c1, volume, c2,
                                                    OOS_START, OOS_END, w)
        is_m = calc_metrics(is_t, is_eq, is_cap)
        oos_m = calc_metrics(oos_t, oos_eq, oos_cap)

        results.append({
            'label': label, 'window': w,
            'is_tr': is_m['total_trades'], 'is_wr': is_m['win_rate'],
            'is_pf': is_m['profit_factor'], 'is_cagr': is_m['cagr'],
            'is_dd': is_m['max_drawdown'],
            'oos_tr': oos_m['total_trades'], 'oos_wr': oos_m['win_rate'],
            'oos_pf': oos_m['profit_factor'], 'oos_cagr': oos_m['cagr'],
            'oos_dd': oos_m['max_drawdown'],
        })

        print(f"  {label:<15} IS: {is_m['total_trades']:>5} Tr, WR={is_m['win_rate']:.1f}%, "
              f"PF={is_m['profit_factor']:.2f}, CAGR={is_m['cagr']:.1f}%, DD={is_m['max_drawdown']:.1f}%  |  "
              f"OOS: {oos_m['total_trades']:>5} Tr, WR={oos_m['win_rate']:.1f}%, "
              f"PF={oos_m['profit_factor']:.2f}, CAGR={oos_m['cagr']:.1f}%, DD={oos_m['max_drawdown']:.1f}%")

    # Summary table
    print(f"\n\n  {'='*120}")
    print(f"  ERGEBNISSE (sortiert nach OOS CAGR)")
    print(f"  {'='*120}\n")

    results.sort(key=lambda x: x['oos_cagr'], reverse=True)

    print(f"  {'#':>2} {'Config':<15} | {'IS Tr':>5} {'IS WR':>6} {'IS PF':>6} {'IS CAGR':>8} {'IS DD':>7} | "
          f"{'OOS Tr':>6} {'OOS WR':>7} {'OOS PF':>7} {'OOS CAGR':>9} {'OOS DD':>7}")
    print(f"  -- {'-'*15} | {'-'*5} {'-'*6} {'-'*6} {'-'*8} {'-'*7} | "
          f"{'-'*6} {'-'*7} {'-'*7} {'-'*9} {'-'*7}")

    for i, r in enumerate(results, 1):
        marker = ' <<< AKTUELL' if r['window'] == 1 else ''
        if i == 1 and r['window'] != 1:
            marker = ' <<< BEST'
        print(f"  {i:>2} {r['label']:<15} | "
              f"{r['is_tr']:>5} {r['is_wr']:>5.1f}% {r['is_pf']:>6.2f} {r['is_cagr']:>7.1f}% {r['is_dd']:>6.1f}% | "
              f"{r['oos_tr']:>6} {r['oos_wr']:>6.1f}% {r['oos_pf']:>7.2f} {r['oos_cagr']:>8.1f}% {r['oos_dd']:>6.1f}%{marker}")

    # Compare trade counts
    ref = [r for r in results if r['window'] == 1][0]
    print(f"\n\n  === TRADE-VERGLEICH vs Same-bar ===\n")
    for r in sorted(results, key=lambda x: x['window']):
        is_diff = r['is_tr'] - ref['is_tr']
        oos_diff = r['oos_tr'] - ref['oos_tr']
        cagr_diff = r['oos_cagr'] - ref['oos_cagr']
        print(f"  {r['label']:<15} IS Trades: {r['is_tr']:>5} ({is_diff:>+4}), "
              f"OOS Trades: {r['oos_tr']:>5} ({oos_diff:>+4}), "
              f"OOS CAGR: {r['oos_cagr']:>6.1f}% ({cagr_diff:>+5.1f}%)")


if __name__ == "__main__":
    main()
