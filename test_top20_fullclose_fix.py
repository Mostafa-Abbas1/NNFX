"""
TOP 20 - FULL CLOSE FIX TEST
==============================
Vergleich: Aktuell (Trade bleibt in PARTIAL nach TP) vs Fix (sofort schliessen bei TP)
SL=1.5, TP=2.0, Risk=2.0%, Full Close, MaxDist=3.0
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
TRAIL_ATR = 2.0
RISK_PCT = 0.02
MAX_DIST = 3.0


def backtest_old(prepared, all_dates, date_idx_maps, baseline, c1, volume, c2,
                 trade_start, trade_end):
    """ALTE Version: Trade bleibt in PARTIAL nach TP (blockiert Pair)."""
    capital = config.INITIAL_CAPITAL
    ts = pd.Timestamp(trade_start)
    te = pd.Timestamp(trade_end)
    trades = []
    eq = []
    open_t = {}
    blocked_days = 0  # Zaehle wie viele Tage Paare blockiert sind

    for date in all_dates:
        if date < ts or date > te:
            continue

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
                        trade.partial_pnl_percent = RISK_PCT * r * 1.0
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL
                        ns = close + cur_atr * TRAIL_ATR
                        if ns < trade.current_sl:
                            trade.current_sl = ns

            elif trade.state == TradeState.PARTIAL:
                blocked_days += 1
                if trade.direction == Signal.LONG:
                    if low <= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, 'trailing_stop', RISK_PCT, 1.0)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue
                    ns = close - cur_atr * TRAIL_ATR
                    if ns > trade.current_sl:
                        trade.current_sl = ns
                else:
                    if high >= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, 'trailing_stop', RISK_PCT, 1.0)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue
                    ns = close + cur_atr * TRAIL_ATR
                    if ns < trade.current_sl:
                        trade.current_sl = ns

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
            bs = baseline.get_signal(df, idx)
            if bs == Signal.NEUTRAL:
                continue
            c1_sig = c1.get_signal(df, idx)
            if c1_sig != bs:
                continue
            c2_sig = c2.get_signal(df, idx)
            if c2_sig != bs:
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
            if abs(cp - bv) / atr > MAX_DIST:
                continue
            sl = cp - atr * SL_ATR if bs == Signal.LONG else cp + atr * SL_ATR
            open_t[pair] = Trade(pair=pair, entry_date=date, entry_price=cp,
                                  direction=bs, initial_sl=sl, atr_at_entry=atr)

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

    return trades, eq, capital, blocked_days


def backtest_fixed(prepared, all_dates, date_idx_maps, baseline, c1, volume, c2,
                   trade_start, trade_end):
    """NEUE Version: Trade wird SOFORT bei TP geschlossen (Pair sofort frei)."""
    capital = config.INITIAL_CAPITAL
    ts = pd.Timestamp(trade_start)
    te = pd.Timestamp(trade_end)
    trades = []
    eq = []
    open_t = {}

    for date in all_dates:
        if date < ts or date > te:
            continue

        for pair in list(open_t.keys()):
            dim = date_idx_maps[pair]
            if date not in dim:
                continue
            idx = dim[date]
            df = prepared[pair]
            trade = open_t[pair]
            high = df['high'].iat[idx]
            low = df['low'].iat[idx]

            # Nur OPEN State - kein PARTIAL mehr bei Full Close
            if trade.direction == Signal.LONG:
                if low <= trade.current_sl:
                    _close_trade(trade, date, trade.current_sl, 'stop_loss', RISK_PCT)
                    capital += capital * trade.total_pnl_percent
                    trades.append(trade)
                    del open_t[pair]
                    continue
                tp = trade.entry_price + trade.atr_at_entry * TP_ATR
                if high >= tp:
                    # SOFORT schliessen bei TP
                    sl_d = abs(trade.entry_price - trade.initial_sl)
                    r = (tp - trade.entry_price) / sl_d if sl_d > 0 else 0
                    trade.total_pnl_percent = RISK_PCT * r
                    trade.exit_date = date
                    trade.exit_price = tp
                    trade.exit_reason = 'take_profit'
                    trade.r_multiple = r
                    trade.holding_days = (date - trade.entry_date).days
                    capital += capital * trade.total_pnl_percent
                    trades.append(trade)
                    del open_t[pair]
                    continue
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
                    trade.total_pnl_percent = RISK_PCT * r
                    trade.exit_date = date
                    trade.exit_price = tp
                    trade.exit_reason = 'take_profit'
                    trade.r_multiple = r
                    trade.holding_days = (date - trade.entry_date).days
                    capital += capital * trade.total_pnl_percent
                    trades.append(trade)
                    del open_t[pair]
                    continue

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
            bs = baseline.get_signal(df, idx)
            if bs == Signal.NEUTRAL:
                continue
            c1_sig = c1.get_signal(df, idx)
            if c1_sig != bs:
                continue
            c2_sig = c2.get_signal(df, idx)
            if c2_sig != bs:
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
            if abs(cp - bv) / atr > MAX_DIST:
                continue
            sl = cp - atr * SL_ATR if bs == Signal.LONG else cp + atr * SL_ATR
            open_t[pair] = Trade(pair=pair, entry_date=date, entry_price=cp,
                                  direction=bs, initial_sl=sl, atr_at_entry=atr)

        eq.append({'date': date, 'equity': capital})

    for pair, trade in open_t.items():
        df = prepared[pair]
        fp = df['close'].iloc[-1]
        fd = df.index[-1]
        _close_trade(trade, fd, fp, 'end_of_data', RISK_PCT)
        capital += capital * trade.total_pnl_percent
        trades.append(trade)

    return trades, eq, capital


def main():
    print("=" * 130)
    print("  FULL CLOSE FIX TEST")
    print("  SL=1.5, TP=2.0, Risk=2.0% | Top 20 Paare")
    print("  Alt: Trade bleibt in PARTIAL nach TP (blockiert Pair)")
    print("  Neu: Trade wird sofort bei TP geschlossen (Pair sofort frei)")
    print("=" * 130)

    print("\n  Lade Daten...")
    all_pairs = load_all_pairs('data')

    baseline = BASELINES['alma'](period=60)
    c1 = CONFIRMATIONS['cci'](period=20)
    c2 = CONFIRMATIONS['stochastic'](k_period=14, d_period=3, smooth=3)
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

    # OLD version
    print("  === ALTE VERSION (Trade bleibt in PARTIAL) ===")
    is_t_old, is_eq_old, is_cap_old, is_blocked = backtest_old(
        prepared, all_dates, date_idx_maps, baseline, c1, volume, c2, IS_START, IS_END)
    oos_t_old, oos_eq_old, oos_cap_old, oos_blocked = backtest_old(
        prepared, all_dates, date_idx_maps, baseline, c1, volume, c2, OOS_START, OOS_END)

    is_m_old = calc_metrics(is_t_old, is_eq_old, is_cap_old)
    oos_m_old = calc_metrics(oos_t_old, oos_eq_old, oos_cap_old)

    print(f"  IS:  Trades={is_m_old['total_trades']}, CAGR={is_m_old['cagr']:.1f}%, DD={is_m_old['max_drawdown']:.1f}%, "
          f"WR={is_m_old['win_rate']:.1f}%, PF={is_m_old['profit_factor']:.2f}")
    print(f"  OOS: Trades={oos_m_old['total_trades']}, CAGR={oos_m_old['cagr']:.1f}%, DD={oos_m_old['max_drawdown']:.1f}%, "
          f"WR={oos_m_old['win_rate']:.1f}%, PF={oos_m_old['profit_factor']:.2f}")
    print(f"  Blockierte Pair-Tage: IS={is_blocked}, OOS={oos_blocked}")

    # Count TP wins in old version
    is_tp_old = len([t for t in is_t_old if hasattr(t, 'exit_reason') and t.exit_reason == 'trailing_stop' and t.partial_pnl_percent > 0])
    oos_tp_old = len([t for t in oos_t_old if hasattr(t, 'exit_reason') and t.exit_reason == 'trailing_stop' and t.partial_pnl_percent > 0])
    is_sl_old = len([t for t in is_t_old if hasattr(t, 'exit_reason') and t.exit_reason == 'stop_loss'])
    oos_sl_old = len([t for t in oos_t_old if hasattr(t, 'exit_reason') and t.exit_reason == 'stop_loss'])
    print(f"  IS Exit-Gruende:  TP={is_tp_old}, SL={is_sl_old}, andere={is_m_old['total_trades']-is_tp_old-is_sl_old}")
    print(f"  OOS Exit-Gruende: TP={oos_tp_old}, SL={oos_sl_old}, andere={oos_m_old['total_trades']-oos_tp_old-oos_sl_old}")

    # NEW version
    print(f"\n  === NEUE VERSION (sofort schliessen bei TP) ===")
    is_t_new, is_eq_new, is_cap_new = backtest_fixed(
        prepared, all_dates, date_idx_maps, baseline, c1, volume, c2, IS_START, IS_END)
    oos_t_new, oos_eq_new, oos_cap_new = backtest_fixed(
        prepared, all_dates, date_idx_maps, baseline, c1, volume, c2, OOS_START, OOS_END)

    is_m_new = calc_metrics(is_t_new, is_eq_new, is_cap_new)
    oos_m_new = calc_metrics(oos_t_new, oos_eq_new, oos_cap_new)

    print(f"  IS:  Trades={is_m_new['total_trades']}, CAGR={is_m_new['cagr']:.1f}%, DD={is_m_new['max_drawdown']:.1f}%, "
          f"WR={is_m_new['win_rate']:.1f}%, PF={is_m_new['profit_factor']:.2f}")
    print(f"  OOS: Trades={oos_m_new['total_trades']}, CAGR={oos_m_new['cagr']:.1f}%, DD={oos_m_new['max_drawdown']:.1f}%, "
          f"WR={oos_m_new['win_rate']:.1f}%, PF={oos_m_new['profit_factor']:.2f}")

    is_tp_new = len([t for t in is_t_new if hasattr(t, 'exit_reason') and t.exit_reason == 'take_profit'])
    oos_tp_new = len([t for t in oos_t_new if hasattr(t, 'exit_reason') and t.exit_reason == 'take_profit'])
    is_sl_new = len([t for t in is_t_new if hasattr(t, 'exit_reason') and t.exit_reason == 'stop_loss'])
    oos_sl_new = len([t for t in oos_t_new if hasattr(t, 'exit_reason') and t.exit_reason == 'stop_loss'])
    print(f"  IS Exit-Gruende:  TP={is_tp_new}, SL={is_sl_new}, andere={is_m_new['total_trades']-is_tp_new-is_sl_new}")
    print(f"  OOS Exit-Gruende: TP={oos_tp_new}, SL={oos_sl_new}, andere={oos_m_new['total_trades']-oos_tp_new-oos_sl_new}")

    # VERGLEICH
    print(f"\n\n  {'='*100}")
    print(f"  VERGLEICH")
    print(f"  {'='*100}")
    print(f"\n  {'Metrik':<25} {'Alt (PARTIAL)':>15} {'Neu (sofort)':>15} {'Differenz':>15}")
    print(f"  {'-'*25} {'-'*15} {'-'*15} {'-'*15}")

    metrics = [
        ('IS Trades', is_m_old['total_trades'], is_m_new['total_trades']),
        ('IS CAGR', f"{is_m_old['cagr']:.1f}%", f"{is_m_new['cagr']:.1f}%"),
        ('IS DD', f"{is_m_old['max_drawdown']:.1f}%", f"{is_m_new['max_drawdown']:.1f}%"),
        ('IS WR', f"{is_m_old['win_rate']:.1f}%", f"{is_m_new['win_rate']:.1f}%"),
        ('IS PF', f"{is_m_old['profit_factor']:.2f}", f"{is_m_new['profit_factor']:.2f}"),
        ('OOS Trades', oos_m_old['total_trades'], oos_m_new['total_trades']),
        ('OOS CAGR', f"{oos_m_old['cagr']:.1f}%", f"{oos_m_new['cagr']:.1f}%"),
        ('OOS DD', f"{oos_m_old['max_drawdown']:.1f}%", f"{oos_m_new['max_drawdown']:.1f}%"),
        ('OOS WR', f"{oos_m_old['win_rate']:.1f}%", f"{oos_m_new['win_rate']:.1f}%"),
        ('OOS PF', f"{oos_m_old['profit_factor']:.2f}", f"{oos_m_new['profit_factor']:.2f}"),
        ('Blockierte Tage IS', is_blocked, 0),
        ('Blockierte Tage OOS', oos_blocked, 0),
    ]

    for name, old, new in metrics:
        if isinstance(old, (int, float)) and isinstance(new, (int, float)):
            diff = new - old
            diff_str = f"{diff:+d}" if isinstance(diff, int) else f"{diff:+.1f}"
        else:
            diff_str = ""
        print(f"  {name:<25} {str(old):>15} {str(new):>15} {diff_str:>15}")


if __name__ == "__main__":
    main()
