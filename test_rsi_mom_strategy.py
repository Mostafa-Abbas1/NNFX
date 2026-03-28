"""
RSI+MOMENTUM STRATEGIE - IS/OOS TEST
======================================
ALMA(50) + RSI(14)[55/45] + Momentum(10) + WAE
Pending Signal Entry | 2% Risk | SL 1.75 ATR | TP 2.0 ATR | Trail 2.0 ATR
Warmup-Fix: Indikatoren auf ALLEN Daten berechnet.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np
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

ALL_28_PAIRS = sorted([
    "EURUSD", "GBPUSD", "AUDUSD", "NZDUSD", "USDCAD", "USDCHF", "USDJPY",
    "EURGBP", "EURAUD", "EURNZD", "EURCAD", "EURCHF", "EURJPY",
    "GBPAUD", "GBPNZD", "GBPCAD", "GBPCHF", "GBPJPY",
    "AUDNZD", "AUDCAD", "AUDCHF", "AUDJPY",
    "NZDCAD", "NZDCHF", "NZDJPY",
    "CADCHF", "CADJPY", "CHFJPY",
])

ORIGINAL_14 = sorted(['NZDJPY', 'AUDNZD', 'NZDCAD', 'GBPJPY', 'EURCHF',
                       'GBPUSD', 'AUDCAD', 'CADJPY', 'CHFJPY', 'GBPNZD',
                       'AUDUSD', 'EURGBP', 'EURNZD', 'USDJPY'])

# Strategy Parameters
RSI_PERIOD = 14
RSI_LONG = 55
RSI_SHORT = 45
MOM_PERIOD = 10
RISK_PCT = 0.02
SL_ATR = 1.75
TP_ATR = 2.0
TRAIL_ATR = 2.0
MAX_DIST = 2.5


def backtest(prepared, all_dates, date_idx_maps, baseline, volume,
             trade_start, trade_end):
    """RSI+Momentum Strategie mit Pending Signal Entry."""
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

        # --- ENTRY: Pending Signal (ALMA Cross -> warte auf RSI+Mom+WAE) ---
        for pair in prepared:
            if pair in open_t:
                pending.pop(pair, None)
                continue
            dim = date_idx_maps[pair]
            if date not in dim:
                continue
            idx = dim[date]
            df = prepared[pair]

            # ALMA Cross setzt Pending Signal (auch vor Trade-Periode)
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

            # Nur in Trade-Periode Trades oeffnen
            if date < ts or date > te:
                continue
            if date.dayofweek == 4:
                continue

            # RSI Confirmation
            rsi_v = df['rsi'].iat[idx]
            if rsi_v != rsi_v:
                continue
            if d == Signal.LONG and rsi_v <= RSI_LONG:
                continue
            if d == Signal.SHORT and rsi_v >= RSI_SHORT:
                continue

            # Momentum Confirmation
            mom_v = df['momentum'].iat[idx]
            if mom_v != mom_v:
                continue
            if d == Signal.LONG and mom_v <= 0:
                continue
            if d == Signal.SHORT and mom_v >= 0:
                continue

            # WAE Volume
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
    print("=" * 110)
    print("  RSI+MOMENTUM STRATEGIE - ALLE 28 PAARE IS/OOS")
    print("  ALMA(50) + RSI(14)[55/45] + Momentum(10) + WAE")
    print("  Pending Signal Entry | 2% Risk | SL 1.75 ATR | TP 2.0 ATR | Trail 2.0 ATR")
    print("  Warmup-Fix: Indikatoren auf ALLEN Daten berechnet")
    print("=" * 110)

    print("\n  Lade Daten...")
    all_pairs = load_all_pairs('data')

    baseline = BASELINES['alma'](period=50)
    volume = VOLUME_INDICATORS['wae']()

    # Prepare with warmup fix
    prepared = {}
    date_idx_maps = {}
    for pair in ALL_28_PAIRS:
        if pair not in all_pairs:
            continue
        df = all_pairs[pair].copy()
        df['atr'] = calculate_atr(df, config.ATR_PERIOD)
        df = baseline.calculate(df)
        df = volume.calculate(df)
        df['rsi'] = calculate_rsi(df['close'], RSI_PERIOD)
        df['momentum'] = df['close'] - df['close'].shift(MOM_PERIOD)
        prepared[pair] = df
        date_idx_maps[pair] = {d: i for i, d in enumerate(df.index)}

    all_dates = sorted(set().union(*[set(df.index.tolist()) for df in prepared.values()]))

    # Per-pair results
    print(f"\n  {'Pair':<10} {'14?':>3} | {'IS Tr':>5} {'IS WR':>6} {'IS PF':>6} {'IS CAGR':>8} {'IS DD':>7} | "
          f"{'OOS Tr':>6} {'OOS WR':>7} {'OOS PF':>7} {'OOS CAGR':>9} {'OOS DD':>7}")
    print(f"  {'-'*10} {'---':>3} | {'-'*5} {'-'*6} {'-'*6} {'-'*8} {'-'*7} | "
          f"{'-'*6} {'-'*7} {'-'*7} {'-'*9} {'-'*7}")

    pair_results = []
    for pair in ALL_28_PAIRS:
        if pair not in prepared:
            continue
        pp = {pair: prepared[pair]}
        pd_map = {pair: date_idx_maps[pair]}

        is_t, is_eq, is_cap = backtest(pp, all_dates, pd_map, baseline, volume, IS_START, IS_END)
        oos_t, oos_eq, oos_cap = backtest(pp, all_dates, pd_map, baseline, volume, OOS_START, OOS_END)

        is_m = calc_metrics(is_t, is_eq, is_cap)
        oos_m = calc_metrics(oos_t, oos_eq, oos_cap)

        in14 = 'x' if pair in ORIGINAL_14 else ' '
        pair_results.append({
            'pair': pair, 'in14': pair in ORIGINAL_14,
            'is_tr': is_m['total_trades'], 'is_wr': is_m['win_rate'],
            'is_pf': is_m['profit_factor'], 'is_cagr': is_m['cagr'],
            'is_dd': is_m['max_drawdown'],
            'oos_tr': oos_m['total_trades'], 'oos_wr': oos_m['win_rate'],
            'oos_pf': oos_m['profit_factor'], 'oos_cagr': oos_m['cagr'],
            'oos_dd': oos_m['max_drawdown'],
        })

        oos_mark = '+' if oos_m['cagr'] > 0 else ' '
        print(f"  {pair:<10}  {in14}  | {is_m['total_trades']:>5} {is_m['win_rate']:>5.1f}% {is_m['profit_factor']:>6.2f} "
              f"{is_m['cagr']:>7.1f}% {is_m['max_drawdown']:>6.1f}% | "
              f"{oos_m['total_trades']:>6} {oos_m['win_rate']:>6.1f}% {oos_m['profit_factor']:>7.2f} "
              f"{oos_m['cagr']:>8.1f}% {oos_m['max_drawdown']:>6.1f}% {oos_mark}")

    # Ranking
    pair_results.sort(key=lambda x: x['oos_cagr'], reverse=True)
    oos_pos = [r for r in pair_results if r['oos_cagr'] > 0]
    oos_neg = [r for r in pair_results if r['oos_cagr'] <= 0]

    print(f"\n  Ranking nach OOS CAGR:")
    print(f"  {'#':>2} {'Pair':<10} {'14?':>3} | {'IS CAGR':>8} {'IS PF':>6} | {'OOS CAGR':>9} {'OOS PF':>7} {'OOS DD':>7}")
    print(f"  -- {'-'*10} --- | {'-'*8} {'-'*6} | {'-'*9} {'-'*7} {'-'*7}")
    for i, r in enumerate(pair_results, 1):
        in14 = 'x' if r['in14'] else ' '
        marker = ' +' if r['oos_cagr'] > 0 else ''
        print(f"  {i:>2} {r['pair']:<10}  {in14}  | {r['is_cagr']:>7.1f}% {r['is_pf']:>6.2f} | "
              f"{r['oos_cagr']:>8.1f}% {r['oos_pf']:>7.2f} {r['oos_dd']:>6.1f}%{marker}")

    print(f"\n  OOS positiv: {len(oos_pos)}, OOS negativ: {len(oos_neg)}")

    # Portfolio Tests
    print(f"\n\n  === PORTFOLIO TESTS ===")

    portfolios = {
        'Alle 28': [r['pair'] for r in pair_results],
        'Original 14': ORIGINAL_14,
        'OOS+ Paare': [r['pair'] for r in oos_pos],
    }

    for name, pairs in portfolios.items():
        fp = {p: prepared[p] for p in pairs if p in prepared}
        fd = {p: date_idx_maps[p] for p in pairs if p in date_idx_maps}

        is_t, is_eq, is_cap = backtest(fp, all_dates, fd, baseline, volume, IS_START, IS_END)
        oos_t, oos_eq, oos_cap = backtest(fp, all_dates, fd, baseline, volume, OOS_START, OOS_END)

        is_m = calc_metrics(is_t, is_eq, is_cap)
        oos_m = calc_metrics(oos_t, oos_eq, oos_cap)

        print(f"  {name:<15} ({len(pairs):>2}): IS CAGR={is_m['cagr']:>5.1f}%, DD={is_m['max_drawdown']:>6.1f}%, "
              f"PF={is_m['profit_factor']:.2f} | OOS CAGR={oos_m['cagr']:>5.1f}%, DD={oos_m['max_drawdown']:>6.1f}%, "
              f"PF={oos_m['profit_factor']:.2f}, WR={oos_m['win_rate']:.1f}%")


if __name__ == "__main__":
    main()
