"""
TOP 20 SCORE - TRAILING STOP TEST
===================================
Basis: SL=1.5, TP=2.0, Trail=2.0, Risk=2.0%
Test: Full Close vs Partial Close + Trailing Stop

Partial=100%: Alles bei TP schliessen (kein Trailing)
Partial=50%:  50% bei TP, 50% trailing
Partial=30%:  30% bei TP, 70% trailing (mehr trailing)
Partial=0%:   Nichts bei TP, SL auf Breakeven, 100% trailing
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

# Fixed params from user choice
SL_ATR = 1.5
TP_ATR = 2.0
RISK_PCT = 0.02
MAX_DIST = 3.0


def backtest(prepared, all_dates, date_idx_maps, baseline, c1, volume, c2,
             trade_start, trade_end, trail_atr, partial_pct):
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
                        ns = close - cur_atr * trail_atr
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
                        ns = close + cur_atr * trail_atr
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
                    ns = close - cur_atr * trail_atr
                    if ns > trade.current_sl:
                        trade.current_sl = ns
                else:
                    if high >= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, 'trailing_stop', RISK_PCT, partial_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue
                    ns = close + cur_atr * trail_atr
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
            _close_remaining(trade, fd, fp, 'end_of_data', RISK_PCT, partial_pct)
        capital += capital * trade.total_pnl_percent
        trades.append(trade)

    return trades, eq, capital


def main():
    print("=" * 130)
    print("  TOP 20 SCORE - TRAILING STOP TEST")
    print("  ALMA(60) + CCI(20) + Stochastic(C2) + WAE | Same-bar")
    print("  SL=1.5 ATR, TP=2.0 ATR, Risk=2.0% | MaxDist=3.0")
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

    # =========================================================================
    # TEST 1: Partial % mit Trail=2.0 (fixed)
    # =========================================================================
    print(f"  === TEST 1: PARTIAL % (Trail=2.0 ATR fix) ===\n")

    header = (f"  {'Config':<35} | {'IS Tr':>5} {'IS WR':>6} {'IS PF':>6} {'IS CAGR':>8} {'IS DD':>7} | "
              f"{'OOS Tr':>6} {'OOS WR':>7} {'OOS PF':>7} {'OOS CAGR':>9} {'OOS DD':>7}")
    sep = (f"  {'-'*35} | {'-'*5} {'-'*6} {'-'*6} {'-'*8} {'-'*7} | "
           f"{'-'*6} {'-'*7} {'-'*7} {'-'*9} {'-'*7}")

    print(header)
    print(sep)

    partial_results = []
    for pct in [0.0, 0.3, 0.5, 0.7, 1.0]:
        if pct == 0.0:
            label = "0% bei TP (nur BE + Trail 100%)"
        elif pct == 1.0:
            label = "100% bei TP (KEIN Trailing)"
        else:
            label = f"{int(pct*100)}% bei TP, {int((1-pct)*100)}% trailing"

        is_t, is_eq, is_cap = backtest(prepared, all_dates, date_idx_maps,
                                        baseline, c1, volume, c2,
                                        IS_START, IS_END, 2.0, pct)
        oos_t, oos_eq, oos_cap = backtest(prepared, all_dates, date_idx_maps,
                                           baseline, c1, volume, c2,
                                           OOS_START, OOS_END, 2.0, pct)
        is_m = calc_metrics(is_t, is_eq, is_cap)
        oos_m = calc_metrics(oos_t, oos_eq, oos_cap)

        partial_results.append({
            'label': label, 'pct': pct,
            'is_tr': is_m['total_trades'], 'is_wr': is_m['win_rate'],
            'is_pf': is_m['profit_factor'], 'is_cagr': is_m['cagr'],
            'is_dd': is_m['max_drawdown'],
            'oos_tr': oos_m['total_trades'], 'oos_wr': oos_m['win_rate'],
            'oos_pf': oos_m['profit_factor'], 'oos_cagr': oos_m['cagr'],
            'oos_dd': oos_m['max_drawdown'],
        })

        marker = ' <<<' if pct == 1.0 else ''  # Mark current config
        print(f"  {label:<35} | "
              f"{is_m['total_trades']:>5} {is_m['win_rate']:>5.1f}% {is_m['profit_factor']:>6.2f} {is_m['cagr']:>7.1f}% {is_m['max_drawdown']:>6.1f}% | "
              f"{oos_m['total_trades']:>6} {oos_m['win_rate']:>6.1f}% {oos_m['profit_factor']:>7.2f} {oos_m['cagr']:>8.1f}% {oos_m['max_drawdown']:>6.1f}%{marker}")

    # =========================================================================
    # TEST 2: Trail-ATR Varianten fuer bestes Partial %
    # =========================================================================
    # Finde bestes Partial (ohne 1.0)
    trailing_opts = [r for r in partial_results if r['pct'] < 1.0]
    trailing_opts.sort(key=lambda x: x['oos_cagr'], reverse=True)
    best_partial = trailing_opts[0]['pct'] if trailing_opts else 0.5

    print(f"\n\n  === TEST 2: TRAIL-ATR VARIANTEN (Partial={int(best_partial*100)}%) ===\n")
    print(header)
    print(sep)

    trail_results = []
    for trail in [1.0, 1.5, 2.0, 2.5, 3.0, 3.5]:
        label = f"Partial={int(best_partial*100)}%, Trail={trail} ATR"

        is_t, is_eq, is_cap = backtest(prepared, all_dates, date_idx_maps,
                                        baseline, c1, volume, c2,
                                        IS_START, IS_END, trail, best_partial)
        oos_t, oos_eq, oos_cap = backtest(prepared, all_dates, date_idx_maps,
                                           baseline, c1, volume, c2,
                                           OOS_START, OOS_END, trail, best_partial)
        is_m = calc_metrics(is_t, is_eq, is_cap)
        oos_m = calc_metrics(oos_t, oos_eq, oos_cap)

        trail_results.append({
            'label': label, 'trail': trail,
            'is_tr': is_m['total_trades'], 'is_wr': is_m['win_rate'],
            'is_pf': is_m['profit_factor'], 'is_cagr': is_m['cagr'],
            'is_dd': is_m['max_drawdown'],
            'oos_tr': oos_m['total_trades'], 'oos_wr': oos_m['win_rate'],
            'oos_pf': oos_m['profit_factor'], 'oos_cagr': oos_m['cagr'],
            'oos_dd': oos_m['max_drawdown'],
        })

        print(f"  {label:<35} | "
              f"{is_m['total_trades']:>5} {is_m['win_rate']:>5.1f}% {is_m['profit_factor']:>6.2f} {is_m['cagr']:>7.1f}% {is_m['max_drawdown']:>6.1f}% | "
              f"{oos_m['total_trades']:>6} {oos_m['win_rate']:>6.1f}% {oos_m['profit_factor']:>7.2f} {oos_m['cagr']:>8.1f}% {oos_m['max_drawdown']:>6.1f}%")

    trail_results.sort(key=lambda x: x['oos_cagr'], reverse=True)
    best_trail = trail_results[0]['trail']

    # =========================================================================
    # TEST 3: Alle Partial x Trail Kombinationen
    # =========================================================================
    print(f"\n\n  === TEST 3: ALLE PARTIAL x TRAIL KOMBINATIONEN ===\n")
    print(header)
    print(sep)

    all_combos = []
    for pct in [0.0, 0.3, 0.5, 0.7]:
        for trail in [1.0, 1.5, 2.0, 2.5, 3.0]:
            label = f"P={int(pct*100)}% Tr={trail}"

            is_t, is_eq, is_cap = backtest(prepared, all_dates, date_idx_maps,
                                            baseline, c1, volume, c2,
                                            IS_START, IS_END, trail, pct)
            oos_t, oos_eq, oos_cap = backtest(prepared, all_dates, date_idx_maps,
                                               baseline, c1, volume, c2,
                                               OOS_START, OOS_END, trail, pct)
            is_m = calc_metrics(is_t, is_eq, is_cap)
            oos_m = calc_metrics(oos_t, oos_eq, oos_cap)

            all_combos.append({
                'label': label, 'pct': pct, 'trail': trail,
                'is_tr': is_m['total_trades'], 'is_wr': is_m['win_rate'],
                'is_pf': is_m['profit_factor'], 'is_cagr': is_m['cagr'],
                'is_dd': is_m['max_drawdown'],
                'oos_tr': oos_m['total_trades'], 'oos_wr': oos_m['win_rate'],
                'oos_pf': oos_m['profit_factor'], 'oos_cagr': oos_m['cagr'],
                'oos_dd': oos_m['max_drawdown'],
            })

    # Add 100% (no trailing) as reference
    ref = partial_results[-1]  # pct=1.0
    all_combos.append({
        'label': 'P=100% (kein Trail)', 'pct': 1.0, 'trail': 0,
        **{k: ref[k] for k in ref if k not in ['label', 'pct']}
    })

    all_combos.sort(key=lambda x: x['oos_cagr'], reverse=True)

    for i, r in enumerate(all_combos):
        marker = ' <<<' if r['pct'] == 1.0 else ''
        if i == 0:
            marker = ' <<< BEST'
        print(f"  {r['label']:<35} | "
              f"{r['is_tr']:>5} {r['is_wr']:>5.1f}% {r['is_pf']:>6.2f} {r['is_cagr']:>7.1f}% {r['is_dd']:>6.1f}% | "
              f"{r['oos_tr']:>6} {r['oos_wr']:>6.1f}% {r['oos_pf']:>7.2f} {r['oos_cagr']:>8.1f}% {r['oos_dd']:>6.1f}%{marker}")

    # Summary
    best = all_combos[0]
    ref_100 = [r for r in all_combos if r['pct'] == 1.0][0]

    print(f"\n\n  {'='*100}")
    print(f"  VERGLEICH: Full Close vs Bester Trailing")
    print(f"  {'='*100}")
    print(f"\n  Aktuell (100% bei TP, kein Trailing):")
    print(f"    IS:  CAGR={ref_100['is_cagr']:.1f}%, DD={ref_100['is_dd']:.1f}%, WR={ref_100['is_wr']:.1f}%, PF={ref_100['is_pf']:.2f}, Trades={ref_100['is_tr']}")
    print(f"    OOS: CAGR={ref_100['oos_cagr']:.1f}%, DD={ref_100['oos_dd']:.1f}%, WR={ref_100['oos_wr']:.1f}%, PF={ref_100['oos_pf']:.2f}, Trades={ref_100['oos_tr']}")

    print(f"\n  Bester Trailing ({best['label']}):")
    print(f"    IS:  CAGR={best['is_cagr']:.1f}%, DD={best['is_dd']:.1f}%, WR={best['is_wr']:.1f}%, PF={best['is_pf']:.2f}, Trades={best['is_tr']}")
    print(f"    OOS: CAGR={best['oos_cagr']:.1f}%, DD={best['oos_dd']:.1f}%, WR={best['oos_wr']:.1f}%, PF={best['oos_pf']:.2f}, Trades={best['oos_tr']}")

    diff = best['oos_cagr'] - ref_100['oos_cagr']
    print(f"\n  Differenz OOS CAGR: {diff:+.1f}%")
    diff_dd = best['oos_dd'] - ref_100['oos_dd']
    print(f"  Differenz OOS DD:   {diff_dd:+.1f}%")


if __name__ == "__main__":
    main()
