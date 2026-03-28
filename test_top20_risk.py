"""
TOP 20 SCORE - Risk-Optimierung
================================
ALMA(60) + CCI(20) + Stochastic(C2) + WAE | Same-bar | Full Close
Teste verschiedene Risk-Parameter auf den Top 20 Score Paaren.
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

# Top 20 Score Paare
TOP_20 = sorted([
    "GBPJPY", "AUDNZD", "USDCHF", "EURAUD", "NZDCAD", "NZDJPY", "AUDJPY",
    "AUDUSD", "GBPCAD", "NZDUSD", "CADJPY", "AUDCAD", "USDCAD", "EURNZD",
    "EURCAD", "GBPNZD", "EURGBP", "CADCHF", "GBPCHF", "EURUSD",
])

MAX_DIST = 3.0
PARTIAL_PCT = 1.0


def backtest(prepared, all_dates, date_idx_maps, baseline, c1, volume, c2,
             trade_start, trade_end, sl_atr, tp_atr, trail_atr, risk_pct):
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
                        _close_trade(trade, date, trade.current_sl, 'stop_loss', risk_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue
                    tp = trade.entry_price + trade.atr_at_entry * tp_atr
                    if high >= tp:
                        sl_d = abs(trade.entry_price - trade.initial_sl)
                        r = (tp - trade.entry_price) / sl_d if sl_d > 0 else 0
                        trade.partial_pnl_percent = risk_pct * r * PARTIAL_PCT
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
                        trade.partial_pnl_percent = risk_pct * r * PARTIAL_PCT
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL
                        ns = close + cur_atr * trail_atr
                        if ns < trade.current_sl:
                            trade.current_sl = ns

            elif trade.state == TradeState.PARTIAL:
                if trade.direction == Signal.LONG:
                    if low <= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, 'trailing_stop', risk_pct, PARTIAL_PCT)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue
                    ns = close - cur_atr * trail_atr
                    if ns > trade.current_sl:
                        trade.current_sl = ns
                else:
                    if high >= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, 'trailing_stop', risk_pct, PARTIAL_PCT)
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
            sl = cp - atr * sl_atr if bs == Signal.LONG else cp + atr * sl_atr
            open_t[pair] = Trade(pair=pair, entry_date=date, entry_price=cp,
                                  direction=bs, initial_sl=sl, atr_at_entry=atr)

        eq.append({'date': date, 'equity': capital})

    for pair, trade in open_t.items():
        df = prepared[pair]
        fp = df['close'].iloc[-1]
        fd = df.index[-1]
        if trade.state == TradeState.OPEN:
            _close_trade(trade, fd, fp, 'end_of_data', risk_pct)
        else:
            _close_remaining(trade, fd, fp, 'end_of_data', risk_pct, PARTIAL_PCT)
        capital += capital * trade.total_pnl_percent
        trades.append(trade)

    return trades, eq, capital


def main():
    print("=" * 130)
    print("  TOP 20 SCORE - RISK-OPTIMIERUNG")
    print("  ALMA(60) + CCI(20) + Stochastic(C2) + WAE | Same-bar | Full Close | MaxDist=3.0")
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
    # RISK-GRID
    # =========================================================================
    print(f"  === RISK-OPTIMIERUNG auf Top 20 Score Paaren ===\n")

    risk_results = []
    for sl in [1.5, 2.0, 2.5, 3.0]:
        for tp in [1.0, 1.5, 2.0, 2.5]:
            for trail in [1.5, 2.0, 2.5, 3.0]:
                for risk in [0.015, 0.02, 0.025, 0.03]:
                    is_t, is_eq, is_cap = backtest(prepared, all_dates, date_idx_maps,
                                                    baseline, c1, volume, c2,
                                                    IS_START, IS_END, sl, tp, trail, risk)
                    oos_t, oos_eq, oos_cap = backtest(prepared, all_dates, date_idx_maps,
                                                       baseline, c1, volume, c2,
                                                       OOS_START, OOS_END, sl, tp, trail, risk)
                    is_m = calc_metrics(is_t, is_eq, is_cap)
                    oos_m = calc_metrics(oos_t, oos_eq, oos_cap)

                    risk_results.append({
                        'label': f'SL={sl} TP={tp} Tr={trail} R={risk*100:.1f}%',
                        'sl': sl, 'tp': tp, 'trail': trail, 'risk': risk,
                        'is_tr': is_m['total_trades'], 'is_wr': is_m['win_rate'],
                        'is_pf': is_m['profit_factor'], 'is_cagr': is_m['cagr'],
                        'is_dd': is_m['max_drawdown'],
                        'oos_tr': oos_m['total_trades'], 'oos_wr': oos_m['win_rate'],
                        'oos_pf': oos_m['profit_factor'], 'oos_cagr': oos_m['cagr'],
                        'oos_dd': oos_m['max_drawdown'],
                    })

    print(f"  {len(risk_results)} Kombinationen getestet.\n")

    # Sort by OOS CAGR
    risk_results.sort(key=lambda x: x['oos_cagr'], reverse=True)

    print(f"  Top 25 nach OOS CAGR:")
    print(f"  {'#':>2} {'Config':<32} | {'IS Tr':>5} {'IS WR':>6} {'IS PF':>6} {'IS CAGR':>8} {'IS DD':>7} | "
          f"{'OOS Tr':>6} {'OOS WR':>7} {'OOS PF':>7} {'OOS CAGR':>9} {'OOS DD':>7}")
    print(f"  -- {'-'*32} | {'-'*5} {'-'*6} {'-'*6} {'-'*8} {'-'*7} | "
          f"{'-'*6} {'-'*7} {'-'*7} {'-'*9} {'-'*7}")
    for i, r in enumerate(risk_results[:25], 1):
        print(f"  {i:>2} {r['label']:<32} | "
              f"{r['is_tr']:>5} {r['is_wr']:>5.1f}% {r['is_pf']:>6.2f} {r['is_cagr']:>7.1f}% {r['is_dd']:>6.1f}% | "
              f"{r['oos_tr']:>6} {r['oos_wr']:>6.1f}% {r['oos_pf']:>7.2f} {r['oos_cagr']:>8.1f}% {r['oos_dd']:>6.1f}%")

    # By DD categories
    for dd_limit, label in [(-40, "DD > -40%"), (-50, "DD > -50%"), (-60, "DD > -60%")]:
        filtered = [r for r in risk_results if r['oos_dd'] > dd_limit]
        if not filtered:
            continue
        filtered.sort(key=lambda x: x['oos_cagr'], reverse=True)
        print(f"\n  Top 10 mit {label}:")
        print(f"  {'#':>2} {'Config':<32} | {'IS Tr':>5} {'IS WR':>6} {'IS PF':>6} {'IS CAGR':>8} {'IS DD':>7} | "
              f"{'OOS Tr':>6} {'OOS WR':>7} {'OOS PF':>7} {'OOS CAGR':>9} {'OOS DD':>7}")
        print(f"  -- {'-'*32} | {'-'*5} {'-'*6} {'-'*6} {'-'*8} {'-'*7} | "
              f"{'-'*6} {'-'*7} {'-'*7} {'-'*9} {'-'*7}")
        for i, r in enumerate(filtered[:10], 1):
            print(f"  {i:>2} {r['label']:<32} | "
                  f"{r['is_tr']:>5} {r['is_wr']:>5.1f}% {r['is_pf']:>6.2f} {r['is_cagr']:>7.1f}% {r['is_dd']:>6.1f}% | "
                  f"{r['oos_tr']:>6} {r['oos_wr']:>6.1f}% {r['oos_pf']:>7.2f} {r['oos_cagr']:>8.1f}% {r['oos_dd']:>6.1f}%")

    # Summary for key risk levels
    print(f"\n\n  === ZUSAMMENFASSUNG: Vergleich Risk-Level ===\n")
    for risk in [0.015, 0.02, 0.025, 0.03]:
        subset = [r for r in risk_results if r['risk'] == risk]
        subset.sort(key=lambda x: x['oos_cagr'], reverse=True)
        best = subset[0]
        print(f"  Risk={risk*100:.1f}% Bester: {best['label']}")
        print(f"    IS:  CAGR={best['is_cagr']:.1f}%, DD={best['is_dd']:.1f}%, WR={best['is_wr']:.1f}%, PF={best['is_pf']:.2f}, Trades={best['is_tr']}")
        print(f"    OOS: CAGR={best['oos_cagr']:.1f}%, DD={best['oos_dd']:.1f}%, WR={best['oos_wr']:.1f}%, PF={best['oos_pf']:.2f}, Trades={best['oos_tr']}")
        print()


if __name__ == "__main__":
    main()
