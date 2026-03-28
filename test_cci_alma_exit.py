"""
SAME-BAR + CCI + ALMA EXIT TEST
=================================
Strategie: ALMA(50) + CCI(20) + WAE, Same-bar Entry
NEU: ALMA Exit - Long schliessen wenn Close < ALMA, Short wenn Close > ALMA
Risk: SL=2.5 ATR, TP=1.5 ATR, Trail=2.5 ATR, Risk=1.5%
Warmup-Fix: Indikatoren auf ALLEN Daten berechnet.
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

ALL_28_PAIRS = sorted([
    "EURUSD", "GBPUSD", "AUDUSD", "NZDUSD", "USDCAD", "USDCHF", "USDJPY",
    "EURGBP", "EURAUD", "EURNZD", "EURCAD", "EURCHF", "EURJPY",
    "GBPAUD", "GBPNZD", "GBPCAD", "GBPCHF", "GBPJPY",
    "AUDNZD", "AUDCAD", "AUDCHF", "AUDJPY",
    "NZDCAD", "NZDCHF", "NZDJPY",
    "CADCHF", "CADJPY", "CHFJPY",
])

MAX_DIST = 2.5


def backtest(prepared, all_dates, date_idx_maps, baseline, c1, volume,
             trade_start, trade_end,
             sl_atr, tp_atr, trail_atr, risk_pct, use_alma_exit=False):
    """Backtest mit optionalem ALMA Exit."""
    partial_pct = 0.5
    capital = config.INITIAL_CAPITAL
    ts = pd.Timestamp(trade_start)
    te = pd.Timestamp(trade_end)

    trades = []
    eq = []
    open_t = {}

    for date in all_dates:
        if date < ts or date > te:
            continue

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
                    # SL Check (intrabar)
                    if low <= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, 'stop_loss', risk_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue
                    # TP Check (intrabar)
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
                else:  # SHORT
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
                    # ALMA Exit auch nach Partial
                    if use_alma_exit:
                        alma_val = baseline.get_baseline_value(df, idx)
                        if alma_val == alma_val and close < alma_val:
                            _close_remaining(trade, date, close, 'alma_exit', risk_pct, partial_pct)
                            capital += capital * trade.total_pnl_percent
                            trades.append(trade)
                            del open_t[pair]
                            continue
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
                    # ALMA Exit auch nach Partial
                    if use_alma_exit:
                        alma_val = baseline.get_baseline_value(df, idx)
                        if alma_val == alma_val and close > alma_val:
                            _close_remaining(trade, date, close, 'alma_exit', risk_pct, partial_pct)
                            capital += capital * trade.total_pnl_percent
                            trades.append(trade)
                            del open_t[pair]
                            continue

        # --- ENTRY: Same-bar (ALMA Cross + CCI + WAE am selben Tag) ---
        for pair in prepared:
            if pair in open_t:
                continue
            dim = date_idx_maps[pair]
            if date not in dim:
                continue
            idx = dim[date]
            if idx < 50:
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
            _close_remaining(trade, fd, fp, 'end_of_data', risk_pct, partial_pct)
        capital += capital * trade.total_pnl_percent
        trades.append(trade)

    return trades, eq, capital


def main():
    print("=" * 120)
    print("  SAME-BAR + CCI + ALMA EXIT TEST")
    print("  ALMA(50) + CCI(20) + WAE | Same-bar Entry")
    print("  NEU: ALMA Exit NUR NACH PARTIAL CLOSE (Long: Close < ALMA | Short: Close > ALMA)")
    print("=" * 120)

    print("\n  Lade Daten...")
    all_pairs = load_all_pairs('data')

    baseline = BASELINES['alma'](period=50)
    c1 = CONFIRMATIONS['cci'](period=20)
    volume = VOLUME_INDICATORS['wae']()

    prepared = {}
    date_idx_maps = {}
    for pair in ALL_28_PAIRS:
        if pair not in all_pairs:
            continue
        df = all_pairs[pair].copy()
        df['atr'] = calculate_atr(df, config.ATR_PERIOD)
        df = baseline.calculate(df)
        df = c1.calculate(df)
        df = volume.calculate(df)
        prepared[pair] = df
        date_idx_maps[pair] = {d: i for i, d in enumerate(df.index)}

    all_dates = sorted(set().union(*[set(df.index.tolist()) for df in prepared.values()]))
    print(f"  {len(prepared)} Paare, {len(all_dates)} Dates")

    # =========================================================================
    # TEIL 1: Vergleich OHNE vs MIT ALMA Exit (verschiedene Risk-Params)
    # =========================================================================
    print(f"\n\n  === TEIL 1: ALMA EXIT VERGLEICH ===")

    configs = [
        ('Best Grid',      2.5, 1.5, 2.5, 0.015),
        ('Moderate',       2.0, 2.0, 2.0, 0.015),
        ('Original',       1.5, 2.0, 2.0, 0.015),
        ('Tight SL',       1.5, 1.5, 1.5, 0.02),
        ('Wide + 2%',      2.5, 1.5, 2.5, 0.02),
    ]

    print(f"\n  {'Config':<15} {'Exit':>8} | {'IS Tr':>5} {'IS WR':>6} {'IS PF':>6} {'IS CAGR':>8} {'IS DD':>7} | "
          f"{'OOS Tr':>6} {'OOS WR':>7} {'OOS PF':>7} {'OOS CAGR':>9} {'OOS DD':>7}")
    print(f"  {'-'*15} {'-'*8} | {'-'*5} {'-'*6} {'-'*6} {'-'*8} {'-'*7} | "
          f"{'-'*6} {'-'*7} {'-'*7} {'-'*9} {'-'*7}")

    all_results = []
    for name, sl, tp, trail, risk in configs:
        for use_exit in [False, True]:
            exit_label = 'ALMA' if use_exit else 'None'

            is_t, is_eq, is_cap = backtest(
                prepared, all_dates, date_idx_maps, baseline, c1, volume,
                IS_START, IS_END, sl, tp, trail, risk, use_exit)
            oos_t, oos_eq, oos_cap = backtest(
                prepared, all_dates, date_idx_maps, baseline, c1, volume,
                OOS_START, OOS_END, sl, tp, trail, risk, use_exit)

            is_m = calc_metrics(is_t, is_eq, is_cap)
            oos_m = calc_metrics(oos_t, oos_eq, oos_cap)

            r = {
                'name': name, 'exit': exit_label, 'use_exit': use_exit,
                'sl': sl, 'tp': tp, 'trail': trail, 'risk': risk,
                'is_tr': is_m['total_trades'], 'is_wr': is_m['win_rate'],
                'is_pf': is_m['profit_factor'], 'is_cagr': is_m['cagr'],
                'is_dd': is_m['max_drawdown'],
                'oos_tr': oos_m['total_trades'], 'oos_wr': oos_m['win_rate'],
                'oos_pf': oos_m['profit_factor'], 'oos_cagr': oos_m['cagr'],
                'oos_dd': oos_m['max_drawdown'],
            }
            all_results.append(r)

            print(f"  {name:<15} {exit_label:>8} | "
                  f"{r['is_tr']:>5} {r['is_wr']:>5.1f}% {r['is_pf']:>6.2f} {r['is_cagr']:>7.1f}% {r['is_dd']:>6.1f}% | "
                  f"{r['oos_tr']:>6} {r['oos_wr']:>6.1f}% {r['oos_pf']:>7.2f} {r['oos_cagr']:>8.1f}% {r['oos_dd']:>6.1f}%")

    # Ranking
    all_results.sort(key=lambda x: x['oos_cagr'], reverse=True)
    print(f"\n  Ranking nach OOS CAGR:")
    for i, r in enumerate(all_results, 1):
        marker = ' <<<' if i == 1 else ''
        print(f"  {i:>2}. {r['name']:<15} Exit={r['exit']:<5} SL={r['sl']:.1f} TP={r['tp']:.1f} Trl={r['trail']:.1f} R={r['risk']*100:.1f}% "
              f"| IS={r['is_cagr']:>5.1f}% | OOS={r['oos_cagr']:>5.1f}% DD={r['oos_dd']:>5.1f}% WR={r['oos_wr']:.1f}%{marker}")

    # =========================================================================
    # TEIL 2: Beste Kombi - Pro-Paar Analyse
    # =========================================================================
    best = all_results[0]
    print(f"\n\n  === TEIL 2: PRO-PAAR MIT BESTER KOMBI ===")
    print(f"  {best['name']}, Exit={best['exit']}, SL={best['sl']}, TP={best['tp']}, Trail={best['trail']}, Risk={best['risk']*100:.1f}%")

    print(f"\n  {'Pair':<10} | {'IS Tr':>5} {'IS WR':>6} {'IS CAGR':>8} {'IS DD':>7} | "
          f"{'OOS Tr':>6} {'OOS WR':>7} {'OOS CAGR':>9} {'OOS DD':>7}")
    print(f"  {'-'*10} | {'-'*5} {'-'*6} {'-'*8} {'-'*7} | "
          f"{'-'*6} {'-'*7} {'-'*9} {'-'*7}")

    pair_results = []
    for pair in ALL_28_PAIRS:
        if pair not in prepared:
            continue
        pp = {pair: prepared[pair]}
        pd_m = {pair: date_idx_maps[pair]}

        is_t, is_eq, is_cap = backtest(
            pp, all_dates, pd_m, baseline, c1, volume,
            IS_START, IS_END, best['sl'], best['tp'], best['trail'], best['risk'], best['use_exit'])
        oos_t, oos_eq, oos_cap = backtest(
            pp, all_dates, pd_m, baseline, c1, volume,
            OOS_START, OOS_END, best['sl'], best['tp'], best['trail'], best['risk'], best['use_exit'])

        is_m = calc_metrics(is_t, is_eq, is_cap)
        oos_m = calc_metrics(oos_t, oos_eq, oos_cap)

        pair_results.append({
            'pair': pair,
            'is_tr': is_m['total_trades'], 'is_wr': is_m['win_rate'],
            'is_cagr': is_m['cagr'], 'is_pf': is_m['profit_factor'],
            'is_dd': is_m['max_drawdown'],
            'oos_tr': oos_m['total_trades'], 'oos_wr': oos_m['win_rate'],
            'oos_cagr': oos_m['cagr'], 'oos_pf': oos_m['profit_factor'],
            'oos_dd': oos_m['max_drawdown'],
        })

        oos_mark = '+' if oos_m['cagr'] > 0 else ' '
        print(f"  {pair:<10} | {is_m['total_trades']:>5} {is_m['win_rate']:>5.1f}% {is_m['cagr']:>7.1f}% {is_m['max_drawdown']:>6.1f}% | "
              f"{oos_m['total_trades']:>6} {oos_m['win_rate']:>6.1f}% {oos_m['cagr']:>8.1f}% {oos_m['max_drawdown']:>6.1f}% {oos_mark}")

    pair_results.sort(key=lambda x: x['oos_cagr'], reverse=True)
    oos_pos = [r for r in pair_results if r['oos_cagr'] > 0]
    oos_neg = [r for r in pair_results if r['oos_cagr'] <= 0]
    print(f"\n  OOS+: {len(oos_pos)}, OOS-: {len(oos_neg)}")
    print(f"  OOS+ Paare: {', '.join(r['pair'] for r in oos_pos)}")

    # =========================================================================
    # TEIL 3: Paar-Eliminierung
    # =========================================================================
    print(f"\n\n  === TEIL 3: PAAR-ELIMINIERUNG ===")

    filter_a = [p['pair'] for p in pair_results if p['is_cagr'] > 0]
    filter_b = [p['pair'] for p in pair_results if p['is_cagr'] > 0 and p['is_pf'] >= 1.05]
    filter_c = [p['pair'] for p in pair_results if p['is_cagr'] >= 0.5 and p['is_pf'] >= 1.10]

    filters = {
        'ALL': ('Alle 28', ALL_28_PAIRS),
        'A': (f'IS CAGR>0 ({len(filter_a)})', filter_a),
        'B': (f'IS CAGR>0 + PF>=1.05 ({len(filter_b)})', filter_b),
        'C': (f'IS CAGR>=0.5 + PF>=1.10 ({len(filter_c)})', filter_c),
    }

    print(f"  {'Filter':<5} {'Kriterien':<30} {'N':>3} | {'IS CAGR':>8} {'IS DD':>7} | "
          f"{'OOS CAGR':>9} {'OOS DD':>7} {'OOS PF':>7} {'OOS WR':>7}")
    print(f"  {'-'*5} {'-'*30} {'-'*3} | {'-'*8} {'-'*7} | "
          f"{'-'*9} {'-'*7} {'-'*7} {'-'*7}")

    for fname, (desc, pairs) in filters.items():
        if not pairs:
            continue
        fp = {p: prepared[p] for p in pairs if p in prepared}
        fd = {p: date_idx_maps[p] for p in pairs if p in date_idx_maps}

        is_t, is_eq, is_cap = backtest(
            fp, all_dates, fd, baseline, c1, volume,
            IS_START, IS_END, best['sl'], best['tp'], best['trail'], best['risk'], best['use_exit'])
        oos_t, oos_eq, oos_cap = backtest(
            fp, all_dates, fd, baseline, c1, volume,
            OOS_START, OOS_END, best['sl'], best['tp'], best['trail'], best['risk'], best['use_exit'])

        is_m = calc_metrics(is_t, is_eq, is_cap)
        oos_m = calc_metrics(oos_t, oos_eq, oos_cap)

        print(f"  {fname:<5} {desc:<30} {len(pairs):>3} | "
              f"{is_m['cagr']:>7.1f}% {is_m['max_drawdown']:>6.1f}% | "
              f"{oos_m['cagr']:>8.1f}% {oos_m['max_drawdown']:>6.1f}% {oos_m['profit_factor']:>7.2f} {oos_m['win_rate']:>6.1f}%")
        print(f"        Paare: {', '.join(sorted(pairs))}")


if __name__ == "__main__":
    main()
