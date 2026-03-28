"""
TOP 20 - SL OPTIMIERUNG (niedrigere SL Werte)
================================================
Basis: ALMA(70) + CCI(20) + Stochastic(14,3,5) + WAE
TP=2.0, Risk=2.0%, DD-Throttle mild, Pending(7d), Full Close, MaxDist=3.0

Teste SL von 0.75 bis 2.0 ATR in 0.25er Schritten.
Auch TP variieren um bestes SL/TP Verhaeltnis zu finden.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np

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

BASE_RISK = 0.02
MAX_DIST = 3.0
PENDING_WINDOW = 7
DD_THRESHOLDS = [(-0.15, 0.75), (-0.25, 0.50), (-0.40, 0.25)]


def backtest(prepared, all_dates, date_idx_maps, baseline, c1, volume, c2,
             trade_start, trade_end, sl_atr, tp_atr):
    capital = config.INITIAL_CAPITAL
    peak_equity = capital
    ts = pd.Timestamp(trade_start)
    te = pd.Timestamp(trade_end)
    trades = []
    eq = []
    open_t = {}
    pending = {}

    def get_risk():
        dd = (capital - peak_equity) / peak_equity if peak_equity > 0 else 0
        risk = BASE_RISK
        for dd_level, risk_scale in DD_THRESHOLDS:
            if dd < dd_level:
                risk = BASE_RISK * risk_scale
                break
        return risk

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
                        _close_trade(trade, date, trade.current_sl, 'stop_loss', trade.risk_used)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue
                    tp = trade.entry_price + trade.atr_at_entry * tp_atr
                    if high >= tp:
                        sl_d = abs(trade.entry_price - trade.initial_sl)
                        r = (tp - trade.entry_price) / sl_d if sl_d > 0 else 0
                        trade.partial_pnl_percent = trade.risk_used * r * 1.0
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL
                else:
                    if high >= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, 'stop_loss', trade.risk_used)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue
                    tp = trade.entry_price - trade.atr_at_entry * tp_atr
                    if low <= tp:
                        sl_d = abs(trade.entry_price - trade.initial_sl)
                        r = (trade.entry_price - tp) / sl_d if sl_d > 0 else 0
                        trade.partial_pnl_percent = trade.risk_used * r * 1.0
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL

            elif trade.state == TradeState.PARTIAL:
                if trade.direction == Signal.LONG:
                    if low <= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue
                    ns = close - cur_atr * 2.0
                    if ns > trade.current_sl:
                        trade.current_sl = ns
                else:
                    if high >= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue
                    ns = close + cur_atr * 2.0
                    if ns < trade.current_sl:
                        trade.current_sl = ns

        if capital > peak_equity:
            peak_equity = capital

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
            if bs != Signal.NEUTRAL:
                pending[pair] = (bs, PENDING_WINDOW)

            if pair not in pending:
                continue
            p_dir, p_days = pending[pair]
            if p_days <= 0:
                del pending[pair]
                continue

            cp = df['close'].iat[idx]
            bv = baseline.get_baseline_value(df, idx)
            if bv != bv:
                continue
            if p_dir == Signal.LONG and cp <= bv:
                del pending[pair]
                continue
            if p_dir == Signal.SHORT and cp >= bv:
                del pending[pair]
                continue

            c1_sig = c1.get_signal(df, idx)
            if c1_sig != p_dir:
                pending[pair] = (p_dir, p_days - 1)
                continue
            c2_sig = c2.get_signal(df, idx)
            if c2_sig != p_dir:
                pending[pair] = (p_dir, p_days - 1)
                continue
            if not volume.has_volume(df, idx):
                pending[pair] = (p_dir, p_days - 1)
                continue

            atr = df['atr'].iat[idx]
            if atr != atr or atr <= 0:
                continue
            if abs(cp - bv) / atr > MAX_DIST:
                pending[pair] = (p_dir, p_days - 1)
                continue

            current_risk = get_risk()
            sl = cp - atr * sl_atr if p_dir == Signal.LONG else cp + atr * sl_atr
            trade = Trade(pair=pair, entry_date=date, entry_price=cp,
                          direction=p_dir, initial_sl=sl, atr_at_entry=atr)
            trade.risk_used = current_risk
            open_t[pair] = trade
            del pending[pair]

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
            _close_trade(trade, fd, fp, 'end_of_data', trade.risk_used)
        else:
            _close_remaining(trade, fd, fp, 'end_of_data', trade.risk_used, 1.0)
        capital += capital * trade.total_pnl_percent
        trades.append(trade)

    return trades, eq, capital


def main():
    print("=" * 130)
    print("  SL OPTIMIERUNG")
    print("  ALMA(70) + CCI(20) + Stochastic(14,3,5) + WAE | Risk=2.0%, DD-Throttle mild, Pending(7d)")
    print("  Top 20 Paare | Full Close | MaxDist=3.0")
    print("=" * 130)

    print("\n  Lade Daten...")
    all_pairs = load_all_pairs('data')

    baseline = BASELINES['alma'](period=70)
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
    # Phase 1: SL Variation mit fixem TP=2.0
    # =========================================================================
    sl_values = [0.75, 1.0, 1.25, 1.5, 1.75, 2.0]
    tp_fixed = 2.0

    print(f"  === Phase 1: SL Variation (TP={tp_fixed} fix) ===\n")

    results_p1 = []
    for sl in sl_values:
        rr = tp_fixed / sl
        is_t, is_eq, is_cap = backtest(prepared, all_dates, date_idx_maps,
                                        baseline, c1, volume, c2, IS_START, IS_END, sl, tp_fixed)
        oos_t, oos_eq, oos_cap = backtest(prepared, all_dates, date_idx_maps,
                                            baseline, c1, volume, c2, OOS_START, OOS_END, sl, tp_fixed)
        is_m = calc_metrics(is_t, is_eq, is_cap)
        oos_m = calc_metrics(oos_t, oos_eq, oos_cap)

        results_p1.append({
            'sl': sl, 'tp': tp_fixed, 'rr': rr,
            'is_tr': is_m['total_trades'], 'is_wr': is_m['win_rate'],
            'is_pf': is_m['profit_factor'], 'is_cagr': is_m['cagr'], 'is_dd': is_m['max_drawdown'],
            'oos_tr': oos_m['total_trades'], 'oos_wr': oos_m['win_rate'],
            'oos_pf': oos_m['profit_factor'], 'oos_cagr': oos_m['cagr'], 'oos_dd': oos_m['max_drawdown'],
        })

        marker = ' <<< AKTUELL' if sl == 1.5 else ''
        print(f"  SL={sl:.2f} TP={tp_fixed:.1f} RR={rr:.2f}  "
              f"IS: Tr={is_m['total_trades']:>5} WR={is_m['win_rate']:>5.1f}% PF={is_m['profit_factor']:>5.2f} "
              f"CAGR={is_m['cagr']:>6.1f}% DD={is_m['max_drawdown']:>5.1f}%  |  "
              f"OOS: Tr={oos_m['total_trades']:>5} WR={oos_m['win_rate']:>5.1f}% PF={oos_m['profit_factor']:>5.2f} "
              f"CAGR={oos_m['cagr']:>6.1f}% DD={oos_m['max_drawdown']:>5.1f}%{marker}")

    # =========================================================================
    # Phase 2: SL + TP Grid (niedrige SLs mit verschiedenen TPs)
    # =========================================================================
    sl_grid = [0.75, 1.0, 1.25, 1.5]
    tp_grid = [1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0]

    print(f"\n\n  === Phase 2: SL x TP Grid ===\n")

    results_p2 = []
    for sl in sl_grid:
        for tp in tp_grid:
            if tp <= sl * 0.5:
                continue  # Skip nonsensical combos
            rr = tp / sl
            is_t, is_eq, is_cap = backtest(prepared, all_dates, date_idx_maps,
                                            baseline, c1, volume, c2, IS_START, IS_END, sl, tp)
            oos_t, oos_eq, oos_cap = backtest(prepared, all_dates, date_idx_maps,
                                                baseline, c1, volume, c2, OOS_START, OOS_END, sl, tp)
            is_m = calc_metrics(is_t, is_eq, is_cap)
            oos_m = calc_metrics(oos_t, oos_eq, oos_cap)

            results_p2.append({
                'sl': sl, 'tp': tp, 'rr': rr,
                'is_tr': is_m['total_trades'], 'is_wr': is_m['win_rate'],
                'is_pf': is_m['profit_factor'], 'is_cagr': is_m['cagr'], 'is_dd': is_m['max_drawdown'],
                'oos_tr': oos_m['total_trades'], 'oos_wr': oos_m['win_rate'],
                'oos_pf': oos_m['profit_factor'], 'oos_cagr': oos_m['cagr'], 'oos_dd': oos_m['max_drawdown'],
            })

    # Print Phase 2 results sorted by OOS CAGR
    results_p2.sort(key=lambda x: x['oos_cagr'], reverse=True)

    print(f"  {'#':>2} {'SL':>5} {'TP':>5} {'RR':>5} | {'IS Tr':>5} {'IS WR':>6} {'IS PF':>6} {'IS CAGR':>8} {'IS DD':>7} | "
          f"{'OOS Tr':>6} {'OOS WR':>7} {'OOS PF':>7} {'OOS CAGR':>9} {'OOS DD':>7}")
    print(f"  -- {'-'*5} {'-'*5} {'-'*5} | {'-'*5} {'-'*6} {'-'*6} {'-'*8} {'-'*7} | "
          f"{'-'*6} {'-'*7} {'-'*7} {'-'*9} {'-'*7}")

    for i, r in enumerate(results_p2[:20], 1):
        marker = ''
        if r['sl'] == 1.5 and r['tp'] == 2.0:
            marker = ' <<< AKTUELL'
        elif i == 1:
            marker = ' <<< BEST'
        print(f"  {i:>2} {r['sl']:>5.2f} {r['tp']:>5.1f} {r['rr']:>5.2f} | "
              f"{r['is_tr']:>5} {r['is_wr']:>5.1f}% {r['is_pf']:>6.2f} {r['is_cagr']:>7.1f}% {r['is_dd']:>6.1f}% | "
              f"{r['oos_tr']:>6} {r['oos_wr']:>6.1f}% {r['oos_pf']:>7.2f} {r['oos_cagr']:>8.1f}% {r['oos_dd']:>6.1f}%{marker}")

    # =========================================================================
    # Risk-adjusted ranking
    # =========================================================================
    print(f"\n\n  === RISIKO-ADJUSTIERT (Top 15, OOS CAGR / |OOS DD|) ===\n")

    for r in results_p2:
        r['ratio'] = r['oos_cagr'] / abs(r['oos_dd']) if r['oos_dd'] != 0 else 0

    results_ra = sorted(results_p2, key=lambda x: x['ratio'], reverse=True)

    print(f"  {'#':>2} {'SL':>5} {'TP':>5} {'RR':>5} | {'OOS CAGR':>9} {'OOS DD':>7} {'Ratio':>7} {'OOS PF':>7} | {'IS CAGR':>8} {'IS DD':>7}")
    print(f"  -- {'-'*5} {'-'*5} {'-'*5} | {'-'*9} {'-'*7} {'-'*7} {'-'*7} | {'-'*8} {'-'*7}")

    for i, r in enumerate(results_ra[:15], 1):
        marker = ''
        if r['sl'] == 1.5 and r['tp'] == 2.0:
            marker = ' <<< AKTUELL'
        print(f"  {i:>2} {r['sl']:>5.2f} {r['tp']:>5.1f} {r['rr']:>5.2f} | "
              f"{r['oos_cagr']:>8.1f}% {r['oos_dd']:>6.1f}% {r['ratio']:>6.3f} {r['oos_pf']:>7.2f} | "
              f"{r['is_cagr']:>7.1f}% {r['is_dd']:>6.1f}%{marker}")

    # =========================================================================
    # Summary: Best per SL level
    # =========================================================================
    print(f"\n\n  === BESTER TP PRO SL-LEVEL ===\n")

    ref = [r for r in results_p2 if r['sl'] == 1.5 and r['tp'] == 2.0][0]
    for sl in sl_grid:
        subset = [r for r in results_p2 if r['sl'] == sl]
        best_cagr = max(subset, key=lambda x: x['oos_cagr'])
        best_ratio = max(subset, key=lambda x: x['ratio'])
        cagr_d = best_cagr['oos_cagr'] - ref['oos_cagr']
        print(f"  SL={sl:.2f}:")
        print(f"    Bester CAGR:  TP={best_cagr['tp']:.1f} RR={best_cagr['rr']:.2f} -> "
              f"OOS CAGR={best_cagr['oos_cagr']:.1f}%, DD={best_cagr['oos_dd']:.1f}%, "
              f"PF={best_cagr['oos_pf']:.2f}, WR={best_cagr['oos_wr']:.1f}% ({cagr_d:+.1f}% vs aktuell)")
        if best_ratio != best_cagr:
            print(f"    Bester Ratio: TP={best_ratio['tp']:.1f} RR={best_ratio['rr']:.2f} -> "
                  f"OOS CAGR={best_ratio['oos_cagr']:.1f}%, DD={best_ratio['oos_dd']:.1f}%, "
                  f"Ratio={best_ratio['ratio']:.3f}")
        print()


if __name__ == "__main__":
    main()
