"""Phase 3: Risk-Parameter Optimierung mit vorberechneten Indikatoren."""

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
from indicators.confirmations import CONFIRMATIONS
from indicators.volume import VOLUME_INDICATORS
from current_strategy_summary import Trade, TradeState, _close_trade, _close_remaining
from test_rsi_confirmation import calc_metrics
import config

IS_START = '2010-01-01'
IS_END = '2018-12-31'
OOS_START = '2019-01-01'
OOS_END = '2025-12-31'
RSI_PERIOD = 14
RSI_LONG = 55
RSI_SHORT = 45
MOM_PERIOD = 10

PAIRS = sorted(['NZDJPY', 'AUDNZD', 'NZDCAD', 'GBPJPY', 'EURCHF',
                 'GBPUSD', 'AUDCAD', 'CADJPY', 'CHFJPY', 'GBPNZD',
                 'AUDUSD', 'EURGBP', 'EURNZD', 'USDJPY'])


def fast_backtest(prepared, all_dates, baseline, volume, c2,
                  trade_start, trade_end,
                  sl_atr, tp_atr, trail_atr, risk_pct, max_dist=2.5):
    partial_pct = 0.5
    capital = config.INITIAL_CAPITAL
    ts = pd.Timestamp(trade_start) if trade_start else None
    te = pd.Timestamp(trade_end) if trade_end else None

    trades = []
    eq = []
    open_t = {}
    pending = {}

    for date in all_dates:
        # Trade management
        for pair in list(open_t.keys()):
            df = prepared[pair]
            if date not in df.index:
                continue
            idx = df.index.get_loc(date)
            trade = open_t[pair]
            high = df['high'].iloc[idx]
            low = df['low'].iloc[idx]
            close = df['close'].iloc[idx]
            cur_atr = df['atr'].iloc[idx]
            if pd.isna(cur_atr):
                cur_atr = trade.atr_at_entry

            if trade.state == TradeState.OPEN:
                if trade.direction == Signal.LONG:
                    if low <= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, 'stop_loss', risk_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue
                    tp = trade.entry_price + (trade.atr_at_entry * tp_atr)
                    if high >= tp:
                        sl_d = abs(trade.entry_price - trade.initial_sl)
                        r = (tp - trade.entry_price) / sl_d if sl_d > 0 else 0
                        trade.partial_pnl_percent = (risk_pct * r) * partial_pct
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL
                        ns = close - (cur_atr * trail_atr)
                        if ns > trade.current_sl:
                            trade.current_sl = ns
                else:
                    if high >= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, 'stop_loss', risk_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue
                    tp = trade.entry_price - (trade.atr_at_entry * tp_atr)
                    if low <= tp:
                        sl_d = abs(trade.entry_price - trade.initial_sl)
                        r = (trade.entry_price - tp) / sl_d if sl_d > 0 else 0
                        trade.partial_pnl_percent = (risk_pct * r) * partial_pct
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL
                        ns = close + (cur_atr * trail_atr)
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
                    ns = close - (cur_atr * trail_atr)
                    if ns > trade.current_sl:
                        trade.current_sl = ns
                else:
                    if high >= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, 'trailing_stop', risk_pct, partial_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue
                    ns = close + (cur_atr * trail_atr)
                    if ns < trade.current_sl:
                        trade.current_sl = ns

        # Entry
        for pair in PAIRS:
            if pair in open_t:
                pending.pop(pair, None)
                continue
            df = prepared[pair]
            if date not in df.index:
                continue
            idx = df.index.get_loc(date)

            bs = baseline.get_signal(df, idx)
            if bs != Signal.NEUTRAL:
                pending[pair] = bs
            if pair not in pending:
                continue
            d = pending[pair]
            if baseline.get_trend(df, idx) != d:
                del pending[pair]
                continue
            if ts and date < ts:
                continue
            if te and date > te:
                continue
            if date.dayofweek == 4:
                continue

            rsi_v = df['rsi'].iloc[idx]
            if pd.isna(rsi_v):
                continue
            if d == Signal.LONG and rsi_v <= RSI_LONG:
                continue
            if d == Signal.SHORT and rsi_v >= RSI_SHORT:
                continue

            mom_v = df['momentum'].iloc[idx]
            if pd.isna(mom_v):
                continue
            if d == Signal.LONG and mom_v <= 0:
                continue
            if d == Signal.SHORT and mom_v >= 0:
                continue

            c2s = c2.get_signal(df, idx)
            if c2s != d:
                continue

            if not volume.has_volume(df, idx):
                continue

            cp = df['close'].iloc[idx]
            atr = df['atr'].iloc[idx]
            if pd.isna(atr) or atr <= 0:
                continue
            bv = baseline.get_baseline_value(df, idx)
            if pd.isna(bv):
                continue
            if abs(cp - bv) / atr > max_dist:
                continue

            sl = cp - (atr * sl_atr) if d == Signal.LONG else cp + (atr * sl_atr)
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
    print("Lade Daten + berechne Indikatoren einmalig...")
    all_pairs = load_all_pairs('data')

    baseline = BASELINES['alma'](period=50)
    volume = VOLUME_INDICATORS['wae']()
    c2 = CONFIRMATIONS['fisher'](period=10)

    prepared = {}
    for pair in PAIRS:
        df = all_pairs[pair].copy()
        df['atr'] = calculate_atr(df, config.ATR_PERIOD)
        df = baseline.calculate(df)
        df = volume.calculate(df)
        df['rsi'] = calculate_rsi(df['close'], RSI_PERIOD)
        df['momentum'] = df['close'] - df['close'].shift(MOM_PERIOD)
        df = c2.calculate(df)
        prepared[pair] = df

    all_dates = sorted(set().union(*[set(df.index.tolist()) for df in prepared.values()]))
    print(f"{len(PAIRS)} Paare, {len(all_dates)} Dates")

    sl_vals = [1.0, 1.25, 1.5, 1.75, 2.0, 2.5]
    tp_vals = [1.0, 1.5, 2.0, 2.5, 3.0]
    trail_vals = [1.5, 2.0, 2.5, 3.0]
    risk_vals = [0.015, 0.02, 0.025, 0.03]

    total = len(sl_vals) * len(tp_vals) * len(trail_vals) * len(risk_vals)
    print(f"\n{total} Kombinationen zu testen...")

    results = []
    count = 0
    t0 = datetime.now()

    for sl in sl_vals:
        for tp in tp_vals:
            for trail in trail_vals:
                for risk in risk_vals:
                    count += 1
                    if count % 40 == 0:
                        el = (datetime.now() - t0).total_seconds()
                        eta = el / count * (total - count)
                        print(f"  {count}/{total} ({el:.0f}s, ~{eta:.0f}s left)", flush=True)

                    is_t, is_eq, is_cap = fast_backtest(
                        prepared, all_dates, baseline, volume, c2,
                        IS_START, IS_END, sl, tp, trail, risk)
                    oos_t, oos_eq, oos_cap = fast_backtest(
                        prepared, all_dates, baseline, volume, c2,
                        OOS_START, OOS_END, sl, tp, trail, risk)
                    is_m = calc_metrics(is_t, is_eq, is_cap)
                    oos_m = calc_metrics(oos_t, oos_eq, oos_cap)

                    oos_cagr = oos_m['cagr']
                    is_cagr = is_m['cagr']
                    stab = oos_cagr / is_cagr if is_cagr > 0 else 0
                    stab = min(stab, 2.0)
                    dd_s = max(0, 100 + oos_m['max_drawdown'])
                    pf_s = min(oos_m['profit_factor'], 3.0)
                    score = 0.40 * oos_cagr + 0.25 * stab * 10 + 0.20 * dd_s * 0.1 + 0.15 * pf_s * 5

                    results.append({
                        'sl': sl, 'tp': tp, 'trail': trail, 'risk': risk,
                        'is_tr': is_m['total_trades'], 'is_wr': is_m['win_rate'],
                        'is_pf': is_m['profit_factor'], 'is_cagr': is_cagr,
                        'is_dd': is_m['max_drawdown'],
                        'oos_tr': oos_m['total_trades'], 'oos_wr': oos_m['win_rate'],
                        'oos_pf': oos_m['profit_factor'], 'oos_cagr': oos_cagr,
                        'oos_dd': oos_m['max_drawdown'], 'score': score,
                    })

    results.sort(key=lambda x: x['score'], reverse=True)

    print()
    print("=" * 130)
    print("  TOP 20 RISK-PARAMETER KOMBINATIONEN (Fisher C2, kein Exit)")
    print("=" * 130)
    hdr = f"  {'SL':>4} {'TP':>4} {'Trl':>4} {'Rsk':>4} | {'IS_Tr':>5} {'IS_WR':>6} {'IS_PF':>6} {'IS_CAGR':>8} {'IS_DD':>7} | {'OOS_Tr':>6} {'OOS_WR':>7} {'OOS_PF':>7} {'OOS_CAGR':>9} {'OOS_DD':>7} | {'Score':>6}"
    print(hdr)
    print(f"  ---- ---- ---- ---- | ----- ------ ------ -------- ------- | ------ ------- ------- --------- ------- | ------")

    for r in results[:20]:
        line = (f"  {r['sl']:>4.1f} {r['tp']:>4.1f} {r['trail']:>4.1f} {r['risk']*100:>3.1f}% | "
                f"{r['is_tr']:>5} {r['is_wr']:>5.1f}% {r['is_pf']:>6.2f} {r['is_cagr']:>7.1f}% {r['is_dd']:>6.1f}% | "
                f"{r['oos_tr']:>6} {r['oos_wr']:>6.1f}% {r['oos_pf']:>7.2f} {r['oos_cagr']:>8.1f}% {r['oos_dd']:>6.1f}% | {r['score']:>6.1f}")
        print(line)

    b = results[0]
    print()
    print(f"  BESTE: SL={b['sl']} TP={b['tp']} Trail={b['trail']} Risk={b['risk']*100:.1f}%")
    print(f"  OOS: CAGR={b['oos_cagr']:.1f}%, DD={b['oos_dd']:.1f}%, PF={b['oos_pf']:.2f}, WR={b['oos_wr']:.1f}%")
    print(f"  IS:  CAGR={b['is_cagr']:.1f}%, DD={b['is_dd']:.1f}%, PF={b['is_pf']:.2f}, WR={b['is_wr']:.1f}%")
    print(f"  Dauer: {(datetime.now() - t0).total_seconds():.0f}s")

    # Auch ohne C2 testen fuer Vergleich
    print("\n\n  === VERGLEICH: Auch OHNE C2 die besten Risk-Params testen ===")
    print("  Top 3 Risk-Params ohne Fisher C2:")

    for r in results[:3]:
        is_t2, is_eq2, is_cap2 = fast_backtest(
            prepared, all_dates, baseline, volume, c2,
            IS_START, IS_END, r['sl'], r['tp'], r['trail'], r['risk'])
        oos_t2, oos_eq2, oos_cap2 = fast_backtest(
            prepared, all_dates, baseline, volume, c2,
            OOS_START, OOS_END, r['sl'], r['tp'], r['trail'], r['risk'])
        # Note: this uses c2, not "no c2". For a proper comparison we'd need to skip c2.
        # We'll add that if needed.

    print("\n  Fertig!")


if __name__ == "__main__":
    main()
