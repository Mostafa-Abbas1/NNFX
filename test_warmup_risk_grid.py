"""
WARMUP-FIX + RISK-MANAGEMENT GRID
===================================
1. Indikatoren auf ALLEN Daten berechnen (korrekter Warmup)
2. Nur in der Trade-Periode handeln
3. Grid ueber SL/TP/Trail/Risk Parameter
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


def prepare_all_data():
    """Lade Daten und berechne Indikatoren auf ALLEN Daten (Warmup-Fix)."""
    print("  Lade Daten...")
    all_pairs = load_all_pairs('data')

    baseline = BASELINES['alma'](period=50)
    c1 = CONFIRMATIONS['stochastic'](k_period=14, d_period=3, smooth=3)
    volume = VOLUME_INDICATORS['wae']()

    prepared = {}
    date_idx_maps = {}

    for pair in ALL_28_PAIRS:
        if pair not in all_pairs:
            continue
        df = all_pairs[pair].copy()
        # WARMUP-FIX: Indikatoren auf ALLEN Daten berechnen
        df['atr'] = calculate_atr(df, config.ATR_PERIOD)
        df = baseline.calculate(df)
        df = c1.calculate(df)
        df = volume.calculate(df)
        prepared[pair] = df
        date_idx_maps[pair] = {d: i for i, d in enumerate(df.index)}

    all_dates = sorted(set().union(*[set(df.index.tolist()) for df in prepared.values()]))
    print(f"  {len(prepared)} Paare, {len(all_dates)} Dates")
    return prepared, all_dates, date_idx_maps, baseline, c1, volume


def fast_backtest(prepared, all_dates, date_idx_maps, baseline, c1, volume,
                  trade_start, trade_end,
                  sl_atr, tp_atr, trail_atr, risk_pct):
    """Schneller Backtest mit vorberechneten Daten und Warmup-Fix."""
    partial_pct = 0.5
    capital = config.INITIAL_CAPITAL
    ts = pd.Timestamp(trade_start)
    te = pd.Timestamp(trade_end)

    trades = []
    eq = []
    open_t = {}

    for date in all_dates:
        # Nur in Trade-Periode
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

        # --- ENTRY: Same-bar (ALMA Cross + Stochastic + WAE am selben Tag) ---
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

            # Freitag skip
            if date.dayofweek == 4:
                continue

            # 1. ALMA Cross (muss HEUTE kreuzen)
            bs = baseline.get_signal(df, idx)
            if bs == Signal.NEUTRAL:
                continue

            # 2. Stochastic gleiche Richtung
            c1_sig = c1.get_signal(df, idx)
            if c1_sig != bs:
                continue

            # 3. WAE Volume
            if not volume.has_volume(df, idx):
                continue

            # 4. Baseline Distance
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
            sl = cp - atr * sl_atr if bs == Signal.LONG else cp + atr * sl_atr
            open_t[pair] = Trade(pair=pair, entry_date=date, entry_price=cp,
                                  direction=bs, initial_sl=sl, atr_at_entry=atr)

        eq.append({'date': date, 'equity': capital})

    # Close remaining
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
    print("  WARMUP-FIX + RISK-MANAGEMENT GRID")
    print("  ALMA(50) + Stochastic(K:14, D:3) + WAE | Same-bar Entry")
    print("  Indikatoren auf ALLEN Daten berechnet (korrekter Warmup)")
    print("=" * 120)

    prepared, all_dates, date_idx_maps, baseline, c1, volume = prepare_all_data()

    # =========================================================================
    # TEIL 1: Warmup-Fix vs Alt - aktuelle Parameter (1.5% Risk, 1.5/2.0/2.0)
    # =========================================================================
    print("\n\n  === TEIL 1: PRO-PAAR ERGEBNISSE MIT WARMUP-FIX ===")
    print(f"  Parameter: 1.5% Risk, SL=1.5 ATR, TP=2.0 ATR, Trail=2.0 ATR")
    print(f"\n  {'Pair':<10} | {'IS Tr':>5} {'IS WR':>6} {'IS PF':>6} {'IS CAGR':>8} {'IS DD':>7} | "
          f"{'OOS Tr':>6} {'OOS WR':>7} {'OOS PF':>7} {'OOS CAGR':>9} {'OOS DD':>7}")
    print(f"  {'-'*10} | {'-'*5} {'-'*6} {'-'*6} {'-'*8} {'-'*7} | "
          f"{'-'*6} {'-'*7} {'-'*7} {'-'*9} {'-'*7}")

    pair_results = []
    for pair in ALL_28_PAIRS:
        if pair not in prepared:
            continue
        pair_prep = {pair: prepared[pair]}
        pair_dim = {pair: date_idx_maps[pair]}

        is_t, is_eq, is_cap = fast_backtest(
            pair_prep, all_dates, pair_dim, baseline, c1, volume,
            IS_START, IS_END, 1.5, 2.0, 2.0, 0.015)
        oos_t, oos_eq, oos_cap = fast_backtest(
            pair_prep, all_dates, pair_dim, baseline, c1, volume,
            OOS_START, OOS_END, 1.5, 2.0, 2.0, 0.015)

        is_m = calc_metrics(is_t, is_eq, is_cap)
        oos_m = calc_metrics(oos_t, oos_eq, oos_cap)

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

    # Ranking
    pair_results.sort(key=lambda x: x['oos_cagr'], reverse=True)
    oos_pos = [r for r in pair_results if r['oos_cagr'] > 0]
    oos_neg = [r for r in pair_results if r['oos_cagr'] <= 0]
    print(f"\n  OOS positiv: {len(oos_pos)} Paare, OOS negativ: {len(oos_neg)} Paare")

    # Portfolio
    is_t, is_eq, is_cap = fast_backtest(
        prepared, all_dates, date_idx_maps, baseline, c1, volume,
        IS_START, IS_END, 1.5, 2.0, 2.0, 0.015)
    oos_t, oos_eq, oos_cap = fast_backtest(
        prepared, all_dates, date_idx_maps, baseline, c1, volume,
        OOS_START, OOS_END, 1.5, 2.0, 2.0, 0.015)
    is_m = calc_metrics(is_t, is_eq, is_cap)
    oos_m = calc_metrics(oos_t, oos_eq, oos_cap)
    print(f"\n  PORTFOLIO (28 Paare, warmup-fixed):")
    print(f"  IS:  Trades={is_m['total_trades']}, CAGR={is_m['cagr']:.1f}%, DD={is_m['max_drawdown']:.1f}%, "
          f"WR={is_m['win_rate']:.1f}%, PF={is_m['profit_factor']:.2f}")
    print(f"  OOS: Trades={oos_m['total_trades']}, CAGR={oos_m['cagr']:.1f}%, DD={oos_m['max_drawdown']:.1f}%, "
          f"WR={oos_m['win_rate']:.1f}%, PF={oos_m['profit_factor']:.2f}")

    # =========================================================================
    # TEIL 2: Risk-Management Grid
    # =========================================================================
    sl_vals = [1.25, 1.5, 1.75, 2.0, 2.5]
    tp_vals = [1.5, 2.0, 2.5, 3.0]
    trail_vals = [1.5, 2.0, 2.5]
    risk_vals = [0.015, 0.02, 0.025]

    total = len(sl_vals) * len(tp_vals) * len(trail_vals) * len(risk_vals)
    print(f"\n\n  === TEIL 2: RISK-MANAGEMENT GRID ({total} Kombinationen) ===")
    print(f"  SL: {sl_vals}")
    print(f"  TP: {tp_vals}")
    print(f"  Trail: {trail_vals}")
    print(f"  Risk: {[f'{r*100:.1f}%' for r in risk_vals]}")

    results = []
    count = 0
    t0 = datetime.now()

    for sl in sl_vals:
        for tp in tp_vals:
            for trail in trail_vals:
                for risk in risk_vals:
                    count += 1
                    if count % 20 == 0:
                        el = (datetime.now() - t0).total_seconds()
                        eta = el / count * (total - count)
                        print(f"  {count}/{total} ({el:.0f}s, ~{eta:.0f}s ETA)", flush=True)

                    is_t, is_eq, is_cap = fast_backtest(
                        prepared, all_dates, date_idx_maps, baseline, c1, volume,
                        IS_START, IS_END, sl, tp, trail, risk)
                    oos_t, oos_eq, oos_cap = fast_backtest(
                        prepared, all_dates, date_idx_maps, baseline, c1, volume,
                        OOS_START, OOS_END, sl, tp, trail, risk)

                    is_m = calc_metrics(is_t, is_eq, is_cap)
                    oos_m = calc_metrics(oos_t, oos_eq, oos_cap)

                    results.append({
                        'sl': sl, 'tp': tp, 'trail': trail, 'risk': risk,
                        'is_tr': is_m['total_trades'], 'is_wr': is_m['win_rate'],
                        'is_pf': is_m['profit_factor'], 'is_cagr': is_m['cagr'],
                        'is_dd': is_m['max_drawdown'],
                        'oos_tr': oos_m['total_trades'], 'oos_wr': oos_m['win_rate'],
                        'oos_pf': oos_m['profit_factor'], 'oos_cagr': oos_m['cagr'],
                        'oos_dd': oos_m['max_drawdown'],
                    })

    elapsed = (datetime.now() - t0).total_seconds()
    print(f"\n  Fertig in {elapsed:.0f}s ({elapsed/total:.1f}s pro Kombi)")

    # Sortiere nach OOS CAGR
    results.sort(key=lambda x: x['oos_cagr'], reverse=True)

    print(f"\n  {'='*130}")
    print(f"  TOP 25 KOMBINATIONEN (sortiert nach OOS CAGR)")
    print(f"  {'='*130}")
    print(f"  {'SL':>4} {'TP':>4} {'Trl':>4} {'Risk':>5} | {'IS Tr':>5} {'IS WR':>6} {'IS PF':>6} {'IS CAGR':>8} {'IS DD':>7} | "
          f"{'OOS Tr':>6} {'OOS WR':>7} {'OOS PF':>7} {'OOS CAGR':>9} {'OOS DD':>7}")
    print(f"  ---- ---- ---- ----- | ----- ------ ------ -------- ------- | ------ ------- ------- --------- -------")

    for r in results[:25]:
        print(f"  {r['sl']:>4.2f} {r['tp']:>4.1f} {r['trail']:>4.1f} {r['risk']*100:>4.1f}% | "
              f"{r['is_tr']:>5} {r['is_wr']:>5.1f}% {r['is_pf']:>6.2f} {r['is_cagr']:>7.1f}% {r['is_dd']:>6.1f}% | "
              f"{r['oos_tr']:>6} {r['oos_wr']:>6.1f}% {r['oos_pf']:>7.2f} {r['oos_cagr']:>8.1f}% {r['oos_dd']:>6.1f}%")

    # Bottom 5
    print(f"\n  BOTTOM 5:")
    for r in results[-5:]:
        print(f"  {r['sl']:>4.2f} {r['tp']:>4.1f} {r['trail']:>4.1f} {r['risk']*100:>4.1f}% | "
              f"{r['is_tr']:>5} {r['is_wr']:>5.1f}% {r['is_pf']:>6.2f} {r['is_cagr']:>7.1f}% {r['is_dd']:>6.1f}% | "
              f"{r['oos_tr']:>6} {r['oos_wr']:>6.1f}% {r['oos_pf']:>7.2f} {r['oos_cagr']:>8.1f}% {r['oos_dd']:>6.1f}%")

    # Beste Kombi
    b = results[0]
    print(f"\n  BESTE KOMBI: SL={b['sl']:.2f} ATR, TP={b['tp']:.1f} ATR, Trail={b['trail']:.1f} ATR, Risk={b['risk']*100:.1f}%")
    print(f"  IS:  CAGR={b['is_cagr']:.1f}%, DD={b['is_dd']:.1f}%, PF={b['is_pf']:.2f}, WR={b['is_wr']:.1f}%, Trades={b['is_tr']}")
    print(f"  OOS: CAGR={b['oos_cagr']:.1f}%, DD={b['oos_dd']:.1f}%, PF={b['oos_pf']:.2f}, WR={b['oos_wr']:.1f}%, Trades={b['oos_tr']}")

    # Aktuell zum Vergleich
    curr = [r for r in results if r['sl'] == 1.5 and r['tp'] == 2.0 and r['trail'] == 2.0 and r['risk'] == 0.015]
    if curr:
        c = curr[0]
        print(f"\n  AKTUELL (1.5/2.0/2.0/1.5%): IS CAGR={c['is_cagr']:.1f}%, OOS CAGR={c['oos_cagr']:.1f}%")

    # =========================================================================
    # TEIL 3: Pro-Paar Detail fuer beste Kombi
    # =========================================================================
    print(f"\n\n  === TEIL 3: PRO-PAAR MIT BESTER KOMBI (SL={b['sl']:.2f}, TP={b['tp']:.1f}, Trail={b['trail']:.1f}, Risk={b['risk']*100:.1f}%) ===")
    print(f"  {'Pair':<10} | {'IS Tr':>5} {'IS WR':>6} {'IS CAGR':>8} {'IS DD':>7} | "
          f"{'OOS Tr':>6} {'OOS WR':>7} {'OOS CAGR':>9} {'OOS DD':>7}")
    print(f"  {'-'*10} | {'-'*5} {'-'*6} {'-'*8} {'-'*7} | {'-'*6} {'-'*7} {'-'*9} {'-'*7}")

    best_pair_results = []
    for pair in ALL_28_PAIRS:
        if pair not in prepared:
            continue
        pair_prep = {pair: prepared[pair]}
        pair_dim = {pair: date_idx_maps[pair]}

        is_t, is_eq, is_cap = fast_backtest(
            pair_prep, all_dates, pair_dim, baseline, c1, volume,
            IS_START, IS_END, b['sl'], b['tp'], b['trail'], b['risk'])
        oos_t, oos_eq, oos_cap = fast_backtest(
            pair_prep, all_dates, pair_dim, baseline, c1, volume,
            OOS_START, OOS_END, b['sl'], b['tp'], b['trail'], b['risk'])

        is_m = calc_metrics(is_t, is_eq, is_cap)
        oos_m = calc_metrics(oos_t, oos_eq, oos_cap)

        best_pair_results.append({
            'pair': pair, 'is_cagr': is_m['cagr'], 'oos_cagr': oos_m['cagr'],
            'is_wr': is_m['win_rate'], 'oos_wr': oos_m['win_rate'],
            'is_dd': is_m['max_drawdown'], 'oos_dd': oos_m['max_drawdown'],
            'is_tr': is_m['total_trades'], 'oos_tr': oos_m['total_trades'],
        })

        print(f"  {pair:<10} | {is_m['total_trades']:>5} {is_m['win_rate']:>5.1f}% {is_m['cagr']:>7.1f}% {is_m['max_drawdown']:>6.1f}% | "
              f"{oos_m['total_trades']:>6} {oos_m['win_rate']:>6.1f}% {oos_m['cagr']:>8.1f}% {oos_m['max_drawdown']:>6.1f}%")

    best_pair_results.sort(key=lambda x: x['oos_cagr'], reverse=True)
    oos_pos = [r for r in best_pair_results if r['oos_cagr'] > 0]
    oos_neg = [r for r in best_pair_results if r['oos_cagr'] <= 0]
    print(f"\n  OOS positiv: {len(oos_pos)}, OOS negativ: {len(oos_neg)}")
    print(f"  OOS+ Paare: {', '.join(r['pair'] for r in oos_pos)}")


if __name__ == "__main__":
    main()
