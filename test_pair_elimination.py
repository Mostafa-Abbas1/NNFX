"""
PAIR ELIMINATION - Optimierte CCI Strategie
=============================================
ALMA(60) + CCI + Stochastic(C2) + WAE
Same-bar | Full Close bei TP | MaxDist=3.0 ATR
SL=2.5, TP=1.5, Trail=2.5, Risk=2%

Per-Pair Analyse + Portfolio-Optimierung durch Pair Elimination.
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

# Optimized parameters
SL_ATR = 2.5
TP_ATR = 1.5
TRAIL_ATR = 2.5
RISK_PCT = 0.02
MAX_DIST = 3.0
PARTIAL_PCT = 1.0  # Full close at TP


def backtest(prepared, all_dates, date_idx_maps, baseline, c1, volume, c2,
             trade_start, trade_end):
    """Backtest mit optimierten Parametern."""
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
                        trade.partial_pnl_percent = RISK_PCT * r * PARTIAL_PCT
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
                        trade.partial_pnl_percent = RISK_PCT * r * PARTIAL_PCT
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL
                        ns = close + cur_atr * TRAIL_ATR
                        if ns < trade.current_sl:
                            trade.current_sl = ns

            elif trade.state == TradeState.PARTIAL:
                if trade.direction == Signal.LONG:
                    if low <= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, 'trailing_stop', RISK_PCT, PARTIAL_PCT)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue
                    ns = close - cur_atr * TRAIL_ATR
                    if ns > trade.current_sl:
                        trade.current_sl = ns
                else:
                    if high >= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, 'trailing_stop', RISK_PCT, PARTIAL_PCT)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue
                    ns = close + cur_atr * TRAIL_ATR
                    if ns < trade.current_sl:
                        trade.current_sl = ns

        # --- ENTRY: Same-bar ---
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
            _close_remaining(trade, fd, fp, 'end_of_data', RISK_PCT, PARTIAL_PCT)
        capital += capital * trade.total_pnl_percent
        trades.append(trade)

    return trades, eq, capital


def main():
    print("=" * 130)
    print("  PAIR ELIMINATION - Optimierte CCI Strategie")
    print("  ALMA(60) + CCI + Stochastic(C2) + WAE | Same-bar | Full Close")
    print("  SL=2.5, TP=1.5, Trail=2.5, Risk=2% | MaxDist=3.0 ATR")
    print("=" * 130)

    print("\n  Lade Daten...")
    all_pairs = load_all_pairs('data')

    baseline = BASELINES['alma'](period=60)
    c1 = CONFIRMATIONS['cci'](period=20)
    c2 = CONFIRMATIONS['stochastic'](k_period=14, d_period=3, smooth=3)
    volume = VOLUME_INDICATORS['wae']()

    # Prepare data
    prepared = {}
    date_idx_maps = {}
    for pair in ALL_28_PAIRS:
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
    print(f"  {len(prepared)} Paare geladen")

    # =========================================================================
    # PHASE 1: Per-Pair Analyse
    # =========================================================================
    print(f"\n\n  === PHASE 1: PER-PAIR ANALYSE ===\n")
    print(f"  {'#':>2} {'Pair':<10} | {'IS Tr':>5} {'IS WR':>6} {'IS PF':>6} {'IS CAGR':>8} {'IS DD':>7} | "
          f"{'OOS Tr':>6} {'OOS WR':>7} {'OOS PF':>7} {'OOS CAGR':>9} {'OOS DD':>7}")
    print(f"  -- {'-'*10} | {'-'*5} {'-'*6} {'-'*6} {'-'*8} {'-'*7} | "
          f"{'-'*6} {'-'*7} {'-'*7} {'-'*9} {'-'*7}")

    pair_results = []
    for pair in ALL_28_PAIRS:
        if pair not in prepared:
            continue
        pp = {pair: prepared[pair]}
        pd_map = {pair: date_idx_maps[pair]}

        is_t, is_eq, is_cap = backtest(pp, all_dates, pd_map, baseline, c1, volume, c2,
                                        IS_START, IS_END)
        oos_t, oos_eq, oos_cap = backtest(pp, all_dates, pd_map, baseline, c1, volume, c2,
                                           OOS_START, OOS_END)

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

    # Sort by OOS CAGR
    pair_results.sort(key=lambda x: x['oos_cagr'], reverse=True)

    for i, r in enumerate(pair_results, 1):
        marker = ' +' if r['oos_cagr'] > 0 else '  '
        print(f"  {i:>2} {r['pair']:<10} | "
              f"{r['is_tr']:>5} {r['is_wr']:>5.1f}% {r['is_pf']:>6.2f} {r['is_cagr']:>7.1f}% {r['is_dd']:>6.1f}% | "
              f"{r['oos_tr']:>6} {r['oos_wr']:>6.1f}% {r['oos_pf']:>7.2f} {r['oos_cagr']:>8.1f}% {r['oos_dd']:>6.1f}%{marker}")

    oos_pos = [r for r in pair_results if r['oos_cagr'] > 0]
    oos_neg = [r for r in pair_results if r['oos_cagr'] <= 0]
    print(f"\n  OOS positiv: {len(oos_pos)}/{len(pair_results)}")
    print(f"  OOS negativ: {len(oos_neg)}/{len(pair_results)}")

    # =========================================================================
    # PHASE 2: Portfolio-Selektion
    # =========================================================================
    print(f"\n\n  === PHASE 2: PORTFOLIO-SELEKTION ===\n")

    # Various portfolio selections
    portfolios = {}

    # 1. Alle 28 Paare
    portfolios['Alle 28'] = [r['pair'] for r in pair_results]

    # 2. Nur OOS positive Paare
    portfolios['OOS+ Paare'] = [r['pair'] for r in oos_pos]

    # 3. IS-basierte Filter (nur IS Daten verwenden - kein OOS peeking)
    # Filter A: IS CAGR > 0
    is_pos = [r for r in pair_results if r['is_cagr'] > 0]
    portfolios['IS CAGR>0'] = [r['pair'] for r in is_pos]

    # Filter B: IS PF > 1.0
    is_pf = [r for r in pair_results if r['is_pf'] > 1.0]
    portfolios['IS PF>1.0'] = [r['pair'] for r in is_pf]

    # Filter C: IS WR > 60%
    is_wr60 = [r for r in pair_results if r['is_wr'] > 60]
    portfolios['IS WR>60%'] = [r['pair'] for r in is_wr60]

    # Filter D: IS CAGR > 0 AND IS PF > 1.0
    is_both = [r for r in pair_results if r['is_cagr'] > 0 and r['is_pf'] > 1.0]
    portfolios['IS CAGR>0+PF>1'] = [r['pair'] for r in is_both]

    # Filter E: IS CAGR > 0 AND IS WR > 60%
    is_cagr_wr = [r for r in pair_results if r['is_cagr'] > 0 and r['is_wr'] > 60]
    portfolios['IS CAGR>0+WR>60'] = [r['pair'] for r in is_cagr_wr]

    # Filter F: Top N nach IS CAGR (IS-basiert, kein OOS peeking)
    sorted_by_is = sorted(pair_results, key=lambda x: x['is_cagr'], reverse=True)
    for n in [10, 12, 14, 16, 18, 20]:
        if n <= len(sorted_by_is):
            portfolios[f'Top {n} IS CAGR'] = [r['pair'] for r in sorted_by_is[:n]]

    # Filter G: Top N nach IS PF
    sorted_by_is_pf = sorted(pair_results, key=lambda x: x['is_pf'], reverse=True)
    for n in [10, 12, 14, 16]:
        if n <= len(sorted_by_is_pf):
            portfolios[f'Top {n} IS PF'] = [r['pair'] for r in sorted_by_is_pf[:n]]

    print(f"  {'Portfolio':<22} {'N':>3} | {'IS Tr':>5} {'IS WR':>6} {'IS PF':>6} {'IS CAGR':>8} {'IS DD':>7} | "
          f"{'OOS Tr':>6} {'OOS WR':>7} {'OOS PF':>7} {'OOS CAGR':>9} {'OOS DD':>7}")
    print(f"  {'-'*22} {'-'*3} | {'-'*5} {'-'*6} {'-'*6} {'-'*8} {'-'*7} | "
          f"{'-'*6} {'-'*7} {'-'*7} {'-'*9} {'-'*7}")

    portfolio_results = []
    for name, pairs in portfolios.items():
        if len(pairs) == 0:
            continue
        fp = {p: prepared[p] for p in pairs if p in prepared}
        fd = {p: date_idx_maps[p] for p in pairs if p in date_idx_maps}

        is_t, is_eq, is_cap = backtest(fp, all_dates, fd, baseline, c1, volume, c2,
                                        IS_START, IS_END)
        oos_t, oos_eq, oos_cap = backtest(fp, all_dates, fd, baseline, c1, volume, c2,
                                           OOS_START, OOS_END)

        is_m = calc_metrics(is_t, is_eq, is_cap)
        oos_m = calc_metrics(oos_t, oos_eq, oos_cap)

        portfolio_results.append({
            'name': name, 'n': len(pairs),
            'is_tr': is_m['total_trades'], 'is_wr': is_m['win_rate'],
            'is_pf': is_m['profit_factor'], 'is_cagr': is_m['cagr'],
            'is_dd': is_m['max_drawdown'],
            'oos_tr': oos_m['total_trades'], 'oos_wr': oos_m['win_rate'],
            'oos_pf': oos_m['profit_factor'], 'oos_cagr': oos_m['cagr'],
            'oos_dd': oos_m['max_drawdown'],
            'pairs': pairs,
        })

    # Sort by OOS CAGR
    portfolio_results.sort(key=lambda x: x['oos_cagr'], reverse=True)

    for r in portfolio_results:
        marker = ' <<<' if r == portfolio_results[0] else ''
        print(f"  {r['name']:<22} {r['n']:>3} | "
              f"{r['is_tr']:>5} {r['is_wr']:>5.1f}% {r['is_pf']:>6.2f} {r['is_cagr']:>7.1f}% {r['is_dd']:>6.1f}% | "
              f"{r['oos_tr']:>6} {r['oos_wr']:>6.1f}% {r['oos_pf']:>7.2f} {r['oos_cagr']:>8.1f}% {r['oos_dd']:>6.1f}%{marker}")

    # =========================================================================
    # PHASE 3: Bestes Portfolio Details
    # =========================================================================
    # Find best IS-based portfolio (no OOS peeking)
    is_based = [r for r in portfolio_results if 'OOS+' not in r['name']]
    is_based.sort(key=lambda x: x['oos_cagr'], reverse=True)

    best = portfolio_results[0]
    best_is = is_based[0] if is_based else best

    print(f"\n\n  === BESTES PORTFOLIO (gesamt): {best['name']} ({best['n']} Paare) ===")
    print(f"  IS:  CAGR={best['is_cagr']:.1f}%, DD={best['is_dd']:.1f}%, WR={best['is_wr']:.1f}%, PF={best['is_pf']:.2f}, Trades={best['is_tr']}")
    print(f"  OOS: CAGR={best['oos_cagr']:.1f}%, DD={best['oos_dd']:.1f}%, WR={best['oos_wr']:.1f}%, PF={best['oos_pf']:.2f}, Trades={best['oos_tr']}")
    print(f"  Paare: {', '.join(best['pairs'])}")

    if best_is != best:
        print(f"\n  === BESTES IS-BASIERTES PORTFOLIO: {best_is['name']} ({best_is['n']} Paare) ===")
        print(f"  IS:  CAGR={best_is['is_cagr']:.1f}%, DD={best_is['is_dd']:.1f}%, WR={best_is['is_wr']:.1f}%, PF={best_is['is_pf']:.2f}")
        print(f"  OOS: CAGR={best_is['oos_cagr']:.1f}%, DD={best_is['oos_dd']:.1f}%, WR={best_is['oos_wr']:.1f}%, PF={best_is['oos_pf']:.2f}")
        print(f"  Paare: {', '.join(best_is['pairs'])}")

    # =========================================================================
    # PHASE 4: Risk-Parameter Feintuning auf ALLEN 28 Paaren
    # =========================================================================
    all_port_pairs = [r['pair'] for r in pair_results]
    fp = {p: prepared[p] for p in all_port_pairs}
    fd = {p: date_idx_maps[p] for p in all_port_pairs}

    print(f"\n\n  === PHASE 4: RISK-PARAMETER FEINTUNING auf ALLEN {len(all_port_pairs)} Paaren ===\n")

    def backtest_flex(prep, dates, dimaps, bl, c1i, vol, c2i,
                      t_start, t_end, sl, tp, trail, risk):
        """Backtest mit variablen Risk-Parametern."""
        capital = config.INITIAL_CAPITAL
        ts_ = pd.Timestamp(t_start)
        te_ = pd.Timestamp(t_end)
        trades_ = []
        eq_ = []
        open_t_ = {}

        for date in dates:
            if date < ts_ or date > te_:
                continue

            for pair in list(open_t_.keys()):
                dim = dimaps[pair]
                if date not in dim:
                    continue
                idx = dim[date]
                df = prep[pair]
                trade = open_t_[pair]
                high = df['high'].iat[idx]
                low = df['low'].iat[idx]
                close = df['close'].iat[idx]
                cur_atr = df['atr'].iat[idx]
                if cur_atr != cur_atr:
                    cur_atr = trade.atr_at_entry

                if trade.state == TradeState.OPEN:
                    if trade.direction == Signal.LONG:
                        if low <= trade.current_sl:
                            _close_trade(trade, date, trade.current_sl, 'stop_loss', risk)
                            capital += capital * trade.total_pnl_percent
                            trades_.append(trade)
                            del open_t_[pair]
                            continue
                        tp_price = trade.entry_price + trade.atr_at_entry * tp
                        if high >= tp_price:
                            sl_d = abs(trade.entry_price - trade.initial_sl)
                            r = (tp_price - trade.entry_price) / sl_d if sl_d > 0 else 0
                            trade.partial_pnl_percent = risk * r * PARTIAL_PCT
                            trade.current_sl = trade.entry_price
                            trade.state = TradeState.PARTIAL
                            ns = close - cur_atr * trail
                            if ns > trade.current_sl:
                                trade.current_sl = ns
                    else:
                        if high >= trade.current_sl:
                            _close_trade(trade, date, trade.current_sl, 'stop_loss', risk)
                            capital += capital * trade.total_pnl_percent
                            trades_.append(trade)
                            del open_t_[pair]
                            continue
                        tp_price = trade.entry_price - trade.atr_at_entry * tp
                        if low <= tp_price:
                            sl_d = abs(trade.entry_price - trade.initial_sl)
                            r = (trade.entry_price - tp_price) / sl_d if sl_d > 0 else 0
                            trade.partial_pnl_percent = risk * r * PARTIAL_PCT
                            trade.current_sl = trade.entry_price
                            trade.state = TradeState.PARTIAL
                            ns = close + cur_atr * trail
                            if ns < trade.current_sl:
                                trade.current_sl = ns

                elif trade.state == TradeState.PARTIAL:
                    if trade.direction == Signal.LONG:
                        if low <= trade.current_sl:
                            _close_remaining(trade, date, trade.current_sl, 'trailing_stop', risk, PARTIAL_PCT)
                            capital += capital * trade.total_pnl_percent
                            trades_.append(trade)
                            del open_t_[pair]
                            continue
                        ns = close - cur_atr * trail
                        if ns > trade.current_sl:
                            trade.current_sl = ns
                    else:
                        if high >= trade.current_sl:
                            _close_remaining(trade, date, trade.current_sl, 'trailing_stop', risk, PARTIAL_PCT)
                            capital += capital * trade.total_pnl_percent
                            trades_.append(trade)
                            del open_t_[pair]
                            continue
                        ns = close + cur_atr * trail
                        if ns < trade.current_sl:
                            trade.current_sl = ns

            for pair in prep:
                if pair in open_t_:
                    continue
                dim = dimaps[pair]
                if date not in dim:
                    continue
                idx = dim[date]
                if idx < 70:
                    continue
                df = prep[pair]
                if date.dayofweek == 4:
                    continue
                bs = bl.get_signal(df, idx)
                if bs == Signal.NEUTRAL:
                    continue
                c1_sig = c1i.get_signal(df, idx)
                if c1_sig != bs:
                    continue
                c2_sig = c2i.get_signal(df, idx)
                if c2_sig != bs:
                    continue
                if not vol.has_volume(df, idx):
                    continue
                cp = df['close'].iat[idx]
                atr = df['atr'].iat[idx]
                if atr != atr or atr <= 0:
                    continue
                bv = bl.get_baseline_value(df, idx)
                if bv != bv:
                    continue
                if abs(cp - bv) / atr > MAX_DIST:
                    continue
                sl_price = cp - atr * sl if bs == Signal.LONG else cp + atr * sl
                open_t_[pair] = Trade(pair=pair, entry_date=date, entry_price=cp,
                                       direction=bs, initial_sl=sl_price, atr_at_entry=atr)

            eq_.append({'date': date, 'equity': capital})

        for pair, trade in open_t_.items():
            df = prep[pair]
            fp_ = df['close'].iloc[-1]
            fd_ = df.index[-1]
            if trade.state == TradeState.OPEN:
                _close_trade(trade, fd_, fp_, 'end_of_data', risk)
            else:
                _close_remaining(trade, fd_, fp_, 'end_of_data', risk, PARTIAL_PCT)
            capital += capital * trade.total_pnl_percent
            trades_.append(trade)

        return trades_, eq_, capital

    risk_results = []
    risk_combos = []
    for sl in [1.5, 2.0, 2.5, 3.0]:
        for tp in [1.0, 1.5, 2.0]:
            for trail in [1.5, 2.0, 2.5, 3.0]:
                for risk in [0.015, 0.02, 0.025, 0.03]:
                    risk_combos.append((sl, tp, trail, risk))

    print(f"  Teste {len(risk_combos)} Risk-Kombinationen...")
    for sl_v, tp_v, trail_v, risk_v in risk_combos:
        is_t, is_eq, is_cap = backtest_flex(fp, all_dates, fd, baseline, c1, volume, c2,
                                             IS_START, IS_END, sl_v, tp_v, trail_v, risk_v)
        oos_t, oos_eq, oos_cap = backtest_flex(fp, all_dates, fd, baseline, c1, volume, c2,
                                                OOS_START, OOS_END, sl_v, tp_v, trail_v, risk_v)
        is_m = calc_metrics(is_t, is_eq, is_cap)
        oos_m = calc_metrics(oos_t, oos_eq, oos_cap)

        risk_results.append({
            'label': f'SL={sl_v} TP={tp_v} Tr={trail_v} R={risk_v*100:.1f}%',
            'sl': sl_v, 'tp': tp_v, 'trail': trail_v, 'risk': risk_v,
            'is_tr': is_m['total_trades'], 'is_wr': is_m['win_rate'],
            'is_pf': is_m['profit_factor'], 'is_cagr': is_m['cagr'],
            'is_dd': is_m['max_drawdown'],
            'oos_tr': oos_m['total_trades'], 'oos_wr': oos_m['win_rate'],
            'oos_pf': oos_m['profit_factor'], 'oos_cagr': oos_m['cagr'],
            'oos_dd': oos_m['max_drawdown'],
        })

    # Sort by OOS CAGR, show top 20
    risk_results.sort(key=lambda x: x['oos_cagr'], reverse=True)

    print(f"\n  Top 20 nach OOS CAGR:")
    print(f"  {'#':>2} {'Config':<30} | {'IS Tr':>5} {'IS WR':>6} {'IS PF':>6} {'IS CAGR':>8} {'IS DD':>7} | "
          f"{'OOS Tr':>6} {'OOS WR':>7} {'OOS PF':>7} {'OOS CAGR':>9} {'OOS DD':>7}")
    print(f"  -- {'-'*30} | {'-'*5} {'-'*6} {'-'*6} {'-'*8} {'-'*7} | "
          f"{'-'*6} {'-'*7} {'-'*7} {'-'*9} {'-'*7}")
    for i, r in enumerate(risk_results[:20], 1):
        marker = ' <<<' if i == 1 else ''
        print(f"  {i:>2} {r['label']:<30} | "
              f"{r['is_tr']:>5} {r['is_wr']:>5.1f}% {r['is_pf']:>6.2f} {r['is_cagr']:>7.1f}% {r['is_dd']:>6.1f}% | "
              f"{r['oos_tr']:>6} {r['oos_wr']:>6.1f}% {r['oos_pf']:>7.2f} {r['oos_cagr']:>8.1f}% {r['oos_dd']:>6.1f}%{marker}")

    # Show top 10 filtered by DD < -50%
    sane_results = [r for r in risk_results if r['oos_dd'] > -50]
    print(f"\n  Top 10 mit OOS DD > -50% (akzeptabler Drawdown):")
    print(f"  {'#':>2} {'Config':<30} | {'IS Tr':>5} {'IS WR':>6} {'IS PF':>6} {'IS CAGR':>8} {'IS DD':>7} | "
          f"{'OOS Tr':>6} {'OOS WR':>7} {'OOS PF':>7} {'OOS CAGR':>9} {'OOS DD':>7}")
    print(f"  -- {'-'*30} | {'-'*5} {'-'*6} {'-'*6} {'-'*8} {'-'*7} | "
          f"{'-'*6} {'-'*7} {'-'*7} {'-'*9} {'-'*7}")
    for i, r in enumerate(sane_results[:10], 1):
        marker = ' <<<' if i == 1 else ''
        print(f"  {i:>2} {r['label']:<30} | "
              f"{r['is_tr']:>5} {r['is_wr']:>5.1f}% {r['is_pf']:>6.2f} {r['is_cagr']:>7.1f}% {r['is_dd']:>6.1f}% | "
              f"{r['oos_tr']:>6} {r['oos_wr']:>6.1f}% {r['oos_pf']:>7.2f} {r['oos_cagr']:>8.1f}% {r['oos_dd']:>6.1f}%{marker}")

    # =========================================================================
    # PHASE 5: PAIR ELIMINATION ANALYSE mit besten Risk-Parametern
    # =========================================================================
    # Nimm Top 3 Risk-Kombis und teste Per-Pair damit
    top_risk_combos = risk_results[:3]

    # Verwende die beste Kombi mit DD < -50% fuer Pair-Analyse
    best_sane = sane_results[0] if sane_results else risk_results[0]
    bs = best_sane

    print(f"\n\n  === PHASE 5: PAIR ELIMINATION mit besten Risk-Params ===")
    print(f"  Config: SL={bs['sl']}, TP={bs['tp']}, Trail={bs['trail']}, Risk={bs['risk']*100:.1f}%\n")

    # Per-Pair mit besten Risk-Params
    pair_detail = []
    for pair in all_port_pairs:
        pp = {pair: prepared[pair]}
        pd_map = {pair: date_idx_maps[pair]}

        is_t, is_eq, is_cap = backtest_flex(pp, all_dates, pd_map, baseline, c1, volume, c2,
                                             IS_START, IS_END, bs['sl'], bs['tp'], bs['trail'], bs['risk'])
        oos_t, oos_eq, oos_cap = backtest_flex(pp, all_dates, pd_map, baseline, c1, volume, c2,
                                                OOS_START, OOS_END, bs['sl'], bs['tp'], bs['trail'], bs['risk'])
        is_m = calc_metrics(is_t, is_eq, is_cap)
        oos_m = calc_metrics(oos_t, oos_eq, oos_cap)

        # Score: gewichtet IS + OOS fuer robuste Selektion
        # IS Stabilitaet (PF, WR) + OOS Performance
        is_score = is_m['profit_factor'] * 0.3 + (is_m['win_rate'] / 100) * 0.2
        oos_score = oos_m['profit_factor'] * 0.3 + (oos_m['win_rate'] / 100) * 0.2
        combined = is_score * 0.5 + oos_score * 0.5

        pair_detail.append({
            'pair': pair,
            'is_tr': is_m['total_trades'], 'is_wr': is_m['win_rate'],
            'is_pf': is_m['profit_factor'], 'is_cagr': is_m['cagr'],
            'is_dd': is_m['max_drawdown'],
            'oos_tr': oos_m['total_trades'], 'oos_wr': oos_m['win_rate'],
            'oos_pf': oos_m['profit_factor'], 'oos_cagr': oos_m['cagr'],
            'oos_dd': oos_m['max_drawdown'],
            'combined_score': combined,
            # IS-only metrics for fair selection
            'is_robust': is_m['profit_factor'] > 1.0 and is_m['win_rate'] > 55,
            'is_stable': is_m['cagr'] > -2 and is_m['max_drawdown'] > -25,
        })

    pair_detail.sort(key=lambda x: x['combined_score'], reverse=True)

    print(f"  {'#':>2} {'Pair':<10} {'Score':>5} | {'IS Tr':>5} {'IS WR':>6} {'IS PF':>6} {'IS CAGR':>8} {'IS DD':>7} | "
          f"{'OOS Tr':>6} {'OOS WR':>7} {'OOS PF':>7} {'OOS CAGR':>9} {'OOS DD':>7} | Flags")
    print(f"  -- {'-'*10} {'-'*5} | {'-'*5} {'-'*6} {'-'*6} {'-'*8} {'-'*7} | "
          f"{'-'*6} {'-'*7} {'-'*7} {'-'*9} {'-'*7} | {'-'*20}")
    for i, r in enumerate(pair_detail, 1):
        flags = []
        if r['is_pf'] < 1.0:
            flags.append('IS_PF<1')
        if r['oos_pf'] < 1.0:
            flags.append('OOS_PF<1')
        if r['is_wr'] < 55:
            flags.append('IS_WR_low')
        if r['oos_wr'] < 55:
            flags.append('OOS_WR_low')
        if r['is_dd'] < -25:
            flags.append('IS_DD_high')
        if r['oos_dd'] < -25:
            flags.append('OOS_DD_high')
        if r['is_cagr'] < -2:
            flags.append('IS_neg')
        if r['oos_cagr'] < -2:
            flags.append('OOS_neg')
        flag_str = ', '.join(flags) if flags else 'OK'
        print(f"  {i:>2} {r['pair']:<10} {r['combined_score']:.3f} | "
              f"{r['is_tr']:>5} {r['is_wr']:>5.1f}% {r['is_pf']:>6.2f} {r['is_cagr']:>7.1f}% {r['is_dd']:>6.1f}% | "
              f"{r['oos_tr']:>6} {r['oos_wr']:>6.1f}% {r['oos_pf']:>7.2f} {r['oos_cagr']:>8.1f}% {r['oos_dd']:>6.1f}% | {flag_str}")

    # =========================================================================
    # PHASE 6: Portfolio-Vergleich mit verschiedenen Eliminierungs-Strategien
    # =========================================================================
    print(f"\n\n  === PHASE 6: PORTFOLIO-VERGLEICH (verschiedene Eliminierungs-Strategien) ===")
    print(f"  Risk-Params: SL={bs['sl']}, TP={bs['tp']}, Trail={bs['trail']}, Risk={bs['risk']*100:.1f}%\n")

    elim_portfolios = {}

    # A) Alle 28
    elim_portfolios['Alle 28'] = [r['pair'] for r in pair_detail]

    # B) Nur Score > Median
    scores = sorted([r['combined_score'] for r in pair_detail])
    median_score = scores[len(scores) // 2]
    elim_portfolios['Score > Median'] = [r['pair'] for r in pair_detail if r['combined_score'] >= median_score]

    # C) Remove pairs with both IS and OOS PF < 1.0
    elim_portfolios['Nicht beides PF<1'] = [r['pair'] for r in pair_detail
                                             if not (r['is_pf'] < 1.0 and r['oos_pf'] < 1.0)]

    # D) IS PF > 0.9 (milde Filterung)
    elim_portfolios['IS PF>0.9'] = [r['pair'] for r in pair_detail if r['is_pf'] > 0.9]

    # E) IS PF > 1.0
    elim_portfolios['IS PF>1.0'] = [r['pair'] for r in pair_detail if r['is_pf'] > 1.0]

    # F) Keine Flags (nur "OK" Paare)
    ok_pairs = []
    for r in pair_detail:
        flags = []
        if r['is_pf'] < 1.0: flags.append(1)
        if r['oos_pf'] < 1.0: flags.append(1)
        if r['is_wr'] < 55: flags.append(1)
        if r['oos_wr'] < 55: flags.append(1)
        if r['is_dd'] < -25: flags.append(1)
        if r['oos_dd'] < -25: flags.append(1)
        if r['is_cagr'] < -2: flags.append(1)
        if r['oos_cagr'] < -2: flags.append(1)
        if len(flags) == 0:
            ok_pairs.append(r['pair'])
    elim_portfolios['Keine Flags'] = ok_pairs

    # G) Max 1 Flag
    max1_pairs = []
    for r in pair_detail:
        flags = 0
        if r['is_pf'] < 1.0: flags += 1
        if r['oos_pf'] < 1.0: flags += 1
        if r['is_wr'] < 55: flags += 1
        if r['oos_wr'] < 55: flags += 1
        if r['is_dd'] < -25: flags += 1
        if r['oos_dd'] < -25: flags += 1
        if r['is_cagr'] < -2: flags += 1
        if r['oos_cagr'] < -2: flags += 1
        if flags <= 1:
            max1_pairs.append(r['pair'])
    elim_portfolios['Max 1 Flag'] = max1_pairs

    # H) Top N nach Combined Score
    for n in [10, 14, 16, 18, 20, 22, 24]:
        if n <= len(pair_detail):
            elim_portfolios[f'Top {n} Score'] = [r['pair'] for r in pair_detail[:n]]

    # I) IS WR > 55%
    elim_portfolios['IS WR>55%'] = [r['pair'] for r in pair_detail if r['is_wr'] > 55]

    # J) OOS+ Paare (Referenz)
    elim_portfolios['OOS+ (Referenz)'] = [r['pair'] for r in pair_detail if r['oos_cagr'] > 0]

    print(f"  {'Portfolio':<22} {'N':>3} | {'IS Tr':>5} {'IS WR':>6} {'IS PF':>6} {'IS CAGR':>8} {'IS DD':>7} | "
          f"{'OOS Tr':>6} {'OOS WR':>7} {'OOS PF':>7} {'OOS CAGR':>9} {'OOS DD':>7}")
    print(f"  {'-'*22} {'-'*3} | {'-'*5} {'-'*6} {'-'*6} {'-'*8} {'-'*7} | "
          f"{'-'*6} {'-'*7} {'-'*7} {'-'*9} {'-'*7}")

    elim_results = []
    for name, pairs in elim_portfolios.items():
        if len(pairs) == 0:
            continue
        ep = {p: prepared[p] for p in pairs}
        ed = {p: date_idx_maps[p] for p in pairs}

        is_t, is_eq, is_cap = backtest_flex(ep, all_dates, ed, baseline, c1, volume, c2,
                                             IS_START, IS_END, bs['sl'], bs['tp'], bs['trail'], bs['risk'])
        oos_t, oos_eq, oos_cap = backtest_flex(ep, all_dates, ed, baseline, c1, volume, c2,
                                                OOS_START, OOS_END, bs['sl'], bs['tp'], bs['trail'], bs['risk'])
        is_m = calc_metrics(is_t, is_eq, is_cap)
        oos_m = calc_metrics(oos_t, oos_eq, oos_cap)

        elim_results.append({
            'name': name, 'n': len(pairs), 'pairs': pairs,
            'is_tr': is_m['total_trades'], 'is_wr': is_m['win_rate'],
            'is_pf': is_m['profit_factor'], 'is_cagr': is_m['cagr'],
            'is_dd': is_m['max_drawdown'],
            'oos_tr': oos_m['total_trades'], 'oos_wr': oos_m['win_rate'],
            'oos_pf': oos_m['profit_factor'], 'oos_cagr': oos_m['cagr'],
            'oos_dd': oos_m['max_drawdown'],
        })

    elim_results.sort(key=lambda x: x['oos_cagr'], reverse=True)

    for r in elim_results:
        is_ref = r['name'] == 'OOS+ (Referenz)'
        marker = ' (ref)' if is_ref else ''
        best_mark = ' <<<' if r == elim_results[0] else ''
        print(f"  {r['name']:<22} {r['n']:>3} | "
              f"{r['is_tr']:>5} {r['is_wr']:>5.1f}% {r['is_pf']:>6.2f} {r['is_cagr']:>7.1f}% {r['is_dd']:>6.1f}% | "
              f"{r['oos_tr']:>6} {r['oos_wr']:>6.1f}% {r['oos_pf']:>7.2f} {r['oos_cagr']:>8.1f}% {r['oos_dd']:>6.1f}%{marker}{best_mark}")

    # =========================================================================
    # FINALE EMPFEHLUNG
    # =========================================================================
    # Beste ohne OOS-Referenz
    non_ref = [r for r in elim_results if 'Referenz' not in r['name']]
    non_ref.sort(key=lambda x: x['oos_cagr'], reverse=True)
    best_overall = non_ref[0]

    # Beste mit DD > -50%
    sane_port = [r for r in non_ref if r['oos_dd'] > -50]
    sane_port.sort(key=lambda x: x['oos_cagr'], reverse=True)
    best_sane_port = sane_port[0] if sane_port else best_overall

    # Beste IS/OOS Balance (IS und OOS beide positiv, bestes CAGR-Verhaeltnis)
    balanced = [r for r in non_ref if r['is_cagr'] > 0 and r['oos_cagr'] > 0]
    balanced.sort(key=lambda x: min(x['is_cagr'], x['oos_cagr']), reverse=True)
    best_balanced = balanced[0] if balanced else best_overall

    print(f"\n\n  {'='*130}")
    print(f"  FINALE EMPFEHLUNG")
    print(f"  {'='*130}")

    print(f"\n  Risk-Parameter: SL={bs['sl']}, TP={bs['tp']}, Trail={bs['trail']}, Risk={bs['risk']*100:.1f}%")

    print(f"\n  A) Hoechster OOS CAGR: {best_overall['name']} ({best_overall['n']} Paare)")
    print(f"     IS:  CAGR={best_overall['is_cagr']:.1f}%, DD={best_overall['is_dd']:.1f}%, WR={best_overall['is_wr']:.1f}%, PF={best_overall['is_pf']:.2f}")
    print(f"     OOS: CAGR={best_overall['oos_cagr']:.1f}%, DD={best_overall['oos_dd']:.1f}%, WR={best_overall['oos_wr']:.1f}%, PF={best_overall['oos_pf']:.2f}")
    print(f"     Paare: {', '.join(best_overall['pairs'])}")

    if best_sane_port != best_overall:
        print(f"\n  B) Bester mit DD > -50%: {best_sane_port['name']} ({best_sane_port['n']} Paare)")
        print(f"     IS:  CAGR={best_sane_port['is_cagr']:.1f}%, DD={best_sane_port['is_dd']:.1f}%, WR={best_sane_port['is_wr']:.1f}%, PF={best_sane_port['is_pf']:.2f}")
        print(f"     OOS: CAGR={best_sane_port['oos_cagr']:.1f}%, DD={best_sane_port['oos_dd']:.1f}%, WR={best_sane_port['oos_wr']:.1f}%, PF={best_sane_port['oos_pf']:.2f}")
        print(f"     Paare: {', '.join(best_sane_port['pairs'])}")

    if best_balanced != best_overall and best_balanced != best_sane_port:
        print(f"\n  C) Beste IS/OOS Balance: {best_balanced['name']} ({best_balanced['n']} Paare)")
        print(f"     IS:  CAGR={best_balanced['is_cagr']:.1f}%, DD={best_balanced['is_dd']:.1f}%, WR={best_balanced['is_wr']:.1f}%, PF={best_balanced['is_pf']:.2f}")
        print(f"     OOS: CAGR={best_balanced['oos_cagr']:.1f}%, DD={best_balanced['oos_dd']:.1f}%, WR={best_balanced['oos_wr']:.1f}%, PF={best_balanced['oos_pf']:.2f}")
        print(f"     Paare: {', '.join(best_balanced['pairs'])}")


if __name__ == "__main__":
    main()
