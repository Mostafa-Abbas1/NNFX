"""
Test: Verschiedene SL-Groessen (ATR-Multiplikator)
Aktuell: SL = 1.5 ATR, TP = 2.0 ATR
TP wird proportional angepasst: TP = SL * (2.0/1.5) = SL * 1.333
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

ALL_PAIRS = sorted([
    "EURUSD", "GBPUSD", "AUDUSD", "NZDUSD", "USDCAD", "USDCHF", "USDJPY",
    "EURGBP", "EURAUD", "EURNZD", "EURCAD", "EURCHF", "EURJPY",
    "GBPAUD", "GBPNZD", "GBPCAD", "GBPCHF", "GBPJPY",
    "AUDNZD", "AUDCAD", "AUDCHF", "AUDJPY",
    "NZDCAD", "NZDCHF", "NZDJPY",
    "CADCHF", "CADJPY", "CHFJPY",
])

BE_ATR = 0.10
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
                        trade.tp_date = date
                        trade.tp_price = tp
                    elif trade.current_sl < trade.entry_price:
                        be_level = trade.entry_price + BE_ATR * trade.atr_at_entry
                        if high >= be_level:
                            trade.current_sl = trade.entry_price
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
                        trade.tp_date = date
                        trade.tp_price = tp
                    elif trade.current_sl > trade.entry_price:
                        be_level = trade.entry_price - BE_ATR * trade.atr_at_entry
                        if low <= be_level:
                            trade.current_sl = trade.entry_price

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


if __name__ == '__main__':
    print('=' * 130)
    print('  TEST: SL-GROESSE (ATR-Multiplikator)')
    print('  28 Paare | BE@0.10ATR | TP proportional (TP = SL * 1.333)')
    print('=' * 130)

    print('\n  Lade Daten...')
    all_data = load_all_pairs('data')

    baseline = BASELINES['alma'](period=70)
    c1 = CONFIRMATIONS['cci'](period=20)
    c2 = CONFIRMATIONS['stochastic'](k_period=14, d_period=3, smooth=5)
    volume = VOLUME_INDICATORS['wae']()

    prepared = {}
    date_idx_maps = {}
    for pair in ALL_PAIRS:
        if pair not in all_data:
            continue
        df = all_data[pair].copy()
        df['atr'] = calculate_atr(df, config.ATR_PERIOD)
        df = baseline.calculate(df)
        df = c1.calculate(df)
        df = c2.calculate(df)
        df = volume.calculate(df)
        prepared[pair] = df
        date_idx_maps[pair] = {d: i for i, d in enumerate(df.index)}

    all_dates = sorted(set().union(*[set(df.index.tolist()) for df in prepared.values()]))
    print(f'  {len(prepared)} Paare geladen\n')

    # SL values to test
    sl_values = [0.75, 1.00, 1.25, 1.50, 1.75, 2.00, 2.50, 3.00]

    results = []
    for sl in sl_values:
        tp = sl * (2.0 / 1.5)  # proportional TP
        label = f'SL={sl:.2f} TP={tp:.2f}'
        print(f'  Testing: {label}...')

        is_t, is_eq, is_cap = backtest(prepared, all_dates, date_idx_maps,
                                        baseline, c1, volume, c2,
                                        '2010-01-01', '2018-12-31', sl, tp)
        oos_t, oos_eq, oos_cap = backtest(prepared, all_dates, date_idx_maps,
                                           baseline, c1, volume, c2,
                                           '2019-01-01', '2025-12-31', sl, tp)
        full_t, full_eq, full_cap = backtest(prepared, all_dates, date_idx_maps,
                                              baseline, c1, volume, c2,
                                              '2010-01-01', '2025-12-31', sl, tp)

        is_m = calc_metrics(is_t, is_eq, is_cap)
        oos_m = calc_metrics(oos_t, oos_eq, oos_cap)
        full_m = calc_metrics(full_t, full_eq, full_cap)

        # Count trade types
        tp_wins = sum(1 for t in full_t if t.total_pnl_percent > 0)
        sl_losses = sum(1 for t in full_t if t.total_pnl_percent < 0)
        be_exits = sum(1 for t in full_t if t.total_pnl_percent == 0)

        # Per-pair
        pair_pnl = {}
        for t in full_t:
            if t.pair not in pair_pnl:
                pair_pnl[t.pair] = 0
            pair_pnl[t.pair] += t.total_pnl_percent * 100
        pos_pairs = sum(1 for v in pair_pnl.values() if v > 0)
        neg_pairs = sum(1 for v in pair_pnl.values() if v <= 0)

        results.append({
            'sl': sl, 'tp': tp, 'label': label,
            'is': is_m, 'oos': oos_m, 'full': full_m,
            'full_cap': full_cap,
            'tp_wins': tp_wins, 'sl_losses': sl_losses, 'be_exits': be_exits,
            'pos_pairs': pos_pairs, 'neg_pairs': neg_pairs,
        })

    # Also test with fixed TP=2.0 (not proportional)
    print('\n  --- Auch mit fixem TP=2.0 ATR ---\n')
    results_fixed = []
    for sl in sl_values:
        tp = 2.0  # fixed TP
        label = f'SL={sl:.2f} TP=2.00(fix)'
        print(f'  Testing: {label}...')

        is_t, is_eq, is_cap = backtest(prepared, all_dates, date_idx_maps,
                                        baseline, c1, volume, c2,
                                        '2010-01-01', '2018-12-31', sl, tp)
        oos_t, oos_eq, oos_cap = backtest(prepared, all_dates, date_idx_maps,
                                           baseline, c1, volume, c2,
                                           '2019-01-01', '2025-12-31', sl, tp)
        full_t, full_eq, full_cap = backtest(prepared, all_dates, date_idx_maps,
                                              baseline, c1, volume, c2,
                                              '2010-01-01', '2025-12-31', sl, tp)

        is_m = calc_metrics(is_t, is_eq, is_cap)
        oos_m = calc_metrics(oos_t, oos_eq, oos_cap)
        full_m = calc_metrics(full_t, full_eq, full_cap)

        tp_wins = sum(1 for t in full_t if t.total_pnl_percent > 0)
        sl_losses = sum(1 for t in full_t if t.total_pnl_percent < 0)
        be_exits = sum(1 for t in full_t if t.total_pnl_percent == 0)

        pair_pnl = {}
        for t in full_t:
            if t.pair not in pair_pnl:
                pair_pnl[t.pair] = 0
            pair_pnl[t.pair] += t.total_pnl_percent * 100
        pos_pairs = sum(1 for v in pair_pnl.values() if v > 0)
        neg_pairs = sum(1 for v in pair_pnl.values() if v <= 0)

        results_fixed.append({
            'sl': sl, 'tp': tp, 'label': label,
            'is': is_m, 'oos': oos_m, 'full': full_m,
            'full_cap': full_cap,
            'tp_wins': tp_wins, 'sl_losses': sl_losses, 'be_exits': be_exits,
            'pos_pairs': pos_pairs, 'neg_pairs': neg_pairs,
        })

    # Print proportional TP results
    print('\n\n')
    print('=' * 130)
    print('  A) PROPORTIONALER TP (TP = SL * 1.333, gleiche R:R ratio)')
    print('=' * 130)

    print(f"\n  {'SL ATR':>7} {'TP ATR':>7} | {'CAGR IS':>9} {'CAGR OOS':>10} {'CAGR Ges':>10} | {'DD IS':>7} {'DD OOS':>8} {'DD Ges':>8} | {'PF':>6} {'WR':>6} {'Trades':>7} | {'TP':>5} {'SL':>5} {'BE':>5} | {'CAGR/DD':>8} {'+Pair':>6} {'-Pair':>6}")
    print(f"  {'-'*7} {'-'*7} | {'-'*9} {'-'*10} {'-'*10} | {'-'*7} {'-'*8} {'-'*8} | {'-'*6} {'-'*6} {'-'*7} | {'-'*5} {'-'*5} {'-'*5} | {'-'*8} {'-'*6} {'-'*6}")

    for r in results:
        oos_ratio = r['oos']['cagr'] / abs(r['oos']['max_drawdown']) if r['oos']['max_drawdown'] != 0 else 0
        marker = ' <- AKTUELL' if r['sl'] == 1.50 else ''
        print(f"  {r['sl']:>7.2f} {r['tp']:>7.2f} | "
              f"{r['is']['cagr']:>+8.1f}% {r['oos']['cagr']:>+9.1f}% {r['full']['cagr']:>+9.1f}% | "
              f"{r['is']['max_drawdown']:>6.1f}% {r['oos']['max_drawdown']:>7.1f}% {r['full']['max_drawdown']:>7.1f}% | "
              f"{r['full']['profit_factor']:>6.2f} {r['full']['win_rate']:>5.1f}% {r['full']['total_trades']:>7d} | "
              f"{r['tp_wins']:>5d} {r['sl_losses']:>5d} {r['be_exits']:>5d} | "
              f"{oos_ratio:>8.2f} {r['pos_pairs']:>6d} {r['neg_pairs']:>6d}{marker}")

    # Print fixed TP results
    print('\n\n')
    print('=' * 130)
    print('  B) FIXER TP = 2.0 ATR (R:R aendert sich mit SL)')
    print('=' * 130)

    print(f"\n  {'SL ATR':>7} {'TP ATR':>7} | {'CAGR IS':>9} {'CAGR OOS':>10} {'CAGR Ges':>10} | {'DD IS':>7} {'DD OOS':>8} {'DD Ges':>8} | {'PF':>6} {'WR':>6} {'Trades':>7} | {'TP':>5} {'SL':>5} {'BE':>5} | {'CAGR/DD':>8} {'R:R':>5} {'+P':>4} {'-P':>4}")
    print(f"  {'-'*7} {'-'*7} | {'-'*9} {'-'*10} {'-'*10} | {'-'*7} {'-'*8} {'-'*8} | {'-'*6} {'-'*6} {'-'*7} | {'-'*5} {'-'*5} {'-'*5} | {'-'*8} {'-'*5} {'-'*4} {'-'*4}")

    for r in results_fixed:
        oos_ratio = r['oos']['cagr'] / abs(r['oos']['max_drawdown']) if r['oos']['max_drawdown'] != 0 else 0
        rr = r['tp'] / r['sl']
        marker = ' <- AKTUELL' if r['sl'] == 1.50 else ''
        print(f"  {r['sl']:>7.2f} {r['tp']:>7.2f} | "
              f"{r['is']['cagr']:>+8.1f}% {r['oos']['cagr']:>+9.1f}% {r['full']['cagr']:>+9.1f}% | "
              f"{r['is']['max_drawdown']:>6.1f}% {r['oos']['max_drawdown']:>7.1f}% {r['full']['max_drawdown']:>7.1f}% | "
              f"{r['full']['profit_factor']:>6.2f} {r['full']['win_rate']:>5.1f}% {r['full']['total_trades']:>7d} | "
              f"{r['tp_wins']:>5d} {r['sl_losses']:>5d} {r['be_exits']:>5d} | "
              f"{oos_ratio:>8.2f} {rr:>5.2f} {r['pos_pairs']:>4d} {r['neg_pairs']:>4d}{marker}")

    # Best overall
    print('\n\n')
    print('=' * 130)
    print('  FAZIT')
    print('=' * 130)

    all_results = results + results_fixed
    all_results.sort(key=lambda r: r['oos']['cagr'], reverse=True)

    print(f"\n  Top 5 nach OOS CAGR:")
    for i, r in enumerate(all_results[:5]):
        oos_ratio = r['oos']['cagr'] / abs(r['oos']['max_drawdown']) if r['oos']['max_drawdown'] != 0 else 0
        print(f"    {i+1}. {r['label']:<25s}  OOS: CAGR={r['oos']['cagr']:>+7.1f}%  DD={r['oos']['max_drawdown']:>6.1f}%  CAGR/DD={oos_ratio:.2f}  PF={r['oos']['profit_factor']:.2f}")

    print(f"\n  Top 5 nach OOS CAGR/DD:")
    all_results.sort(key=lambda r: r['oos']['cagr'] / abs(r['oos']['max_drawdown']) if r['oos']['max_drawdown'] != 0 else 0, reverse=True)
    for i, r in enumerate(all_results[:5]):
        oos_ratio = r['oos']['cagr'] / abs(r['oos']['max_drawdown']) if r['oos']['max_drawdown'] != 0 else 0
        print(f"    {i+1}. {r['label']:<25s}  OOS: CAGR={r['oos']['cagr']:>+7.1f}%  DD={r['oos']['max_drawdown']:>6.1f}%  CAGR/DD={oos_ratio:.2f}  PF={r['oos']['profit_factor']:.2f}")

    print()
