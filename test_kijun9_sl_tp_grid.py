"""
Kijun(9) Baseline: SL x TP Grid-Optimierung
============================================
Baseline=Kijun(9), alle anderen Parameter fix.
SL: 0.25-2.00 ATR (0.25 Schritte = 8 Stufen)
TP: 0.50-4.00 ATR (0.50 Schritte = 8 Stufen)
= 64 Kombinationen, danach Feintuning um den Sweet Spot.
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

ACTIVE_PAIRS = sorted([
    "EURUSD", "AUDUSD", "NZDUSD", "USDCAD", "USDJPY",
    "EURGBP", "EURAUD", "EURNZD", "EURCAD", "EURJPY",
    "GBPAUD", "GBPNZD", "GBPCAD", "GBPCHF", "GBPJPY",
    "AUDNZD", "AUDCAD", "AUDJPY",
    "NZDCHF", "NZDJPY",
    "CADCHF", "CADJPY", "CHFJPY",
    "NZDUSD",
])

ALL_PAIRS = sorted([
    "EURUSD", "GBPUSD", "AUDUSD", "NZDUSD", "USDCAD", "USDCHF", "USDJPY",
    "EURGBP", "EURAUD", "EURNZD", "EURCAD", "EURCHF", "EURJPY",
    "GBPAUD", "GBPNZD", "GBPCAD", "GBPCHF", "GBPJPY",
    "AUDNZD", "AUDCAD", "AUDCHF", "AUDJPY",
    "NZDCAD", "NZDCHF", "NZDJPY",
    "CADCHF", "CADJPY", "CHFJPY",
])

BASE_RISK = 0.02
TRAIL_ATR = 2.0
MAX_DIST = 3.0
PENDING_WINDOW = 7
DD_THRESHOLDS = [(-0.15, 0.75), (-0.25, 0.50), (-0.40, 0.25)]

BE_TRIGGER = 0.10
BE_BUFFER = 0.05
BE_START = 6
BE_END = 24


def load_1h_with_hours(folder='data/1HCSV'):
    h1_data = {}
    p = Path(folder)
    for pair in ALL_PAIRS:
        f60 = p / f'{pair}60.csv'
        f240 = p / f'{pair}240.csv'
        fp = f60 if f60.exists() else (f240 if f240.exists() else None)
        if fp is None:
            continue
        df = pd.read_csv(fp, sep='\t', header=None,
                         names=['datetime', 'open', 'high', 'low', 'close', 'volume'])
        df['datetime'] = pd.to_datetime(df['datetime'])
        df['date'] = df['datetime'].dt.date
        df['hour'] = df['datetime'].dt.hour
        grouped = {}
        for date_val, group in df.groupby('date'):
            date_ts = pd.Timestamp(date_val)
            g = group.sort_values('datetime')
            grouped[date_ts] = (g['high'].values, g['low'].values,
                                g['close'].values, g['hour'].values)
        h1_data[pair] = grouped
    return h1_data


def backtest_sl_tp(prepared, all_dates, date_idx_maps, baseline,
                   c1, c2, volume, h1_all, sl_atr, tp_atr):
    """Backtest mit konfigurierbarem SL und TP."""
    capital = config.INITIAL_CAPITAL
    peak_equity = capital
    ts = pd.Timestamp('2010-01-01')
    te = pd.Timestamp('2025-12-31')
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
            close_price = df['close'].iat[idx]
            cur_atr = df['atr'].iat[idx]
            if cur_atr != cur_atr:
                cur_atr = trade.atr_at_entry

            h1 = h1_all.get(pair, {}).get(date)

            if trade.state == TradeState.OPEN:
                if h1 is not None:
                    h_highs, h_lows, h_closes, h_hours = h1
                    n_candles = len(h_highs)
                    trade_closed = False
                    became_partial = False

                    for ci in range(n_candles):
                        hh = h_highs[ci]
                        hl = h_lows[ci]
                        hour = h_hours[ci]
                        be_allowed = BE_START <= hour < BE_END

                        if trade.direction == Signal.LONG:
                            if hl <= trade.current_sl:
                                _close_trade(trade, date, trade.current_sl, 'stop_loss', trade.risk_used)
                                capital += capital * trade.total_pnl_percent
                                trades.append(trade)
                                del open_t[pair]
                                trade_closed = True
                                break
                            tp = trade.entry_price + trade.atr_at_entry * tp_atr
                            if hh >= tp:
                                sl_d = abs(trade.entry_price - trade.initial_sl)
                                r = (tp - trade.entry_price) / sl_d if sl_d > 0 else 0
                                trade.partial_pnl_percent = trade.risk_used * r * 1.0
                                trade.current_sl = trade.entry_price
                                trade.state = TradeState.PARTIAL
                                trade.tp_date = date
                                trade.tp_price = tp
                                became_partial = True
                                break
                            be_sl_target = trade.entry_price - BE_BUFFER * trade.atr_at_entry
                            if be_allowed and trade.current_sl < be_sl_target:
                                be_trig_price = trade.entry_price + BE_TRIGGER * trade.atr_at_entry
                                if hh >= be_trig_price:
                                    trade.current_sl = be_sl_target
                        else:
                            if hh >= trade.current_sl:
                                _close_trade(trade, date, trade.current_sl, 'stop_loss', trade.risk_used)
                                capital += capital * trade.total_pnl_percent
                                trades.append(trade)
                                del open_t[pair]
                                trade_closed = True
                                break
                            tp = trade.entry_price - trade.atr_at_entry * tp_atr
                            if hl <= tp:
                                sl_d = abs(trade.entry_price - trade.initial_sl)
                                r = (trade.entry_price - tp) / sl_d if sl_d > 0 else 0
                                trade.partial_pnl_percent = trade.risk_used * r * 1.0
                                trade.current_sl = trade.entry_price
                                trade.state = TradeState.PARTIAL
                                trade.tp_date = date
                                trade.tp_price = tp
                                became_partial = True
                                break
                            be_sl_target = trade.entry_price + BE_BUFFER * trade.atr_at_entry
                            if be_allowed and trade.current_sl > be_sl_target:
                                be_trig_price = trade.entry_price - BE_TRIGGER * trade.atr_at_entry
                                if hl <= be_trig_price:
                                    trade.current_sl = be_sl_target

                    if trade_closed:
                        continue
                    if became_partial and pair in open_t:
                        tp_val = (trade.entry_price + trade.atr_at_entry * tp_atr
                                  if trade.direction == Signal.LONG
                                  else trade.entry_price - trade.atr_at_entry * tp_atr)
                        tp_ci = -1
                        for ci2 in range(n_candles):
                            if trade.direction == Signal.LONG and h_highs[ci2] >= tp_val:
                                tp_ci = ci2
                                break
                            elif trade.direction == Signal.SHORT and h_lows[ci2] <= tp_val:
                                tp_ci = ci2
                                break
                        if tp_ci >= 0:
                            for ci2 in range(tp_ci + 1, n_candles):
                                hh2 = h_highs[ci2]
                                hl2 = h_lows[ci2]
                                hc2 = h_closes[ci2]
                                if trade.direction == Signal.LONG:
                                    if hl2 <= trade.current_sl:
                                        _close_remaining(trade, date, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
                                        capital += capital * trade.total_pnl_percent
                                        trades.append(trade)
                                        del open_t[pair]
                                        break
                                    ns = hc2 - cur_atr * TRAIL_ATR
                                    if ns > trade.current_sl:
                                        trade.current_sl = ns
                                else:
                                    if hh2 >= trade.current_sl:
                                        _close_remaining(trade, date, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
                                        capital += capital * trade.total_pnl_percent
                                        trades.append(trade)
                                        del open_t[pair]
                                        break
                                    ns = hc2 + cur_atr * TRAIL_ATR
                                    if ns < trade.current_sl:
                                        trade.current_sl = ns
                else:
                    high = df['high'].iat[idx]
                    low = df['low'].iat[idx]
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

            elif trade.state == TradeState.PARTIAL:
                if h1 is not None:
                    h_highs, h_lows, h_closes = h1[0], h1[1], h1[2]
                    for ci in range(len(h_highs)):
                        hh = h_highs[ci]
                        hl = h_lows[ci]
                        hc = h_closes[ci]
                        if trade.direction == Signal.LONG:
                            if hl <= trade.current_sl:
                                _close_remaining(trade, date, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
                                capital += capital * trade.total_pnl_percent
                                trades.append(trade)
                                del open_t[pair]
                                break
                            ns = hc - cur_atr * TRAIL_ATR
                            if ns > trade.current_sl:
                                trade.current_sl = ns
                        else:
                            if hh >= trade.current_sl:
                                _close_remaining(trade, date, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
                                capital += capital * trade.total_pnl_percent
                                trades.append(trade)
                                del open_t[pair]
                                break
                            ns = hc + cur_atr * TRAIL_ATR
                            if ns < trade.current_sl:
                                trade.current_sl = ns
                else:
                    high = df['high'].iat[idx]
                    low = df['low'].iat[idx]
                    if trade.direction == Signal.LONG:
                        if low <= trade.current_sl:
                            _close_remaining(trade, date, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
                            capital += capital * trade.total_pnl_percent
                            trades.append(trade)
                            del open_t[pair]
                            continue
                        ns = close_price - cur_atr * TRAIL_ATR
                        if ns > trade.current_sl:
                            trade.current_sl = ns
                    else:
                        if high >= trade.current_sl:
                            _close_remaining(trade, date, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
                            capital += capital * trade.total_pnl_percent
                            trades.append(trade)
                            del open_t[pair]
                            continue
                        ns = close_price + cur_atr * TRAIL_ATR
                        if ns < trade.current_sl:
                            trade.current_sl = ns

        if capital > peak_equity:
            peak_equity = capital

        for pair in ACTIVE_PAIRS:
            if pair not in prepared:
                continue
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
            if c1.get_signal(df, idx) != p_dir:
                pending[pair] = (p_dir, p_days - 1)
                continue
            if c2.get_signal(df, idx) != p_dir:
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
    t0 = datetime.now()
    print('Lade Daten...')
    all_data = load_all_pairs('data')

    baseline = BASELINES['kijun_sen'](period=9)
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

    print('Lade 1H Daten...')
    h1_all = load_1h_with_hours('data/1HCSV')
    print(f'{len(h1_all)} Paare mit 1H Daten geladen')

    # =====================================================
    # Phase 1: Grober Grid - SL x TP
    # =====================================================
    sl_values = [0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 1.75, 2.00]
    tp_values = [0.50, 1.00, 1.50, 2.00, 2.50, 3.00, 3.50, 4.00]

    total = len(sl_values) * len(tp_values)
    print(f'\n{"="*130}')
    print(f'  PHASE 1: GROBER GRID - Kijun(9) SL x TP ({total} Configs)')
    print(f'{"="*130}')

    results = []
    cnt = 0

    for sl in sl_values:
        for tp in tp_values:
            cnt += 1
            print(f'  [{cnt}/{total}] SL={sl:.2f} TP={tp:.2f}...', end=' ', flush=True)

            t, e, cap = backtest_sl_tp(prepared, all_dates, date_idx_maps,
                                        baseline, c1, c2, volume, h1_all, sl, tp)
            m = calc_metrics(t, e, cap)
            ratio = m['cagr'] / abs(m['max_drawdown']) if m['max_drawdown'] != 0 else 0

            results.append({
                'sl': sl, 'tp': tp,
                'cagr': m['cagr'], 'dd': m['max_drawdown'],
                'pf': m['profit_factor'], 'ratio': ratio,
                'trades': m['total_trades'], 'wr': m['win_rate'],
            })
            print(f'CAGR={m["cagr"]:+.1f}% DD={m["max_drawdown"]:.1f}% PF={m["profit_factor"]:.2f} C/D={ratio:.2f}')

    # Top 15 nach PF
    results_sorted = sorted(results, key=lambda x: x['pf'], reverse=True)

    print(f'\n{"="*130}')
    print(f'  PHASE 1: TOP 15 nach PF')
    print(f'{"="*130}')
    print(f'  {"#":>3s} {"SL":>6s} {"TP":>6s} {"R:R":>6s} {"CAGR":>8s} {"MaxDD":>8s} {"PF":>6s} '
          f'{"C/D":>7s} {"Trades":>7s} {"WR":>6s}')
    print(f'  {"---":>3s} {"-"*6} {"-"*6} {"-"*6} {"-"*8} {"-"*8} {"-"*6} {"-"*7} {"-"*7} {"-"*6}')

    for rank, r in enumerate(results_sorted[:15], 1):
        rr = r['tp'] / r['sl'] if r['sl'] > 0 else 0
        marker = ' <-- ALMA REF' if r['sl'] == 0.75 and r['tp'] == 2.00 else ''
        print(f'  {rank:>3d} {r["sl"]:>5.2f} {r["tp"]:>5.2f} {rr:>5.1f} {r["cagr"]:>+7.1f}% {r["dd"]:>7.1f}% '
              f'{r["pf"]:>5.2f} {r["ratio"]:>6.2f} {r["trades"]:>7d} {r["wr"]:>5.1f}%{marker}')

    # Heatmap PF
    print(f'\n{"="*130}')
    print(f'  HEATMAP: PF nach SL x TP')
    print(f'{"="*130}')
    sl_tp_label = 'SL\\TP'
    header = f'  {sl_tp_label:>8s}'
    for tp in tp_values:
        header += f'  TP={tp:.1f}'
    print(header)
    print('  ' + '-' * (8 + 8 * len(tp_values)))
    for sl in sl_values:
        row = f'  SL={sl:.2f}'
        for tp in tp_values:
            match = [r for r in results if r['sl'] == sl and r['tp'] == tp]
            if match:
                row += f'  {match[0]["pf"]:>5.2f} '
            else:
                row += '       -'
        print(row)

    # Heatmap C/D
    print(f'\n  HEATMAP: C/D nach SL x TP')
    print('  ' + '-' * (8 + 8 * len(tp_values)))
    header = f'  {sl_tp_label:>8s}'
    for tp in tp_values:
        header += f'  TP={tp:.1f}'
    print(header)
    print('  ' + '-' * (8 + 8 * len(tp_values)))
    for sl in sl_values:
        row = f'  SL={sl:.2f}'
        for tp in tp_values:
            match = [r for r in results if r['sl'] == sl and r['tp'] == tp]
            if match:
                row += f'  {match[0]["ratio"]:>5.2f} '
            else:
                row += '       -'
        print(row)

    # =====================================================
    # Phase 2: Feintuning um den besten Sweet Spot
    # =====================================================
    best = results_sorted[0]
    best_sl = best['sl']
    best_tp = best['tp']
    print(f'\n  Phase 1 Bester: SL={best_sl:.2f} TP={best_tp:.2f} PF={best["pf"]:.2f}')

    # Fine grid: +/- 0.15 um best SL, +/- 0.30 um best TP, in 0.05er Schritten
    fine_sls = sorted(set([round(best_sl + d, 2) for d in
                           [-0.15, -0.10, -0.05, 0, 0.05, 0.10, 0.15]
                           if best_sl + d >= 0.20]))
    fine_tps = sorted(set([round(best_tp + d, 2) for d in
                           [-0.30, -0.20, -0.10, 0, 0.10, 0.20, 0.30]
                           if best_tp + d >= 0.30]))

    # Remove already tested combos
    fine_configs = [(sl, tp) for sl in fine_sls for tp in fine_tps
                    if not any(r['sl'] == sl and r['tp'] == tp for r in results)]

    total2 = len(fine_configs)
    if total2 > 0:
        print(f'\n{"="*130}')
        print(f'  PHASE 2: FEINTUNING um SL={best_sl:.2f} TP={best_tp:.2f} ({total2} neue Configs)')
        print(f'{"="*130}')

        for i, (sl, tp) in enumerate(fine_configs):
            print(f'  [{i+1}/{total2}] SL={sl:.2f} TP={tp:.2f}...', end=' ', flush=True)

            t, e, cap = backtest_sl_tp(prepared, all_dates, date_idx_maps,
                                        baseline, c1, c2, volume, h1_all, sl, tp)
            m = calc_metrics(t, e, cap)
            ratio = m['cagr'] / abs(m['max_drawdown']) if m['max_drawdown'] != 0 else 0

            results.append({
                'sl': sl, 'tp': tp,
                'cagr': m['cagr'], 'dd': m['max_drawdown'],
                'pf': m['profit_factor'], 'ratio': ratio,
                'trades': m['total_trades'], 'wr': m['win_rate'],
            })
            print(f'CAGR={m["cagr"]:+.1f}% DD={m["max_drawdown"]:.1f}% PF={m["profit_factor"]:.2f} C/D={ratio:.2f}')

    # Final ranking
    all_sorted = sorted(results, key=lambda x: x['pf'], reverse=True)

    print(f'\n{"="*130}')
    print(f'  FINALE TOP 15 nach PF (Phase 1 + 2)')
    print(f'{"="*130}')
    print(f'  {"#":>3s} {"SL":>6s} {"TP":>6s} {"R:R":>6s} {"CAGR":>8s} {"MaxDD":>8s} {"PF":>6s} '
          f'{"C/D":>7s} {"Trades":>7s} {"WR":>6s}')
    print(f'  {"---":>3s} {"-"*6} {"-"*6} {"-"*6} {"-"*8} {"-"*8} {"-"*6} {"-"*7} {"-"*7} {"-"*6}')

    for rank, r in enumerate(all_sorted[:15], 1):
        rr = r['tp'] / r['sl'] if r['sl'] > 0 else 0
        print(f'  {rank:>3d} {r["sl"]:>5.2f} {r["tp"]:>5.2f} {rr:>5.1f} {r["cagr"]:>+7.1f}% {r["dd"]:>7.1f}% '
              f'{r["pf"]:>5.2f} {r["ratio"]:>6.2f} {r["trades"]:>7d} {r["wr"]:>5.1f}%')

    # Final ranking nach C/D
    all_cd = sorted(results, key=lambda x: x['ratio'], reverse=True)

    print(f'\n{"="*130}')
    print(f'  FINALE TOP 15 nach C/D (Phase 1 + 2)')
    print(f'{"="*130}')
    print(f'  {"#":>3s} {"SL":>6s} {"TP":>6s} {"R:R":>6s} {"CAGR":>8s} {"MaxDD":>8s} {"PF":>6s} '
          f'{"C/D":>7s} {"Trades":>7s} {"WR":>6s}')
    print(f'  {"---":>3s} {"-"*6} {"-"*6} {"-"*6} {"-"*8} {"-"*8} {"-"*6} {"-"*7} {"-"*7} {"-"*6}')

    for rank, r in enumerate(all_cd[:15], 1):
        rr = r['tp'] / r['sl'] if r['sl'] > 0 else 0
        print(f'  {rank:>3d} {r["sl"]:>5.2f} {r["tp"]:>5.2f} {rr:>5.1f} {r["cagr"]:>+7.1f}% {r["dd"]:>7.1f}% '
              f'{r["pf"]:>5.2f} {r["ratio"]:>6.2f} {r["trades"]:>7d} {r["wr"]:>5.1f}%')

    # Vergleich mit ALMA(70) Referenz
    print(f'\n{"="*130}')
    print(f'  VERGLEICH: Kijun(9) Best vs ALMA(70) aktuell')
    print(f'{"="*130}')
    best_final = all_sorted[0]
    rr_best = best_final['tp'] / best_final['sl'] if best_final['sl'] > 0 else 0
    print(f'  Kijun(9)  SL={best_final["sl"]:.2f} TP={best_final["tp"]:.2f} (R:R=1:{rr_best:.1f}):')
    print(f'    CAGR={best_final["cagr"]:+.1f}%  DD={best_final["dd"]:.1f}%  PF={best_final["pf"]:.2f}  C/D={best_final["ratio"]:.2f}')
    print(f'  ALMA(70)  SL=0.75 TP=2.00 (R:R=1:2.7):')
    print(f'    CAGR=+67.6%  DD=-38.1%  PF=1.44  C/D=1.77')

    elapsed = (datetime.now() - t0).total_seconds()
    print(f'\n  Gesamtzeit: {elapsed:.0f}s')
