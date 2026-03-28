"""
Test: BE-Trigger mit Tages-Delay (1H-Resolution)
=================================================
BE wird erst ab Tag X nach Entry aktiviert.
Am ersten Tag (und optional Tag 2) bleibt SL wo er ist.
Testet verschiedene Delays UND Buffer-Kombinationen.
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
from test_1h_be_trigger import load_all_1h
import config

ALL_PAIRS = sorted([
    "EURUSD", "GBPUSD", "AUDUSD", "NZDUSD", "USDCAD", "USDCHF", "USDJPY",
    "EURGBP", "EURAUD", "EURNZD", "EURCAD", "EURCHF", "EURJPY",
    "GBPAUD", "GBPNZD", "GBPCAD", "GBPCHF", "GBPJPY",
    "AUDNZD", "AUDCAD", "AUDCHF", "AUDJPY",
    "NZDCAD", "NZDCHF", "NZDJPY",
    "CADCHF", "CADJPY", "CHFJPY",
])

SL_ATR = 1.5
TP_ATR = 2.0
BE_TRIGGER = 0.10
BASE_RISK = 0.02
MAX_DIST = 3.0
PENDING_WINDOW = 7
DD_THRESHOLDS = [(-0.15, 0.75), (-0.25, 0.50), (-0.40, 0.25)]


def backtest(prepared, all_dates, date_idx_maps, baseline, c1, volume, c2,
             trade_start, trade_end, sl_buffer_atr, be_delay_days, h1_all):
    """
    sl_buffer_atr: SL nach BE = Entry - buffer*ATR (LONG)
    be_delay_days: BE erst ab Tag X nach Entry aktiv (0=sofort, 1=ab Tag 2, etc.)
    """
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
            close = df['close'].iat[idx]
            cur_atr = df['atr'].iat[idx]
            if cur_atr != cur_atr:
                cur_atr = trade.atr_at_entry

            # Berechne Tage seit Entry
            days_since_entry = (date - trade.entry_date).days
            be_active = days_since_entry > be_delay_days

            h1 = h1_all.get(pair, {}).get(date) if h1_all else None

            if trade.state == TradeState.OPEN:
                if h1 is not None:
                    h_highs, h_lows, h_closes = h1
                    n_candles = len(h_highs)
                    trade_closed = False
                    became_partial = False

                    for ci in range(n_candles):
                        hh = h_highs[ci]
                        hl = h_lows[ci]

                        if trade.direction == Signal.LONG:
                            if hl <= trade.current_sl:
                                _close_trade(trade, date, trade.current_sl, 'stop_loss', trade.risk_used)
                                capital += capital * trade.total_pnl_percent
                                trades.append(trade)
                                del open_t[pair]
                                trade_closed = True
                                break
                            tp = trade.entry_price + trade.atr_at_entry * TP_ATR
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
                            if be_active and trade.current_sl < trade.entry_price - sl_buffer_atr * trade.atr_at_entry:
                                be_trigger = trade.entry_price + BE_TRIGGER * trade.atr_at_entry
                                if hh >= be_trigger:
                                    trade.current_sl = trade.entry_price - sl_buffer_atr * trade.atr_at_entry
                        else:
                            if hh >= trade.current_sl:
                                _close_trade(trade, date, trade.current_sl, 'stop_loss', trade.risk_used)
                                capital += capital * trade.total_pnl_percent
                                trades.append(trade)
                                del open_t[pair]
                                trade_closed = True
                                break
                            tp = trade.entry_price - trade.atr_at_entry * TP_ATR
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
                            if be_active and trade.current_sl > trade.entry_price + sl_buffer_atr * trade.atr_at_entry:
                                be_trigger = trade.entry_price - BE_TRIGGER * trade.atr_at_entry
                                if hl <= be_trigger:
                                    trade.current_sl = trade.entry_price + sl_buffer_atr * trade.atr_at_entry

                    if trade_closed:
                        continue

                    if became_partial and pair in open_t:
                        tp_val = (trade.entry_price + trade.atr_at_entry * TP_ATR
                                  if trade.direction == Signal.LONG
                                  else trade.entry_price - trade.atr_at_entry * TP_ATR)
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
                                    ns = hc2 - cur_atr * 2.0
                                    if ns > trade.current_sl:
                                        trade.current_sl = ns
                                else:
                                    if hh2 >= trade.current_sl:
                                        _close_remaining(trade, date, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
                                        capital += capital * trade.total_pnl_percent
                                        trades.append(trade)
                                        del open_t[pair]
                                        break
                                    ns = hc2 + cur_atr * 2.0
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
                        tp = trade.entry_price + trade.atr_at_entry * TP_ATR
                        if high >= tp:
                            sl_d = abs(trade.entry_price - trade.initial_sl)
                            r = (tp - trade.entry_price) / sl_d if sl_d > 0 else 0
                            trade.partial_pnl_percent = trade.risk_used * r * 1.0
                            trade.current_sl = trade.entry_price
                            trade.state = TradeState.PARTIAL
                            trade.tp_date = date
                            trade.tp_price = tp
                        elif be_active and trade.current_sl < trade.entry_price - sl_buffer_atr * trade.atr_at_entry:
                            be_trigger = trade.entry_price + BE_TRIGGER * trade.atr_at_entry
                            if high >= be_trigger:
                                trade.current_sl = trade.entry_price - sl_buffer_atr * trade.atr_at_entry
                    else:
                        if high >= trade.current_sl:
                            _close_trade(trade, date, trade.current_sl, 'stop_loss', trade.risk_used)
                            capital += capital * trade.total_pnl_percent
                            trades.append(trade)
                            del open_t[pair]
                            continue
                        tp = trade.entry_price - trade.atr_at_entry * TP_ATR
                        if low <= tp:
                            sl_d = abs(trade.entry_price - trade.initial_sl)
                            r = (trade.entry_price - tp) / sl_d if sl_d > 0 else 0
                            trade.partial_pnl_percent = trade.risk_used * r * 1.0
                            trade.current_sl = trade.entry_price
                            trade.state = TradeState.PARTIAL
                            trade.tp_date = date
                            trade.tp_price = tp
                        elif be_active and trade.current_sl > trade.entry_price + sl_buffer_atr * trade.atr_at_entry:
                            be_trigger = trade.entry_price - BE_TRIGGER * trade.atr_at_entry
                            if low <= be_trigger:
                                trade.current_sl = trade.entry_price + sl_buffer_atr * trade.atr_at_entry

            elif trade.state == TradeState.PARTIAL:
                if h1 is not None:
                    h_highs, h_lows, h_closes = h1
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
                            ns = hc - cur_atr * 2.0
                            if ns > trade.current_sl:
                                trade.current_sl = ns
                        else:
                            if hh >= trade.current_sl:
                                _close_remaining(trade, date, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
                                capital += capital * trade.total_pnl_percent
                                trades.append(trade)
                                del open_t[pair]
                                break
                            ns = hc + cur_atr * 2.0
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
            sl = cp - atr * SL_ATR if p_dir == Signal.LONG else cp + atr * SL_ATR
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
    print('Lade Daten...')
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

    print('Lade 1H Daten...')
    h1_all = load_all_1h('data/1HCSV')
    print(f'{len(h1_all)} Paare mit 1H Daten')

    # Kombinationen: Delay (Tage) x Buffer (ATR)
    configs = [
        # Delay 0 (sofort) - Referenz
        (0, 0.00, 'Delay=0 Buf=0.00'),
        (0, 0.05, 'Delay=0 Buf=0.05'),
        # Delay 1 (ab Tag 2)
        (1, 0.00, 'Delay=1 Buf=0.00'),
        (1, 0.03, 'Delay=1 Buf=0.03'),
        (1, 0.05, 'Delay=1 Buf=0.05'),
        (1, 0.07, 'Delay=1 Buf=0.07'),
        (1, 0.10, 'Delay=1 Buf=0.10'),
        (1, 0.15, 'Delay=1 Buf=0.15'),
        (1, 0.20, 'Delay=1 Buf=0.20'),
        # Delay 2 (ab Tag 3)
        (2, 0.00, 'Delay=2 Buf=0.00'),
        (2, 0.05, 'Delay=2 Buf=0.05'),
        (2, 0.10, 'Delay=2 Buf=0.10'),
        (2, 0.15, 'Delay=2 Buf=0.15'),
        # Delay 3 (ab Tag 4)
        (3, 0.00, 'Delay=3 Buf=0.00'),
        (3, 0.05, 'Delay=3 Buf=0.05'),
        (3, 0.10, 'Delay=3 Buf=0.10'),
    ]

    print()
    print('=' * 150)
    print(f'  BE-TRIGGER 0.10 ATR MIT DELAY + BUFFER (1H-Resolution)')
    print(f'  Delay=X: BE wird erst ab Tag X+1 nach Entry aktiviert')
    print(f'  Buffer=Y: SL geht zu Entry - Y*ATR (statt Entry)')
    print('=' * 150)

    results = []

    for delay, buf, label in configs:
        print(f'  Testing {label}...', end=' ', flush=True)

        is_t, is_eq, is_cap = backtest(prepared, all_dates, date_idx_maps,
                                        baseline, c1, volume, c2,
                                        '2010-01-01', '2018-12-31', buf, delay, h1_all)
        oos_t, oos_eq, oos_cap = backtest(prepared, all_dates, date_idx_maps,
                                           baseline, c1, volume, c2,
                                           '2019-01-01', '2025-12-31', buf, delay, h1_all)
        full_t, full_eq, full_cap = backtest(prepared, all_dates, date_idx_maps,
                                              baseline, c1, volume, c2,
                                              '2010-01-01', '2025-12-31', buf, delay, h1_all)

        is_m = calc_metrics(is_t, is_eq, is_cap)
        oos_m = calc_metrics(oos_t, oos_eq, oos_cap)
        full_m = calc_metrics(full_t, full_eq, full_cap)

        wins = sum(1 for t in full_t if t.total_pnl_percent > 0)
        losses = sum(1 for t in full_t if t.total_pnl_percent < 0)
        be_exits = sum(1 for t in full_t if t.total_pnl_percent == 0)

        pair_pnl = {}
        for t in full_t:
            pair_pnl[t.pair] = pair_pnl.get(t.pair, 0) + t.total_pnl_percent * 100
        pos_p = sum(1 for v in pair_pnl.values() if v > 0)
        neg_p = sum(1 for v in pair_pnl.values() if v <= 0)

        oos_ratio = oos_m['cagr'] / abs(oos_m['max_drawdown']) if oos_m['max_drawdown'] != 0 else 0

        results.append({
            'delay': delay, 'buf': buf, 'label': label,
            'is_cagr': is_m['cagr'], 'is_dd': is_m['max_drawdown'], 'is_pf': is_m['profit_factor'],
            'oos_cagr': oos_m['cagr'], 'oos_dd': oos_m['max_drawdown'], 'oos_pf': oos_m['profit_factor'],
            'full_cagr': full_m['cagr'], 'full_dd': full_m['max_drawdown'], 'full_pf': full_m['profit_factor'],
            'wins': wins, 'losses': losses, 'be_exits': be_exits,
            'trades': full_m['total_trades'], 'wr': full_m['win_rate'],
            'pos_p': pos_p, 'neg_p': neg_p,
            'oos_ratio': oos_ratio, 'full_cap': full_cap,
        })
        print(f'OOS CAGR={oos_m["cagr"]:+.1f}% DD={oos_m["max_drawdown"]:.1f}% C/D={oos_ratio:.2f}')

    print()
    print('=' * 150)
    print('  ERGEBNIS-TABELLE (sortiert nach OOS CAGR/DD)')
    print('=' * 150)
    print(f'  {"Config":<20s} {"IS CAGR":>8s} {"IS DD":>7s} {"IS PF":>6s}  '
          f'{"OOS CAGR":>9s} {"OOS DD":>7s} {"OOS PF":>7s}  '
          f'{"FULL CAGR":>10s} {"FULL DD":>8s}  '
          f'{"W":>4s} {"L":>4s} {"BE":>5s} {"WR":>5s} '
          f'{"+P":>3s} {"-P":>3s} {"OOS C/D":>8s} {"Endkapital":>14s}')
    print(f'  {"-"*20} {"-"*8} {"-"*7} {"-"*6}  '
          f'{"-"*9} {"-"*7} {"-"*7}  '
          f'{"-"*10} {"-"*8}  '
          f'{"-"*4} {"-"*4} {"-"*5} {"-"*5} '
          f'{"-"*3} {"-"*3} {"-"*8} {"-"*14}')

    best_ratio = max(x['oos_ratio'] for x in results)
    for r in sorted(results, key=lambda x: x['oos_ratio'], reverse=True):
        marker = ' <-- BEST' if r['oos_ratio'] == best_ratio else ''
        print(f'  {r["label"]:<20s} {r["is_cagr"]:>+7.1f}% {r["is_dd"]:>6.1f}% {r["is_pf"]:>5.2f}  '
              f'{r["oos_cagr"]:>+8.1f}% {r["oos_dd"]:>6.1f}% {r["oos_pf"]:>6.2f}  '
              f'{r["full_cagr"]:>+9.1f}% {r["full_dd"]:>7.1f}%  '
              f'{r["wins"]:>4d} {r["losses"]:>4d} {r["be_exits"]:>5d} {r["wr"]:>4.1f}% '
              f'{r["pos_p"]:>3d} {r["neg_p"]:>3d} {r["oos_ratio"]:>7.2f} {r["full_cap"]:>14,.0f}{marker}')

    print()
    print('  REFERENZ: KEIN BE (1H): OOS CAGR=+26.1% DD=-50.5% C/D=0.52')
    print()
