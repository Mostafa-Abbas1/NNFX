"""
Test: BE-Trigger Levels auf EURUSD mit 15min Validierung
=========================================================
Teste verschiedene BE-Trigger (0.10 - 1.00 ATR) jeweils:
  - 1H normal (BE auf 1H Kerzen)
  - 15min validiert (SL/TP/BE auf 15min Kerzen)
Zeitraum: 01.07.2022 - 30.12.2025
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np

from indicators.base import Signal, calculate_atr
from indicators.baselines import BASELINES
from indicators.confirmations import CONFIRMATIONS
from indicators.volume import VOLUME_INDICATORS
from current_strategy_summary import Trade, TradeState, _close_trade, _close_remaining
from test_rsi_confirmation import calc_metrics
import config

PAIR = "EURUSD"
SPREAD = 0.5 * 0.0001

SL_ATR = 1.5
TP_ATR = 2.0
TRAIL_ATR = 2.0
BE_BUFFER = 0.05
BE_START = 6
BE_END = 24
BASE_RISK = 0.01
MAX_DIST = 3.0
PENDING_DAYS = 7
DD_THRESHOLDS = [(-0.15, 0.75), (-0.25, 0.50), (-0.40, 0.25)]

TRADE_START = '2022-07-01'
TRADE_END = '2025-12-30'

TRIGGER_LEVELS = [0.10, 0.25, 0.50, 0.75, 1.00]


def load_data():
    f1h = Path('data/1HCSV') / f'{PAIR}60.csv'
    df_1h = pd.read_csv(f1h, sep='\t', header=None,
                        names=['datetime', 'open', 'high', 'low', 'close', 'volume'])
    df_1h['datetime'] = pd.to_datetime(df_1h['datetime'])
    df_1h = df_1h.sort_values('datetime').drop_duplicates(subset='datetime')
    df_1h.set_index('datetime', inplace=True)

    f15 = Path('data/15mCSV') / f'{PAIR}15.csv'
    df_15m = pd.read_csv(f15, sep='\t', header=None,
                         names=['datetime', 'open', 'high', 'low', 'close', 'volume'])
    df_15m['datetime'] = pd.to_datetime(df_15m['datetime'])
    df_15m = df_15m.sort_values('datetime').drop_duplicates(subset='datetime')
    df_15m.set_index('datetime', inplace=True)
    return df_1h, df_15m


def prepare(df_1h):
    df = df_1h.copy()
    df['atr'] = calculate_atr(df, config.ATR_PERIOD)
    bl = BASELINES['alma'](period=70)
    c1 = CONFIRMATIONS['cci'](period=20)
    c2 = CONFIRMATIONS['stochastic'](k_period=14, d_period=3, smooth=5)
    vo = VOLUME_INDICATORS['wae']()
    df = bl.calculate(df)
    df = c1.calculate(df)
    df = c2.calculate(df)
    df = vo.calculate(df)
    return df, bl, c1, c2, vo


def get_risk(capital, peak_equity):
    dd = (capital - peak_equity) / peak_equity if peak_equity > 0 else 0
    risk = BASE_RISK
    for dd_level, risk_scale in DD_THRESHOLDS:
        if dd < dd_level:
            risk = BASE_RISK * risk_scale
            break
    return risk


def backtest_1h_normal(df_1h, bl, c1, c2, vo, be_trigger):
    capital = config.INITIAL_CAPITAL
    peak_equity = capital
    ts = pd.Timestamp(TRADE_START)
    te = pd.Timestamp(TRADE_END)
    trades = []
    eq = []
    open_trade = None
    pending = None
    last_eq_date = None
    idx_map = {t: i for i, t in enumerate(df_1h.index)}

    for timestamp in df_1h.index:
        if timestamp < ts or timestamp > te:
            continue
        idx = idx_map[timestamp]
        if idx < 70:
            continue

        hour = timestamp.hour
        dow = timestamp.dayofweek
        cdate = timestamp.date()
        be_ok = BE_START <= hour < BE_END
        cl = df_1h['close'].iat[idx]
        hi = df_1h['high'].iat[idx]
        lo = df_1h['low'].iat[idx]
        atr = df_1h['atr'].iat[idx]

        if open_trade is not None:
            t = open_trade
            a = t.atr_at_entry
            ca = atr if atr == atr else a

            if t.state == TradeState.OPEN:
                if t.direction == Signal.LONG:
                    if lo <= t.current_sl:
                        _close_trade(t, timestamp, t.current_sl, 'stop_loss', t.risk_used)
                        capital += capital * t.total_pnl_percent; trades.append(t); open_trade = None
                    else:
                        tp = t.entry_price + a * TP_ATR
                        if hi >= tp:
                            sl_d = abs(t.entry_price - t.initial_sl)
                            r = (tp - t.entry_price) / sl_d if sl_d > 0 else 0
                            t.partial_pnl_percent = t.risk_used * r
                            t.current_sl = t.entry_price; t.state = TradeState.PARTIAL
                            t.tp_date = timestamp; t.tp_price = tp
                            _close_remaining(t, timestamp, tp, 'take_profit', t.risk_used, 1.0)
                            capital += capital * t.total_pnl_percent; trades.append(t); open_trade = None
                        elif be_ok:
                            be_sl = t.entry_price - BE_BUFFER * a
                            if t.current_sl < be_sl:
                                if hi >= t.entry_price + be_trigger * a:
                                    t.current_sl = be_sl
                else:
                    if hi >= t.current_sl:
                        _close_trade(t, timestamp, t.current_sl, 'stop_loss', t.risk_used)
                        capital += capital * t.total_pnl_percent; trades.append(t); open_trade = None
                    else:
                        tp = t.entry_price - a * TP_ATR
                        if lo <= tp:
                            sl_d = abs(t.entry_price - t.initial_sl)
                            r = (t.entry_price - tp) / sl_d if sl_d > 0 else 0
                            t.partial_pnl_percent = t.risk_used * r
                            t.current_sl = t.entry_price; t.state = TradeState.PARTIAL
                            t.tp_date = timestamp; t.tp_price = tp
                            _close_remaining(t, timestamp, tp, 'take_profit', t.risk_used, 1.0)
                            capital += capital * t.total_pnl_percent; trades.append(t); open_trade = None
                        elif be_ok:
                            be_sl = t.entry_price + BE_BUFFER * a
                            if t.current_sl > be_sl:
                                if lo <= t.entry_price - be_trigger * a:
                                    t.current_sl = be_sl

            elif t.state == TradeState.PARTIAL:
                if t.direction == Signal.LONG:
                    if lo <= t.current_sl:
                        _close_remaining(t, timestamp, t.current_sl, 'trailing_stop', t.risk_used, 1.0)
                        capital += capital * t.total_pnl_percent; trades.append(t); open_trade = None
                    else:
                        ns = cl - ca * TRAIL_ATR
                        if ns > t.current_sl: t.current_sl = ns
                else:
                    if hi >= t.current_sl:
                        _close_remaining(t, timestamp, t.current_sl, 'trailing_stop', t.risk_used, 1.0)
                        capital += capital * t.total_pnl_percent; trades.append(t); open_trade = None
                    else:
                        ns = cl + ca * TRAIL_ATR
                        if ns < t.current_sl: t.current_sl = ns

            if open_trade is None and capital > peak_equity:
                peak_equity = capital

        if dow == 4:
            if cdate != last_eq_date:
                eq.append({'date': timestamp, 'equity': capital}); last_eq_date = cdate
            continue

        if open_trade is None:
            bs = bl.get_signal(df_1h, idx)
            if bs != Signal.NEUTRAL:
                pending = (bs, timestamp)
            if pending is not None:
                p_dir, st = pending
                if (timestamp - st).days > PENDING_DAYS:
                    pending = None
                else:
                    cp = df_1h['close'].iat[idx]
                    bv = bl.get_baseline_value(df_1h, idx)
                    if bv == bv:
                        ok = True
                        if p_dir == Signal.LONG and cp <= bv: pending = None; ok = False
                        if p_dir == Signal.SHORT and cp >= bv: pending = None; ok = False
                        if ok and c1.get_signal(df_1h, idx) == p_dir and \
                           c2.get_signal(df_1h, idx) == p_dir and vo.has_volume(df_1h, idx):
                            a = df_1h['atr'].iat[idx]
                            if a == a and a > 0 and abs(cp - bv) / a <= MAX_DIST:
                                ep = cp + SPREAD if p_dir == Signal.LONG else cp - SPREAD
                                sl = ep - a * SL_ATR if p_dir == Signal.LONG else ep + a * SL_ATR
                                trade = Trade(pair=PAIR, entry_date=timestamp, entry_price=ep,
                                              direction=p_dir, initial_sl=sl, atr_at_entry=a)
                                trade.risk_used = get_risk(capital, peak_equity)
                                open_trade = trade; pending = None

        if cdate != last_eq_date:
            eq.append({'date': timestamp, 'equity': capital}); last_eq_date = cdate

    if open_trade is not None:
        fp = df_1h['close'].iloc[-1]; fd = df_1h.index[-1]
        if open_trade.state == TradeState.OPEN:
            _close_trade(open_trade, fd, fp, 'end_of_data', open_trade.risk_used)
        else:
            _close_remaining(open_trade, fd, fp, 'end_of_data', open_trade.risk_used, 1.0)
        capital += capital * open_trade.total_pnl_percent; trades.append(open_trade)

    return trades, eq, capital


def backtest_15m_validated(df_1h, df_15m, bl, c1, c2, vo, be_trigger):
    capital = config.INITIAL_CAPITAL
    peak_equity = capital
    ts = pd.Timestamp(TRADE_START)
    te = pd.Timestamp(TRADE_END)
    trades = []
    eq = []
    open_trade = None
    pending = None
    last_eq_date = None

    idx_map_1h = {t: i for i, t in enumerate(df_1h.index)}
    idx_map_15m = {t: i for i, t in enumerate(df_15m.index)}
    high_15m = df_15m['high'].values
    low_15m = df_15m['low'].values
    close_15m = df_15m['close'].values
    ts_15m = df_15m.index.values

    h1_to_15m = {}
    for h1_ts in df_1h.index:
        subs = []
        for om in [0, 15, 30, 45]:
            sub = h1_ts + pd.Timedelta(minutes=om)
            if sub in idx_map_15m:
                subs.append(idx_map_15m[sub])
        h1_to_15m[h1_ts] = subs

    be_activations = 0
    be_whipsaws = 0

    for timestamp in df_1h.index:
        if timestamp < ts or timestamp > te:
            continue
        idx = idx_map_1h[timestamp]
        if idx < 70:
            continue

        hour = timestamp.hour
        dow = timestamp.dayofweek
        cdate = timestamp.date()
        be_session_ok = BE_START <= hour < BE_END
        cl = df_1h['close'].iat[idx]
        atr = df_1h['atr'].iat[idx]
        subs = h1_to_15m.get(timestamp, [])

        if open_trade is not None and len(subs) > 0:
            t = open_trade
            a = t.atr_at_entry
            ca = atr if atr == atr else a
            closed = False

            if t.state == TradeState.OPEN:
                for si in subs:
                    h15 = high_15m[si]; l15 = low_15m[si]; c15 = close_15m[si]
                    t15 = pd.Timestamp(ts_15m[si])

                    if t.direction == Signal.LONG:
                        if l15 <= t.current_sl:
                            _close_trade(t, t15, t.current_sl, 'stop_loss', t.risk_used)
                            capital += capital * t.total_pnl_percent; trades.append(t)
                            open_trade = None; closed = True; break
                        tp = t.entry_price + a * TP_ATR
                        if h15 >= tp:
                            sl_d = abs(t.entry_price - t.initial_sl)
                            r = (tp - t.entry_price) / sl_d if sl_d > 0 else 0
                            t.partial_pnl_percent = t.risk_used * r
                            t.current_sl = t.entry_price; t.state = TradeState.PARTIAL
                            t.tp_date = t15; t.tp_price = tp
                            _close_remaining(t, t15, tp, 'take_profit', t.risk_used, 1.0)
                            capital += capital * t.total_pnl_percent; trades.append(t)
                            open_trade = None; closed = True; break
                        if be_session_ok:
                            be_sl = t.entry_price - BE_BUFFER * a
                            if t.current_sl < be_sl:
                                if h15 >= t.entry_price + be_trigger * a:
                                    t.current_sl = be_sl
                                    be_activations += 1
                                    if l15 <= t.current_sl:
                                        _close_trade(t, t15, t.current_sl, 'stop_loss_be', t.risk_used)
                                        capital += capital * t.total_pnl_percent; trades.append(t)
                                        open_trade = None; be_whipsaws += 1; closed = True; break
                    else:
                        if h15 >= t.current_sl:
                            _close_trade(t, t15, t.current_sl, 'stop_loss', t.risk_used)
                            capital += capital * t.total_pnl_percent; trades.append(t)
                            open_trade = None; closed = True; break
                        tp = t.entry_price - a * TP_ATR
                        if l15 <= tp:
                            sl_d = abs(t.entry_price - t.initial_sl)
                            r = (t.entry_price - tp) / sl_d if sl_d > 0 else 0
                            t.partial_pnl_percent = t.risk_used * r
                            t.current_sl = t.entry_price; t.state = TradeState.PARTIAL
                            t.tp_date = t15; t.tp_price = tp
                            _close_remaining(t, t15, tp, 'take_profit', t.risk_used, 1.0)
                            capital += capital * t.total_pnl_percent; trades.append(t)
                            open_trade = None; closed = True; break
                        if be_session_ok:
                            be_sl = t.entry_price + BE_BUFFER * a
                            if t.current_sl > be_sl:
                                if l15 <= t.entry_price - be_trigger * a:
                                    t.current_sl = be_sl
                                    be_activations += 1
                                    if h15 >= t.current_sl:
                                        _close_trade(t, t15, t.current_sl, 'stop_loss_be', t.risk_used)
                                        capital += capital * t.total_pnl_percent; trades.append(t)
                                        open_trade = None; be_whipsaws += 1; closed = True; break

            if not closed and open_trade is not None and t.state == TradeState.PARTIAL:
                for si in subs:
                    h15 = high_15m[si]; l15 = low_15m[si]; c15 = close_15m[si]
                    t15 = pd.Timestamp(ts_15m[si])
                    if t.direction == Signal.LONG:
                        if l15 <= t.current_sl:
                            _close_remaining(t, t15, t.current_sl, 'trailing_stop', t.risk_used, 1.0)
                            capital += capital * t.total_pnl_percent; trades.append(t)
                            open_trade = None; closed = True; break
                        ns = c15 - ca * TRAIL_ATR
                        if ns > t.current_sl: t.current_sl = ns
                    else:
                        if h15 >= t.current_sl:
                            _close_remaining(t, t15, t.current_sl, 'trailing_stop', t.risk_used, 1.0)
                            capital += capital * t.total_pnl_percent; trades.append(t)
                            open_trade = None; closed = True; break
                        ns = c15 + ca * TRAIL_ATR
                        if ns < t.current_sl: t.current_sl = ns

            if closed and capital > peak_equity:
                peak_equity = capital

        if open_trade is None and capital > peak_equity:
            peak_equity = capital

        if dow == 4:
            if cdate != last_eq_date:
                eq.append({'date': timestamp, 'equity': capital}); last_eq_date = cdate
            continue

        if open_trade is None:
            bs = bl.get_signal(df_1h, idx)
            if bs != Signal.NEUTRAL:
                pending = (bs, timestamp)
            if pending is not None:
                p_dir, st = pending
                if (timestamp - st).days > PENDING_DAYS:
                    pending = None
                else:
                    cp = df_1h['close'].iat[idx]
                    bv = bl.get_baseline_value(df_1h, idx)
                    if bv == bv:
                        ok = True
                        if p_dir == Signal.LONG and cp <= bv: pending = None; ok = False
                        if p_dir == Signal.SHORT and cp >= bv: pending = None; ok = False
                        if ok and c1.get_signal(df_1h, idx) == p_dir and \
                           c2.get_signal(df_1h, idx) == p_dir and vo.has_volume(df_1h, idx):
                            a = df_1h['atr'].iat[idx]
                            if a == a and a > 0 and abs(cp - bv) / a <= MAX_DIST:
                                ep = cp + SPREAD if p_dir == Signal.LONG else cp - SPREAD
                                sl = ep - a * SL_ATR if p_dir == Signal.LONG else ep + a * SL_ATR
                                trade = Trade(pair=PAIR, entry_date=timestamp, entry_price=ep,
                                              direction=p_dir, initial_sl=sl, atr_at_entry=a)
                                trade.risk_used = get_risk(capital, peak_equity)
                                open_trade = trade; pending = None

        if cdate != last_eq_date:
            eq.append({'date': timestamp, 'equity': capital}); last_eq_date = cdate

    if open_trade is not None:
        fp = df_1h['close'].iloc[-1]; fd = df_1h.index[-1]
        if open_trade.state == TradeState.OPEN:
            _close_trade(open_trade, fd, fp, 'end_of_data', open_trade.risk_used)
        else:
            _close_remaining(open_trade, fd, fp, 'end_of_data', open_trade.risk_used, 1.0)
        capital += capital * open_trade.total_pnl_percent; trades.append(open_trade)

    return trades, eq, capital, be_activations, be_whipsaws


if __name__ == '__main__':
    print('=' * 110)
    print('  BE-TRIGGER LEVEL TEST: EURUSD 1H vs 15min Validierung')
    print('=' * 110)
    print(f'  Zeitraum: {TRADE_START} bis {TRADE_END}')
    print(f'  Trigger-Levels: {TRIGGER_LEVELS}')
    print(f'  BE-Buffer: {BE_BUFFER} ATR | Session: {BE_START}-{BE_END} UTC')

    print('\nLade Daten...')
    df_1h_raw, df_15m = load_data()
    df_1h, bl, c1, c2, vo = prepare(df_1h_raw)

    avg_atr = df_1h.loc[TRADE_START:TRADE_END, 'atr'].mean()
    print(f'  Avg 1H ATR: {avg_atr:.5f} ({avg_atr/0.0001:.1f} Pips)')
    print(f'  Trigger in Pips:')
    for tl in TRIGGER_LEVELS:
        print(f'    {tl:.2f} ATR = {tl * avg_atr / 0.0001:.1f} Pips')

    results = []

    for tl in TRIGGER_LEVELS:
        print(f'\n{"-"*110}')
        print(f'  BE-Trigger = {tl:.2f} ATR ({tl * avg_atr / 0.0001:.1f} Pips)')
        print(f'{"-"*110}')

        # 1H normal
        t1h, e1h, c1h = backtest_1h_normal(df_1h, bl, c1, c2, vo, tl)
        m1 = calc_metrics(t1h, e1h, c1h)
        n1 = len(t1h)
        w1 = sum(1 for t in t1h if t.total_pnl_percent > 0)
        wr1 = w1 / n1 * 100 if n1 > 0 else 0
        cd1 = m1['cagr'] / abs(m1['max_drawdown']) if m1['max_drawdown'] != 0 else 0

        # 15m validated
        t15, e15, c15, be_a, be_w = backtest_15m_validated(df_1h, df_15m, bl, c1, c2, vo, tl)
        m2 = calc_metrics(t15, e15, c15)
        n2 = len(t15)
        w2 = sum(1 for t in t15 if t.total_pnl_percent > 0)
        wr2 = w2 / n2 * 100 if n2 > 0 else 0
        cd2 = m2['cagr'] / abs(m2['max_drawdown']) if m2['max_drawdown'] != 0 else 0
        whip_pct = be_w / be_a * 100 if be_a > 0 else 0

        exits_15m = {}
        for t in t15:
            r = t.exit_reason or 'unknown'
            exits_15m[r] = exits_15m.get(r, 0) + 1

        print(f'    {"":20s} {"1H normal":>14s}  {"15min valid.":>14s}')
        print(f'    {"CAGR":20s} {m1["cagr"]:>+13.1f}%  {m2["cagr"]:>+13.1f}%')
        print(f'    {"MaxDD":20s} {m1["max_drawdown"]:>13.1f}%  {m2["max_drawdown"]:>13.1f}%')
        print(f'    {"C/D":20s} {cd1:>14.2f}  {cd2:>14.2f}')
        print(f'    {"PF":20s} {m1["profit_factor"]:>14.2f}  {m2["profit_factor"]:>14.2f}')
        print(f'    {"Trades":20s} {n1:>14d}  {n2:>14d}')
        print(f'    {"WR":20s} {wr1:>13.1f}%  {wr2:>13.1f}%')
        print(f'    {"BE-Aktivierungen":20s} {"":>14s}  {be_a:>14d}')
        print(f'    {"BE-Whipsaws":20s} {"":>14s}  {be_w:>14d} ({whip_pct:.1f}%)')
        print(f'    15m Exit-Gruende:')
        for reason, count in sorted(exits_15m.items(), key=lambda x: -x[1]):
            print(f'      {reason:<20s} {count:>5d} ({count/n2*100:.1f}%)')

        results.append({
            'trigger': tl, 'pips': tl * avg_atr / 0.0001,
            'cagr_1h': m1['cagr'], 'dd_1h': m1['max_drawdown'], 'pf_1h': m1['profit_factor'],
            'cd_1h': cd1, 'wr_1h': wr1, 'trades_1h': n1,
            'cagr_15m': m2['cagr'], 'dd_15m': m2['max_drawdown'], 'pf_15m': m2['profit_factor'],
            'cd_15m': cd2, 'wr_15m': wr2, 'trades_15m': n2,
            'be_acts': be_a, 'be_whips': be_w, 'whip_pct': whip_pct,
        })

    # Summary
    print('\n' + '=' * 110)
    print('  ZUSAMMENFASSUNG')
    print('=' * 110)
    print(f'  {"Trigger":>8s} {"Pips":>6s} | {"CAGR 1H":>9s} {"CAGR 15m":>9s} | '
          f'{"PF 1H":>7s} {"PF 15m":>7s} | {"DD 1H":>7s} {"DD 15m":>7s} | '
          f'{"C/D 1H":>7s} {"C/D 15m":>8s} | {"Whip%":>6s}')
    print(f'  {"-"*8} {"-"*6} + {"-"*9} {"-"*9} + '
          f'{"-"*7} {"-"*7} + {"-"*7} {"-"*7} + '
          f'{"-"*7} {"-"*8} + {"-"*6}')

    for r in results:
        print(f'  {r["trigger"]:>7.2f}x {r["pips"]:>5.1f}p | '
              f'{r["cagr_1h"]:>+8.1f}% {r["cagr_15m"]:>+8.1f}% | '
              f'{r["pf_1h"]:>7.2f} {r["pf_15m"]:>7.2f} | '
              f'{r["dd_1h"]:>6.1f}% {r["dd_15m"]:>6.1f}% | '
              f'{r["cd_1h"]:>7.2f} {r["cd_15m"]:>8.2f} | '
              f'{r["whip_pct"]:>5.1f}%')

    print()
