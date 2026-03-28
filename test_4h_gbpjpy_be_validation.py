"""
Test: 4H GBPJPY - BE Validierung mit 15min Daten
=================================================
Test 1: 4H normal mit BE (BE auf 4H Kerzen)
Test 2: 4H Signale, BE auf 15min geprueft (SL/TP bleiben auf 4H)
Zeitraum: 01.07.2022 - 30.12.2025 (15min ab 09.03.2022)
ALMA(42) = bester Wert aus vorherigem Test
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

PAIR = "GBPJPY"
SPREAD = 1.0 * 0.01  # 1 Pip JPY

SL_ATR = 1.5
TP_ATR = 2.0
BE_TRIGGER = 0.10
BE_BUFFER = 0.05
BE_START = 6
BE_END = 24
BASE_RISK = 0.01
MAX_DIST = 3.0
PENDING_DAYS = 7
DD_THRESHOLDS = [(-0.15, 0.75), (-0.25, 0.50), (-0.40, 0.25)]

TRADE_START = '2022-07-01'
TRADE_END = '2025-12-30'
ALMA_PERIOD = 42


def load_data():
    f4h = Path('data/1HCSV') / f'{PAIR}240.csv'
    df_4h = pd.read_csv(f4h, sep='\t', header=None,
                        names=['datetime', 'open', 'high', 'low', 'close', 'volume'])
    df_4h['datetime'] = pd.to_datetime(df_4h['datetime'])
    df_4h = df_4h.sort_values('datetime').drop_duplicates(subset='datetime')
    df_4h.set_index('datetime', inplace=True)

    f15 = Path('data/15mCSV') / f'{PAIR}15.csv'
    df_15m = pd.read_csv(f15, sep='\t', header=None,
                         names=['datetime', 'open', 'high', 'low', 'close', 'volume'])
    df_15m['datetime'] = pd.to_datetime(df_15m['datetime'])
    df_15m = df_15m.sort_values('datetime').drop_duplicates(subset='datetime')
    df_15m.set_index('datetime', inplace=True)
    return df_4h, df_15m


def prepare_4h(df_4h):
    df = df_4h.copy()
    df['atr'] = calculate_atr(df, config.ATR_PERIOD)
    bl = BASELINES['alma'](period=ALMA_PERIOD)
    c1 = CONFIRMATIONS['cci'](period=20)
    c2 = CONFIRMATIONS['stochastic'](k_period=14, d_period=3, smooth=5)
    vo = VOLUME_INDICATORS['wae']()
    df = bl.calculate(df)
    df = c1.calculate(df)
    df = c2.calculate(df)
    df = vo.calculate(df)
    return df, bl, c1, c2, vo


def get_risk(capital, peak):
    dd = (capital - peak) / peak if peak > 0 else 0
    r = BASE_RISK
    for dl, rs in DD_THRESHOLDS:
        if dd < dl: r = BASE_RISK * rs; break
    return r


# =============================================
# TEST 1: 4H normal mit BE
# =============================================
def backtest_4h_with_be(df, bl, c1, c2, vo):
    capital = config.INITIAL_CAPITAL
    peak = capital
    ts = pd.Timestamp(TRADE_START); te = pd.Timestamp(TRADE_END)
    trades = []; eq = []; open_trade = None; pending = None; last_eq_date = None
    idx_map = {t: i for i, t in enumerate(df.index)}

    for timestamp in df.index:
        if timestamp < ts or timestamp > te: continue
        idx = idx_map[timestamp]
        if idx < ALMA_PERIOD: continue

        hour = timestamp.hour; dow = timestamp.dayofweek; cdate = timestamp.date()
        be_ok = BE_START <= hour < BE_END
        hi = df['high'].iat[idx]; lo = df['low'].iat[idx]; cl = df['close'].iat[idx]
        atr = df['atr'].iat[idx]

        if open_trade is not None:
            t = open_trade; a = t.atr_at_entry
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
                                if hi >= t.entry_price + BE_TRIGGER * a:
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
                                if lo <= t.entry_price - BE_TRIGGER * a:
                                    t.current_sl = be_sl
            if open_trade is None and capital > peak: peak = capital

        if dow == 4:
            if cdate != last_eq_date: eq.append({'date': timestamp, 'equity': capital}); last_eq_date = cdate
            continue

        if open_trade is None:
            bs = bl.get_signal(df, idx)
            if bs != Signal.NEUTRAL: pending = (bs, timestamp)
            if pending is not None:
                p_dir, st = pending
                if (timestamp - st).days > PENDING_DAYS: pending = None
                else:
                    cp = df['close'].iat[idx]; bv = bl.get_baseline_value(df, idx)
                    if bv == bv:
                        ok = True
                        if p_dir == Signal.LONG and cp <= bv: pending = None; ok = False
                        if p_dir == Signal.SHORT and cp >= bv: pending = None; ok = False
                        if ok and c1.get_signal(df, idx) == p_dir and \
                           c2.get_signal(df, idx) == p_dir and vo.has_volume(df, idx):
                            a = df['atr'].iat[idx]
                            if a == a and a > 0 and abs(cp - bv) / a <= MAX_DIST:
                                ep = cp + SPREAD if p_dir == Signal.LONG else cp - SPREAD
                                sl = ep - a * SL_ATR if p_dir == Signal.LONG else ep + a * SL_ATR
                                trade = Trade(pair=PAIR, entry_date=timestamp, entry_price=ep,
                                              direction=p_dir, initial_sl=sl, atr_at_entry=a)
                                trade.risk_used = get_risk(capital, peak)
                                open_trade = trade; pending = None

        if cdate != last_eq_date: eq.append({'date': timestamp, 'equity': capital}); last_eq_date = cdate

    if open_trade is not None:
        fp = df['close'].iloc[-1]; fd = df.index[-1]
        if open_trade.state == TradeState.OPEN:
            _close_trade(open_trade, fd, fp, 'end_of_data', open_trade.risk_used)
        else:
            _close_remaining(open_trade, fd, fp, 'end_of_data', open_trade.risk_used, 1.0)
        capital += capital * open_trade.total_pnl_percent; trades.append(open_trade)

    return trades, eq, capital


# =============================================
# TEST 2: 4H Signale, BE auf 15min validiert
# =============================================
def backtest_4h_be_on_15m(df_4h, df_15m, bl, c1, c2, vo):
    """
    Entry + SL/TP auf 4H Kerzen.
    NUR BE-Pruefung auf 15min Kerzen innerhalb jeder 4H Kerze.
    """
    capital = config.INITIAL_CAPITAL
    peak = capital
    ts = pd.Timestamp(TRADE_START); te = pd.Timestamp(TRADE_END)
    trades = []; eq = []; open_trade = None; pending = None; last_eq_date = None

    idx_map_4h = {t: i for i, t in enumerate(df_4h.index)}
    idx_map_15m = {t: i for i, t in enumerate(df_15m.index)}
    high_15m = df_15m['high'].values
    low_15m = df_15m['low'].values
    close_15m = df_15m['close'].values
    ts_15m = df_15m.index.values

    # Map each 4H bar to its 15min sub-bars (16 bars per 4H candle)
    h4_to_15m = {}
    for h4_ts in df_4h.index:
        subs = []
        for offset_min in range(0, 240, 15):  # 0, 15, 30, ... 225
            sub = h4_ts + pd.Timedelta(minutes=offset_min)
            if sub in idx_map_15m:
                subs.append(idx_map_15m[sub])
        h4_to_15m[h4_ts] = subs

    be_activations = 0
    be_whipsaws = 0

    for timestamp in df_4h.index:
        if timestamp < ts or timestamp > te: continue
        idx = idx_map_4h[timestamp]
        if idx < ALMA_PERIOD: continue

        hour = timestamp.hour; dow = timestamp.dayofweek; cdate = timestamp.date()
        hi = df_4h['high'].iat[idx]; lo = df_4h['low'].iat[idx]; cl = df_4h['close'].iat[idx]
        atr = df_4h['atr'].iat[idx]
        subs = h4_to_15m.get(timestamp, [])

        if open_trade is not None:
            t = open_trade; a = t.atr_at_entry

            if t.state == TradeState.OPEN:
                # SL/TP auf 4H Kerze (wie normal)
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
                        else:
                            # BE nur auf 15min pruefen (nicht auf 4H)
                            for si in subs:
                                sub_hour = pd.Timestamp(ts_15m[si]).hour
                                if not (BE_START <= sub_hour < BE_END):
                                    continue
                                h15 = high_15m[si]; l15 = low_15m[si]
                                be_sl = t.entry_price - BE_BUFFER * a
                                if t.current_sl < be_sl:
                                    if h15 >= t.entry_price + BE_TRIGGER * a:
                                        t.current_sl = be_sl
                                        be_activations += 1
                                        # Whipsaw check: gleiche 15min Kerze
                                        if l15 <= t.current_sl:
                                            _close_trade(t, timestamp, t.current_sl, 'stop_loss_be', t.risk_used)
                                            capital += capital * t.total_pnl_percent; trades.append(t)
                                            open_trade = None; be_whipsaws += 1
                                            break
                else:  # SHORT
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
                        else:
                            for si in subs:
                                sub_hour = pd.Timestamp(ts_15m[si]).hour
                                if not (BE_START <= sub_hour < BE_END):
                                    continue
                                h15 = high_15m[si]; l15 = low_15m[si]
                                be_sl = t.entry_price + BE_BUFFER * a
                                if t.current_sl > be_sl:
                                    if l15 <= t.entry_price - BE_TRIGGER * a:
                                        t.current_sl = be_sl
                                        be_activations += 1
                                        if h15 >= t.current_sl:
                                            _close_trade(t, timestamp, t.current_sl, 'stop_loss_be', t.risk_used)
                                            capital += capital * t.total_pnl_percent; trades.append(t)
                                            open_trade = None; be_whipsaws += 1
                                            break

            if open_trade is None and capital > peak: peak = capital

        if dow == 4:
            if cdate != last_eq_date: eq.append({'date': timestamp, 'equity': capital}); last_eq_date = cdate
            continue

        if open_trade is None:
            bs = bl.get_signal(df_4h, idx)
            if bs != Signal.NEUTRAL: pending = (bs, timestamp)
            if pending is not None:
                p_dir, st = pending
                if (timestamp - st).days > PENDING_DAYS: pending = None
                else:
                    cp = df_4h['close'].iat[idx]; bv = bl.get_baseline_value(df_4h, idx)
                    if bv == bv:
                        ok = True
                        if p_dir == Signal.LONG and cp <= bv: pending = None; ok = False
                        if p_dir == Signal.SHORT and cp >= bv: pending = None; ok = False
                        if ok and c1.get_signal(df_4h, idx) == p_dir and \
                           c2.get_signal(df_4h, idx) == p_dir and vo.has_volume(df_4h, idx):
                            a = df_4h['atr'].iat[idx]
                            if a == a and a > 0 and abs(cp - bv) / a <= MAX_DIST:
                                ep = cp + SPREAD if p_dir == Signal.LONG else cp - SPREAD
                                sl = ep - a * SL_ATR if p_dir == Signal.LONG else ep + a * SL_ATR
                                trade = Trade(pair=PAIR, entry_date=timestamp, entry_price=ep,
                                              direction=p_dir, initial_sl=sl, atr_at_entry=a)
                                trade.risk_used = get_risk(capital, peak)
                                open_trade = trade; pending = None

        if cdate != last_eq_date: eq.append({'date': timestamp, 'equity': capital}); last_eq_date = cdate

    if open_trade is not None:
        fp = df_4h['close'].iloc[-1]; fd = df_4h.index[-1]
        if open_trade.state == TradeState.OPEN:
            _close_trade(open_trade, fd, fp, 'end_of_data', open_trade.risk_used)
        else:
            _close_remaining(open_trade, fd, fp, 'end_of_data', open_trade.risk_used, 1.0)
        capital += capital * open_trade.total_pnl_percent; trades.append(open_trade)

    return trades, eq, capital, be_activations, be_whipsaws


# =============================================
# TEST 3: 4H ohne BE (Referenz)
# =============================================
def backtest_4h_no_be(df, bl, c1, c2, vo):
    capital = config.INITIAL_CAPITAL
    peak = capital
    ts = pd.Timestamp(TRADE_START); te = pd.Timestamp(TRADE_END)
    trades = []; eq = []; open_trade = None; pending = None; last_eq_date = None
    idx_map = {t: i for i, t in enumerate(df.index)}

    for timestamp in df.index:
        if timestamp < ts or timestamp > te: continue
        idx = idx_map[timestamp]
        if idx < ALMA_PERIOD: continue
        dow = timestamp.dayofweek; cdate = timestamp.date()
        hi = df['high'].iat[idx]; lo = df['low'].iat[idx]; cl = df['close'].iat[idx]

        if open_trade is not None:
            t = open_trade; a = t.atr_at_entry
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
            if open_trade is None and capital > peak: peak = capital

        if dow == 4:
            if cdate != last_eq_date: eq.append({'date': timestamp, 'equity': capital}); last_eq_date = cdate
            continue

        if open_trade is None:
            bs = bl.get_signal(df, idx)
            if bs != Signal.NEUTRAL: pending = (bs, timestamp)
            if pending is not None:
                p_dir, st = pending
                if (timestamp - st).days > PENDING_DAYS: pending = None
                else:
                    cp = df['close'].iat[idx]; bv = bl.get_baseline_value(df, idx)
                    if bv == bv:
                        ok = True
                        if p_dir == Signal.LONG and cp <= bv: pending = None; ok = False
                        if p_dir == Signal.SHORT and cp >= bv: pending = None; ok = False
                        if ok and c1.get_signal(df, idx) == p_dir and \
                           c2.get_signal(df, idx) == p_dir and vo.has_volume(df, idx):
                            a = df['atr'].iat[idx]
                            if a == a and a > 0 and abs(cp - bv) / a <= MAX_DIST:
                                ep = cp + SPREAD if p_dir == Signal.LONG else cp - SPREAD
                                sl = ep - a * SL_ATR if p_dir == Signal.LONG else ep + a * SL_ATR
                                trade = Trade(pair=PAIR, entry_date=timestamp, entry_price=ep,
                                              direction=p_dir, initial_sl=sl, atr_at_entry=a)
                                trade.risk_used = get_risk(capital, peak)
                                open_trade = trade; pending = None

        if cdate != last_eq_date: eq.append({'date': timestamp, 'equity': capital}); last_eq_date = cdate

    if open_trade is not None:
        fp = df['close'].iloc[-1]; fd = df.index[-1]
        if open_trade.state == TradeState.OPEN:
            _close_trade(open_trade, fd, fp, 'end_of_data', open_trade.risk_used)
        else:
            _close_remaining(open_trade, fd, fp, 'end_of_data', open_trade.risk_used, 1.0)
        capital += capital * open_trade.total_pnl_percent; trades.append(open_trade)

    return trades, eq, capital


if __name__ == '__main__':
    print('=' * 100)
    print('  4H GBPJPY: BE-VALIDIERUNG mit 15min Daten')
    print('=' * 100)
    print(f'  ALMA({ALMA_PERIOD}) | Zeitraum: {TRADE_START} bis {TRADE_END}')
    print(f'  Spread: 1.0 Pip | Risk: {BASE_RISK*100:.1f}%')
    print(f'  BE: Trigger={BE_TRIGGER} ATR, Buffer={BE_BUFFER} ATR, Session {BE_START}-{BE_END}')

    print('\nLade Daten...')
    df_4h_raw, df_15m = load_data()
    df_4h, bl, c1, c2, vo = prepare_4h(df_4h_raw)

    avg_atr = df_4h.loc[TRADE_START:TRADE_END, 'atr'].mean()
    print(f'  4H: {len(df_4h)} Bars | 15m: {len(df_15m)} Bars')
    print(f'  Avg 4H ATR: {avg_atr:.3f} ({avg_atr/0.01:.1f} Pips)')
    print(f'  BE-Trigger: {BE_TRIGGER*avg_atr:.3f} ({BE_TRIGGER*avg_atr/0.01:.1f} Pips)')
    print(f'  BE-SL: {BE_BUFFER*avg_atr:.3f} ({BE_BUFFER*avg_atr/0.01:.1f} Pips)')

    # Test 1: Ohne BE
    print(f'\n{"-"*100}')
    print(f'  TEST 1: 4H OHNE BE (Referenz)')
    print(f'{"-"*100}')
    t_nobe, e_nobe, c_nobe = backtest_4h_no_be(df_4h, bl, c1, c2, vo)
    m_nobe = calc_metrics(t_nobe, e_nobe, c_nobe)
    n_nobe = len(t_nobe); w_nobe = sum(1 for t in t_nobe if t.total_pnl_percent > 0)
    wr_nobe = w_nobe / n_nobe * 100 if n_nobe > 0 else 0
    cd_nobe = m_nobe['cagr'] / abs(m_nobe['max_drawdown']) if m_nobe['max_drawdown'] != 0 else 0
    print(f'  CAGR: {m_nobe["cagr"]:+.1f}% | DD: {m_nobe["max_drawdown"]:.1f}% | C/D: {cd_nobe:.2f} | PF: {m_nobe["profit_factor"]:.2f}')
    print(f'  Trades: {n_nobe} | WR: {wr_nobe:.1f}%')

    # Test 2: Mit BE auf 4H
    print(f'\n{"-"*100}')
    print(f'  TEST 2: 4H MIT BE (BE auf 4H Kerzen)')
    print(f'{"-"*100}')
    t_be4h, e_be4h, c_be4h = backtest_4h_with_be(df_4h, bl, c1, c2, vo)
    m_be4h = calc_metrics(t_be4h, e_be4h, c_be4h)
    n_be4h = len(t_be4h); w_be4h = sum(1 for t in t_be4h if t.total_pnl_percent > 0)
    wr_be4h = w_be4h / n_be4h * 100 if n_be4h > 0 else 0
    cd_be4h = m_be4h['cagr'] / abs(m_be4h['max_drawdown']) if m_be4h['max_drawdown'] != 0 else 0
    print(f'  CAGR: {m_be4h["cagr"]:+.1f}% | DD: {m_be4h["max_drawdown"]:.1f}% | C/D: {cd_be4h:.2f} | PF: {m_be4h["profit_factor"]:.2f}')
    print(f'  Trades: {n_be4h} | WR: {wr_be4h:.1f}%')
    exits_be4h = {}
    for t in t_be4h:
        r = t.exit_reason or 'unknown'; exits_be4h[r] = exits_be4h.get(r, 0) + 1
    for r, c in sorted(exits_be4h.items(), key=lambda x: -x[1]):
        print(f'    {r}: {c} ({c/n_be4h*100:.1f}%)')

    # Test 3: BE auf 15min validiert
    print(f'\n{"-"*100}')
    print(f'  TEST 3: 4H Signale + BE auf 15min validiert')
    print(f'{"-"*100}')
    t_15m, e_15m, c_15m, be_a, be_w = backtest_4h_be_on_15m(df_4h, df_15m, bl, c1, c2, vo)
    m_15m = calc_metrics(t_15m, e_15m, c_15m)
    n_15m = len(t_15m); w_15m = sum(1 for t in t_15m if t.total_pnl_percent > 0)
    wr_15m = w_15m / n_15m * 100 if n_15m > 0 else 0
    cd_15m = m_15m['cagr'] / abs(m_15m['max_drawdown']) if m_15m['max_drawdown'] != 0 else 0
    print(f'  CAGR: {m_15m["cagr"]:+.1f}% | DD: {m_15m["max_drawdown"]:.1f}% | C/D: {cd_15m:.2f} | PF: {m_15m["profit_factor"]:.2f}')
    print(f'  Trades: {n_15m} | WR: {wr_15m:.1f}%')
    print(f'  BE-Aktivierungen: {be_a}')
    if be_a > 0:
        print(f'  BE-Whipsaws: {be_w} ({be_w/be_a*100:.1f}%)')
    exits_15m = {}
    for t in t_15m:
        r = t.exit_reason or 'unknown'; exits_15m[r] = exits_15m.get(r, 0) + 1
    for r, c in sorted(exits_15m.items(), key=lambda x: -x[1]):
        print(f'    {r}: {c} ({c/n_15m*100:.1f}%)')

    # Vergleich
    print(f'\n{"="*100}')
    print(f'  VERGLEICH: 4H GBPJPY ALMA({ALMA_PERIOD})')
    print(f'{"="*100}')
    print(f'  {"Metrik":<16s} {"Ohne BE":<16s} {"BE auf 4H":<16s} {"BE auf 15m":<16s}')
    print(f'  {"-"*16} {"-"*16} {"-"*16} {"-"*16}')
    print(f'  {"CAGR":<16s} {m_nobe["cagr"]:>+10.1f}%     {m_be4h["cagr"]:>+10.1f}%     {m_15m["cagr"]:>+10.1f}%')
    print(f'  {"MaxDD":<16s} {m_nobe["max_drawdown"]:>10.1f}%     {m_be4h["max_drawdown"]:>10.1f}%     {m_15m["max_drawdown"]:>10.1f}%')
    print(f'  {"C/D":<16s} {cd_nobe:>11.2f}      {cd_be4h:>11.2f}      {cd_15m:>11.2f}')
    print(f'  {"PF":<16s} {m_nobe["profit_factor"]:>11.2f}      {m_be4h["profit_factor"]:>11.2f}      {m_15m["profit_factor"]:>11.2f}')
    print(f'  {"Trades":<16s} {n_nobe:>11d}      {n_be4h:>11d}      {n_15m:>11d}')
    print(f'  {"WR":<16s} {wr_nobe:>10.1f}%     {wr_be4h:>10.1f}%     {wr_15m:>10.1f}%')

    print()
