"""
Test: BE-Validierung 1H vs 15min - nur EURUSD
==============================================
Test 1: 1H-Strategie normal (BE auf 1H-Kerzen)
Test 2: 1H-Signale, aber SL/TP/BE auf 15min-Kerzen geprueft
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
SPREAD_PIPS = 0.5
PIP_VALUE = 0.0001
SPREAD = SPREAD_PIPS * PIP_VALUE

SL_ATR = 1.5
TP_ATR = 2.0
TRAIL_ATR = 2.0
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


def load_1h():
    f = Path('data/1HCSV') / f'{PAIR}60.csv'
    df = pd.read_csv(f, sep='\t', header=None,
                     names=['datetime', 'open', 'high', 'low', 'close', 'volume'])
    df['datetime'] = pd.to_datetime(df['datetime'])
    df = df.sort_values('datetime').drop_duplicates(subset='datetime')
    df.set_index('datetime', inplace=True)
    return df


def load_15m():
    f = Path('data/15mCSV') / f'{PAIR}15.csv'
    df = pd.read_csv(f, sep='\t', header=None,
                     names=['datetime', 'open', 'high', 'low', 'close', 'volume'])
    df['datetime'] = pd.to_datetime(df['datetime'])
    df = df.sort_values('datetime').drop_duplicates(subset='datetime')
    df.set_index('datetime', inplace=True)
    return df


def prepare_1h(df):
    df = df.copy()
    df['atr'] = calculate_atr(df, config.ATR_PERIOD)
    baseline = BASELINES['alma'](period=70)
    c1 = CONFIRMATIONS['cci'](period=20)
    c2 = CONFIRMATIONS['stochastic'](k_period=14, d_period=3, smooth=5)
    vol = VOLUME_INDICATORS['wae']()
    df = baseline.calculate(df)
    df = c1.calculate(df)
    df = c2.calculate(df)
    df = vol.calculate(df)
    return df, baseline, c1, c2, vol


# =============================================================
# TEST 1: Normaler 1H Backtest (BE auf 1H Kerzen)
# =============================================================
def backtest_1h_normal(df_1h, baseline, c1, c2, vol):
    capital = config.INITIAL_CAPITAL
    peak_equity = capital
    ts = pd.Timestamp(TRADE_START)
    te = pd.Timestamp(TRADE_END)
    trades = []
    eq = []
    open_trade = None
    pending = None
    last_eq_date = None

    idx_map = {ts_val: i for i, ts_val in enumerate(df_1h.index)}
    timestamps = [t for t in df_1h.index if ts <= t <= te]

    def get_risk():
        dd = (capital - peak_equity) / peak_equity if peak_equity > 0 else 0
        risk = BASE_RISK
        for dd_level, risk_scale in DD_THRESHOLDS:
            if dd < dd_level:
                risk = BASE_RISK * risk_scale
                break
        return risk

    for timestamp in timestamps:
        idx = idx_map[timestamp]
        if idx < 70:
            continue

        hour = timestamp.hour
        day_of_week = timestamp.dayofweek
        current_date = timestamp.date()
        be_allowed = BE_START <= hour < BE_END

        close = df_1h['close'].iat[idx]
        high = df_1h['high'].iat[idx]
        low = df_1h['low'].iat[idx]
        cur_atr = df_1h['atr'].iat[idx]

        # Trade management
        if open_trade is not None:
            trade = open_trade
            if cur_atr != cur_atr:
                cur_atr = trade.atr_at_entry

            if trade.state == TradeState.OPEN:
                if trade.direction == Signal.LONG:
                    if low <= trade.current_sl:
                        _close_trade(trade, timestamp, trade.current_sl, 'stop_loss', trade.risk_used)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        open_trade = None
                    else:
                        tp = trade.entry_price + trade.atr_at_entry * TP_ATR
                        if high >= tp:
                            sl_d = abs(trade.entry_price - trade.initial_sl)
                            r = (tp - trade.entry_price) / sl_d if sl_d > 0 else 0
                            trade.partial_pnl_percent = trade.risk_used * r
                            trade.current_sl = trade.entry_price
                            trade.state = TradeState.PARTIAL
                            trade.tp_date = timestamp
                            trade.tp_price = tp
                            _close_remaining(trade, timestamp, tp, 'take_profit', trade.risk_used, 1.0)
                            capital += capital * trade.total_pnl_percent
                            trades.append(trade)
                            open_trade = None
                        elif be_allowed:
                            be_sl_target = trade.entry_price - BE_BUFFER * trade.atr_at_entry
                            if trade.current_sl < be_sl_target:
                                be_trigger = trade.entry_price + BE_TRIGGER * trade.atr_at_entry
                                if high >= be_trigger:
                                    trade.current_sl = be_sl_target
                else:  # SHORT
                    if high >= trade.current_sl:
                        _close_trade(trade, timestamp, trade.current_sl, 'stop_loss', trade.risk_used)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        open_trade = None
                    else:
                        tp = trade.entry_price - trade.atr_at_entry * TP_ATR
                        if low <= tp:
                            sl_d = abs(trade.entry_price - trade.initial_sl)
                            r = (trade.entry_price - tp) / sl_d if sl_d > 0 else 0
                            trade.partial_pnl_percent = trade.risk_used * r
                            trade.current_sl = trade.entry_price
                            trade.state = TradeState.PARTIAL
                            trade.tp_date = timestamp
                            trade.tp_price = tp
                            _close_remaining(trade, timestamp, tp, 'take_profit', trade.risk_used, 1.0)
                            capital += capital * trade.total_pnl_percent
                            trades.append(trade)
                            open_trade = None
                        elif be_allowed:
                            be_sl_target = trade.entry_price + BE_BUFFER * trade.atr_at_entry
                            if trade.current_sl > be_sl_target:
                                be_trigger = trade.entry_price - BE_TRIGGER * trade.atr_at_entry
                                if low <= be_trigger:
                                    trade.current_sl = be_sl_target

            elif trade.state == TradeState.PARTIAL:
                if trade.direction == Signal.LONG:
                    if low <= trade.current_sl:
                        _close_remaining(trade, timestamp, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        open_trade = None
                    else:
                        ns = close - cur_atr * TRAIL_ATR
                        if ns > trade.current_sl:
                            trade.current_sl = ns
                else:
                    if high >= trade.current_sl:
                        _close_remaining(trade, timestamp, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        open_trade = None
                    else:
                        ns = close + cur_atr * TRAIL_ATR
                        if ns < trade.current_sl:
                            trade.current_sl = ns

            if open_trade is None:
                if capital > peak_equity:
                    peak_equity = capital

        # Friday pause
        if day_of_week == 4:
            if current_date != last_eq_date:
                eq.append({'date': timestamp, 'equity': capital})
                last_eq_date = current_date
            continue

        # Entry logic (only if no open trade)
        if open_trade is None:
            bs = baseline.get_signal(df_1h, idx)
            if bs != Signal.NEUTRAL:
                pending = (bs, timestamp)
            if pending is not None:
                p_dir, signal_time = pending
                if (timestamp - signal_time).days > PENDING_DAYS:
                    pending = None
                else:
                    cp = df_1h['close'].iat[idx]
                    bv = baseline.get_baseline_value(df_1h, idx)
                    if bv == bv:
                        valid = True
                        if p_dir == Signal.LONG and cp <= bv:
                            pending = None
                            valid = False
                        if p_dir == Signal.SHORT and cp >= bv:
                            pending = None
                            valid = False
                        if valid and c1.get_signal(df_1h, idx) == p_dir and \
                           c2.get_signal(df_1h, idx) == p_dir and \
                           vol.has_volume(df_1h, idx):
                            atr = df_1h['atr'].iat[idx]
                            if atr == atr and atr > 0 and abs(cp - bv) / atr <= MAX_DIST:
                                entry_price = cp + SPREAD if p_dir == Signal.LONG else cp - SPREAD
                                sl = entry_price - atr * SL_ATR if p_dir == Signal.LONG else entry_price + atr * SL_ATR
                                trade = Trade(pair=PAIR, entry_date=timestamp, entry_price=entry_price,
                                              direction=p_dir, initial_sl=sl, atr_at_entry=atr)
                                trade.risk_used = get_risk()
                                open_trade = trade
                                pending = None

        if current_date != last_eq_date:
            eq.append({'date': timestamp, 'equity': capital})
            last_eq_date = current_date

    # Close remaining
    if open_trade is not None:
        fp = df_1h['close'].iloc[-1]
        fd = df_1h.index[-1]
        if open_trade.state == TradeState.OPEN:
            _close_trade(open_trade, fd, fp, 'end_of_data', open_trade.risk_used)
        else:
            _close_remaining(open_trade, fd, fp, 'end_of_data', open_trade.risk_used, 1.0)
        capital += capital * open_trade.total_pnl_percent
        trades.append(open_trade)

    return trades, eq, capital


# =============================================================
# TEST 2: 1H Signale, 15min Trade-Management
# =============================================================
def backtest_1h_with_15m(df_1h, df_15m, baseline, c1, c2, vol):
    """
    Entry-Signale auf 1H Kerzen.
    SL/TP/BE Pruefung auf 15min Kerzen (echte Preisreihenfolge).
    """
    capital = config.INITIAL_CAPITAL
    peak_equity = capital
    ts = pd.Timestamp(TRADE_START)
    te = pd.Timestamp(TRADE_END)
    trades = []
    eq = []
    open_trade = None
    pending = None
    last_eq_date = None

    idx_map_1h = {ts_val: i for i, ts_val in enumerate(df_1h.index)}
    set_1h = set(df_1h.index)

    # Build 15min arrays for fast access
    ts_15m = df_15m.index.values
    open_15m = df_15m['open'].values
    high_15m = df_15m['high'].values
    low_15m = df_15m['low'].values
    close_15m = df_15m['close'].values
    idx_map_15m = {ts_val: i for i, ts_val in enumerate(df_15m.index)}

    # Map each 1H timestamp to its 15min sub-bars (the 4 bars within that hour)
    # 1H bar at 13:00 contains 15m bars: 13:00, 13:15, 13:30, 13:45
    h1_to_15m = {}
    for h1_ts in df_1h.index:
        sub_bars = []
        for offset_min in [0, 15, 30, 45]:
            sub_ts = h1_ts + pd.Timedelta(minutes=offset_min)
            if sub_ts in idx_map_15m:
                sub_bars.append(idx_map_15m[sub_ts])
        h1_to_15m[h1_ts] = sub_bars

    timestamps_1h = [t for t in df_1h.index if ts <= t <= te]

    def get_risk():
        dd = (capital - peak_equity) / peak_equity if peak_equity > 0 else 0
        risk = BASE_RISK
        for dd_level, risk_scale in DD_THRESHOLDS:
            if dd < dd_level:
                risk = BASE_RISK * risk_scale
                break
        return risk

    be_activations = 0
    be_whipsaws = 0  # BE activated then stopped within same hour

    for timestamp in timestamps_1h:
        idx = idx_map_1h[timestamp]
        if idx < 70:
            continue

        hour = timestamp.hour
        day_of_week = timestamp.dayofweek
        current_date = timestamp.date()
        be_session_ok = BE_START <= hour < BE_END

        close = df_1h['close'].iat[idx]
        cur_atr = df_1h['atr'].iat[idx]
        sub_bars = h1_to_15m.get(timestamp, [])

        # Trade management on 15min bars
        if open_trade is not None and len(sub_bars) > 0:
            trade = open_trade
            atr_e = trade.atr_at_entry
            if cur_atr != cur_atr:
                cur_atr = atr_e

            if trade.state == TradeState.OPEN:
                closed = False
                for si in sub_bars:
                    h15 = high_15m[si]
                    l15 = low_15m[si]
                    c15 = close_15m[si]
                    ts_15 = pd.Timestamp(ts_15m[si])

                    if trade.direction == Signal.LONG:
                        # SL first (pessimistic: check SL before TP)
                        if l15 <= trade.current_sl:
                            _close_trade(trade, ts_15, trade.current_sl, 'stop_loss', trade.risk_used)
                            capital += capital * trade.total_pnl_percent
                            trades.append(trade)
                            open_trade = None
                            closed = True
                            break
                        # TP
                        tp = trade.entry_price + atr_e * TP_ATR
                        if h15 >= tp:
                            sl_d = abs(trade.entry_price - trade.initial_sl)
                            r = (tp - trade.entry_price) / sl_d if sl_d > 0 else 0
                            trade.partial_pnl_percent = trade.risk_used * r
                            trade.current_sl = trade.entry_price
                            trade.state = TradeState.PARTIAL
                            trade.tp_date = ts_15
                            trade.tp_price = tp
                            _close_remaining(trade, ts_15, tp, 'take_profit', trade.risk_used, 1.0)
                            capital += capital * trade.total_pnl_percent
                            trades.append(trade)
                            open_trade = None
                            closed = True
                            break
                        # BE check on 15min
                        if be_session_ok:
                            be_sl_target = trade.entry_price - BE_BUFFER * atr_e
                            if trade.current_sl < be_sl_target:
                                be_trigger = trade.entry_price + BE_TRIGGER * atr_e
                                if h15 >= be_trigger:
                                    trade.current_sl = be_sl_target
                                    be_activations += 1
                                    # Now check if same 15min bar stops us at BE
                                    if l15 <= trade.current_sl:
                                        _close_trade(trade, ts_15, trade.current_sl, 'stop_loss_be', trade.risk_used)
                                        capital += capital * trade.total_pnl_percent
                                        trades.append(trade)
                                        open_trade = None
                                        be_whipsaws += 1
                                        closed = True
                                        break
                    else:  # SHORT
                        if h15 >= trade.current_sl:
                            _close_trade(trade, ts_15, trade.current_sl, 'stop_loss', trade.risk_used)
                            capital += capital * trade.total_pnl_percent
                            trades.append(trade)
                            open_trade = None
                            closed = True
                            break
                        tp = trade.entry_price - atr_e * TP_ATR
                        if l15 <= tp:
                            sl_d = abs(trade.entry_price - trade.initial_sl)
                            r = (trade.entry_price - tp) / sl_d if sl_d > 0 else 0
                            trade.partial_pnl_percent = trade.risk_used * r
                            trade.current_sl = trade.entry_price
                            trade.state = TradeState.PARTIAL
                            trade.tp_date = ts_15
                            trade.tp_price = tp
                            _close_remaining(trade, ts_15, tp, 'take_profit', trade.risk_used, 1.0)
                            capital += capital * trade.total_pnl_percent
                            trades.append(trade)
                            open_trade = None
                            closed = True
                            break
                        if be_session_ok:
                            be_sl_target = trade.entry_price + BE_BUFFER * atr_e
                            if trade.current_sl > be_sl_target:
                                be_trigger = trade.entry_price - BE_TRIGGER * atr_e
                                if l15 <= be_trigger:
                                    trade.current_sl = be_sl_target
                                    be_activations += 1
                                    if h15 >= trade.current_sl:
                                        _close_trade(trade, ts_15, trade.current_sl, 'stop_loss_be', trade.risk_used)
                                        capital += capital * trade.total_pnl_percent
                                        trades.append(trade)
                                        open_trade = None
                                        be_whipsaws += 1
                                        closed = True
                                        break

                if closed:
                    if capital > peak_equity:
                        peak_equity = capital
                    if current_date != last_eq_date:
                        eq.append({'date': timestamp, 'equity': capital})
                        last_eq_date = current_date
                    continue

            # PARTIAL state on 15min
            if open_trade is not None and trade.state == TradeState.PARTIAL:
                closed = False
                for si in sub_bars:
                    h15 = high_15m[si]
                    l15 = low_15m[si]
                    c15 = close_15m[si]
                    ts_15 = pd.Timestamp(ts_15m[si])

                    if trade.direction == Signal.LONG:
                        if l15 <= trade.current_sl:
                            _close_remaining(trade, ts_15, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
                            capital += capital * trade.total_pnl_percent
                            trades.append(trade)
                            open_trade = None
                            closed = True
                            break
                        ns = c15 - cur_atr * TRAIL_ATR
                        if ns > trade.current_sl:
                            trade.current_sl = ns
                    else:
                        if h15 >= trade.current_sl:
                            _close_remaining(trade, ts_15, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
                            capital += capital * trade.total_pnl_percent
                            trades.append(trade)
                            open_trade = None
                            closed = True
                            break
                        ns = c15 + cur_atr * TRAIL_ATR
                        if ns < trade.current_sl:
                            trade.current_sl = ns

                if closed and capital > peak_equity:
                    peak_equity = capital

        if open_trade is None and capital > peak_equity:
            peak_equity = capital

        # Friday pause
        if day_of_week == 4:
            if current_date != last_eq_date:
                eq.append({'date': timestamp, 'equity': capital})
                last_eq_date = current_date
            continue

        # Entry logic on 1H (identical)
        if open_trade is None:
            bs = baseline.get_signal(df_1h, idx)
            if bs != Signal.NEUTRAL:
                pending = (bs, timestamp)
            if pending is not None:
                p_dir, signal_time = pending
                if (timestamp - signal_time).days > PENDING_DAYS:
                    pending = None
                else:
                    cp = df_1h['close'].iat[idx]
                    bv = baseline.get_baseline_value(df_1h, idx)
                    if bv == bv:
                        valid = True
                        if p_dir == Signal.LONG and cp <= bv:
                            pending = None
                            valid = False
                        if p_dir == Signal.SHORT and cp >= bv:
                            pending = None
                            valid = False
                        if valid and c1.get_signal(df_1h, idx) == p_dir and \
                           c2.get_signal(df_1h, idx) == p_dir and \
                           vol.has_volume(df_1h, idx):
                            atr = df_1h['atr'].iat[idx]
                            if atr == atr and atr > 0 and abs(cp - bv) / atr <= MAX_DIST:
                                entry_price = cp + SPREAD if p_dir == Signal.LONG else cp - SPREAD
                                sl = entry_price - atr * SL_ATR if p_dir == Signal.LONG else entry_price + atr * SL_ATR
                                trade = Trade(pair=PAIR, entry_date=timestamp, entry_price=entry_price,
                                              direction=p_dir, initial_sl=sl, atr_at_entry=atr)
                                trade.risk_used = get_risk()
                                open_trade = trade
                                pending = None

        if current_date != last_eq_date:
            eq.append({'date': timestamp, 'equity': capital})
            last_eq_date = current_date

    # Close remaining
    if open_trade is not None:
        fp = df_1h['close'].iloc[-1]
        fd = df_1h.index[-1]
        if open_trade.state == TradeState.OPEN:
            _close_trade(open_trade, fd, fp, 'end_of_data', open_trade.risk_used)
        else:
            _close_remaining(open_trade, fd, fp, 'end_of_data', open_trade.risk_used, 1.0)
        capital += capital * open_trade.total_pnl_percent
        trades.append(open_trade)

    return trades, eq, capital, be_activations, be_whipsaws


# =============================================================
# MAIN
# =============================================================
if __name__ == '__main__':
    print('=' * 100)
    print('  BE-VALIDIERUNG: 1H vs 15min Resolution - EURUSD')
    print('=' * 100)
    print(f'  Zeitraum: {TRADE_START} bis {TRADE_END}')
    print(f'  Spread: {SPREAD_PIPS} Pips | Risk: {BASE_RISK*100:.1f}%')
    print(f'  BE: Trigger={BE_TRIGGER} ATR, Buffer={BE_BUFFER} ATR, Session {BE_START}-{BE_END}')

    print('\nLade 1H Daten...')
    df_1h_raw = load_1h()
    df_1h, baseline, c1, c2, vol = prepare_1h(df_1h_raw)
    print(f'  1H: {len(df_1h)} Bars ({df_1h.index[0]} - {df_1h.index[-1]})')

    print('Lade 15min Daten...')
    df_15m = load_15m()
    print(f'  15m: {len(df_15m)} Bars ({df_15m.index[0]} - {df_15m.index[-1]})')

    # ---- TEST 1: Normal 1H ----
    print('\n' + '-' * 100)
    print('  TEST 1: Normaler 1H Backtest (BE auf 1H Kerzen)')
    print('-' * 100)
    trades_1h, eq_1h, cap_1h = backtest_1h_normal(df_1h, baseline, c1, c2, vol)
    m1 = calc_metrics(trades_1h, eq_1h, cap_1h)

    total_1h = len(trades_1h)
    wins_1h = sum(1 for t in trades_1h if t.total_pnl_percent > 0)
    wr_1h = wins_1h / total_1h * 100 if total_1h > 0 else 0
    ratio_1h = m1['cagr'] / abs(m1['max_drawdown']) if m1['max_drawdown'] != 0 else 0

    print(f'    Endkapital:    ${cap_1h:,.0f}')
    print(f'    CAGR:          {m1["cagr"]:+.1f}%')
    print(f'    MaxDD:         {m1["max_drawdown"]:.1f}%')
    print(f'    C/D:           {ratio_1h:.2f}')
    print(f'    PF:            {m1["profit_factor"]:.2f}')
    print(f'    Trades:        {total_1h}')
    print(f'    WR:            {wr_1h:.1f}%')

    exits_1h = {}
    for t in trades_1h:
        r = t.exit_reason or 'unknown'
        exits_1h[r] = exits_1h.get(r, 0) + 1
    print(f'    Exit-Gruende:')
    for reason, count in sorted(exits_1h.items(), key=lambda x: -x[1]):
        print(f'      {reason:<20s} {count:>5d} ({count/total_1h*100:.1f}%)')

    # ---- TEST 2: 15min Validierung ----
    print('\n' + '-' * 100)
    print('  TEST 2: 1H Signale + 15min Trade-Management')
    print('-' * 100)
    trades_15m, eq_15m, cap_15m, be_acts, be_whips = backtest_1h_with_15m(
        df_1h, df_15m, baseline, c1, c2, vol)
    m2 = calc_metrics(trades_15m, eq_15m, cap_15m)

    total_15m = len(trades_15m)
    wins_15m = sum(1 for t in trades_15m if t.total_pnl_percent > 0)
    wr_15m = wins_15m / total_15m * 100 if total_15m > 0 else 0
    ratio_15m = m2['cagr'] / abs(m2['max_drawdown']) if m2['max_drawdown'] != 0 else 0

    print(f'    Endkapital:    ${cap_15m:,.0f}')
    print(f'    CAGR:          {m2["cagr"]:+.1f}%')
    print(f'    MaxDD:         {m2["max_drawdown"]:.1f}%')
    print(f'    C/D:           {ratio_15m:.2f}')
    print(f'    PF:            {m2["profit_factor"]:.2f}')
    print(f'    Trades:        {total_15m}')
    print(f'    WR:            {wr_15m:.1f}%')
    print(f'    BE-Aktivierungen:  {be_acts}')
    print(f'    BE-Whipsaws:       {be_whips} ({be_whips/be_acts*100:.1f}% der BE-Aktivierungen)' if be_acts > 0 else '    BE-Whipsaws:       0')

    exits_15m = {}
    for t in trades_15m:
        r = t.exit_reason or 'unknown'
        exits_15m[r] = exits_15m.get(r, 0) + 1
    print(f'    Exit-Gruende:')
    for reason, count in sorted(exits_15m.items(), key=lambda x: -x[1]):
        print(f'      {reason:<20s} {count:>5d} ({count/total_15m*100:.1f}%)')

    # ---- VERGLEICH ----
    print('\n' + '=' * 100)
    print('  VERGLEICH: 1H vs 15min Resolution')
    print('=' * 100)
    print(f'    {"Metrik":<20s} {"1H normal":<18s} {"15min validiert":<18s} {"Differenz":<18s}')
    print(f'    {"-"*20} {"-"*18} {"-"*18} {"-"*18}')
    print(f'    {"Endkapital":<20s} ${cap_1h:>14,.0f}  ${cap_15m:>14,.0f}  ${cap_15m-cap_1h:>+14,.0f}')
    print(f'    {"CAGR":<20s} {m1["cagr"]:>+14.1f}%  {m2["cagr"]:>+14.1f}%  {m2["cagr"]-m1["cagr"]:>+14.1f}%')
    print(f'    {"MaxDD":<20s} {m1["max_drawdown"]:>14.1f}%  {m2["max_drawdown"]:>14.1f}%  {m2["max_drawdown"]-m1["max_drawdown"]:>+14.1f}%')
    print(f'    {"C/D":<20s} {ratio_1h:>14.2f}   {ratio_15m:>14.2f}   {ratio_15m-ratio_1h:>+14.2f}')
    print(f'    {"PF":<20s} {m1["profit_factor"]:>14.2f}   {m2["profit_factor"]:>14.2f}   {m2["profit_factor"]-m1["profit_factor"]:>+14.2f}')
    print(f'    {"Trades":<20s} {total_1h:>14d}   {total_15m:>14d}   {total_15m-total_1h:>+14d}')
    print(f'    {"WR":<20s} {wr_1h:>14.1f}%  {wr_15m:>14.1f}%  {wr_15m-wr_1h:>+14.1f}%')

    # Fazit
    if be_acts > 0:
        print(f'\n  FAZIT:')
        print(f'    BE wurde {be_acts}x aktiviert, davon {be_whips}x Whipsaw ({be_whips/be_acts*100:.1f}%)')
        print(f'    Ein Whipsaw = Preis erreicht BE-Trigger, BE wird aktiviert,')
        print(f'    aber Preis faellt in derselben 15min-Kerze zurueck unter BE-Level.')
        if m2["cagr"] > m1["cagr"] * 0.8:
            print(f'    -> BE-Ergebnis auf 1H ist REALISTISCH (15min bestaetigt)')
        else:
            print(f'    -> BE-Ergebnis auf 1H ist UEBERSCHAETZT (15min zeigt schlechtere Realitaet)')

    print()
