"""
Test: Dual ALMA + BE-Regel (Session 06-24, 1H-Resolution)
==========================================================
Vergleich aller 4 Kombinationen auf 28 Paaren:
1. Single ALMA(70) ohne BE
2. Single ALMA(70) + BE (Session 06-24, Buffer 0.05, Trigger 0.10)
3. Dual ALMA (S80/F15) ohne BE
4. Dual ALMA (S80/F15) + BE (Session 06-24, Buffer 0.05, Trigger 0.10)

BE-Regel wird auf 1H-Resolution getestet (realistisch).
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

SL_ATR = 1.5
TP_ATR = 2.0
BASE_RISK = 0.02
MAX_DIST = 3.0
PENDING_WINDOW = 7
DD_THRESHOLDS = [(-0.15, 0.75), (-0.25, 0.50), (-0.40, 0.25)]

# BE Settings
BE_TRIGGER_ATR = 0.10
BE_BUFFER_ATR = 0.05
BE_SESSION_START = 6
BE_SESSION_END = 24


def calc_alma(close_values, period, offset=0.85, sigma=6):
    """Berechne ALMA als numpy array."""
    n = len(close_values)
    m = offset * (period - 1)
    s = period / sigma
    weights = np.array([np.exp(-((i - m) ** 2) / (2 * s * s)) for i in range(period)])
    weights = weights / weights.sum()
    alma = np.full(n, np.nan)
    for i in range(period - 1, n):
        alma[i] = np.sum(close_values[i - period + 1:i + 1] * weights)
    return alma


def load_1h_with_hours(folder='data/1HCSV'):
    """Lade 1H Daten mit Stunden-Info als numpy arrays."""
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


def manage_open_trade_1h(trade, pair, date, df, idx, cur_atr, h1_all,
                          use_be, open_t, trades, capital_ref):
    """Verwalte einen offenen Trade mit optionalem BE auf 1H-Resolution.
    capital_ref: [capital] als Liste damit wir es mutieren koennen.
    Returns True wenn Trade geschlossen wurde."""
    capital = capital_ref[0]
    h1 = h1_all.get(pair, {}).get(date) if h1_all and use_be else None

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

                be_allowed = BE_SESSION_START <= hour < BE_SESSION_END if BE_SESSION_START <= BE_SESSION_END else (hour >= BE_SESSION_START or hour < BE_SESSION_END)

                if trade.direction == Signal.LONG:
                    if hl <= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, 'stop_loss', trade.risk_used)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        capital_ref[0] = capital
                        return True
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
                    be_sl_target = trade.entry_price - BE_BUFFER_ATR * trade.atr_at_entry
                    if use_be and be_allowed and trade.current_sl < be_sl_target:
                        be_trigger = trade.entry_price + BE_TRIGGER_ATR * trade.atr_at_entry
                        if hh >= be_trigger:
                            trade.current_sl = be_sl_target
                else:
                    if hh >= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, 'stop_loss', trade.risk_used)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        capital_ref[0] = capital
                        return True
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
                    be_sl_target = trade.entry_price + BE_BUFFER_ATR * trade.atr_at_entry
                    if use_be and be_allowed and trade.current_sl > be_sl_target:
                        be_trigger = trade.entry_price - BE_TRIGGER_ATR * trade.atr_at_entry
                        if hl <= be_trigger:
                            trade.current_sl = be_sl_target

            if trade_closed:
                return True

            # Handle trailing after TP on same day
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
                                capital_ref[0] = capital
                                return True
                            ns = hc2 - cur_atr * 2.0
                            if ns > trade.current_sl:
                                trade.current_sl = ns
                        else:
                            if hh2 >= trade.current_sl:
                                _close_remaining(trade, date, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
                                capital += capital * trade.total_pnl_percent
                                trades.append(trade)
                                del open_t[pair]
                                capital_ref[0] = capital
                                return True
                            ns = hc2 + cur_atr * 2.0
                            if ns < trade.current_sl:
                                trade.current_sl = ns
        else:
            # Daily fallback (kein 1H vorhanden)
            high = df['high'].iat[idx]
            low = df['low'].iat[idx]
            if trade.direction == Signal.LONG:
                if low <= trade.current_sl:
                    _close_trade(trade, date, trade.current_sl, 'stop_loss', trade.risk_used)
                    capital += capital * trade.total_pnl_percent
                    trades.append(trade)
                    del open_t[pair]
                    capital_ref[0] = capital
                    return True
                tp = trade.entry_price + trade.atr_at_entry * TP_ATR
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
                    capital_ref[0] = capital
                    return True
                tp = trade.entry_price - trade.atr_at_entry * TP_ATR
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
                        capital_ref[0] = capital
                        return True
                    ns = hc - cur_atr * 2.0
                    if ns > trade.current_sl:
                        trade.current_sl = ns
                else:
                    if hh >= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        capital_ref[0] = capital
                        return True
                    ns = hc + cur_atr * 2.0
                    if ns < trade.current_sl:
                        trade.current_sl = ns
        else:
            close = df['close'].iat[idx]
            high = df['high'].iat[idx]
            low = df['low'].iat[idx]
            if trade.direction == Signal.LONG:
                if low <= trade.current_sl:
                    _close_remaining(trade, date, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
                    capital += capital * trade.total_pnl_percent
                    trades.append(trade)
                    del open_t[pair]
                    capital_ref[0] = capital
                    return True
                ns = close - cur_atr * 2.0
                if ns > trade.current_sl:
                    trade.current_sl = ns
            else:
                if high >= trade.current_sl:
                    _close_remaining(trade, date, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
                    capital += capital * trade.total_pnl_percent
                    trades.append(trade)
                    del open_t[pair]
                    capital_ref[0] = capital
                    return True
                ns = close + cur_atr * 2.0
                if ns < trade.current_sl:
                    trade.current_sl = ns

    capital_ref[0] = capital
    return False


def backtest_single_alma_be(prepared, all_dates, date_idx_maps, baseline_col,
                             c1, c2, volume, trade_start, trade_end, use_be, h1_all):
    """Single ALMA(70) mit Pending(7d) + optionalem BE."""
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

        capital_ref = [capital]
        for pair in list(open_t.keys()):
            dim = date_idx_maps[pair]
            if date not in dim:
                continue
            idx = dim[date]
            df = prepared[pair]
            trade = open_t[pair]
            cur_atr = df['atr'].iat[idx]
            if cur_atr != cur_atr:
                cur_atr = trade.atr_at_entry
            manage_open_trade_1h(trade, pair, date, df, idx, cur_atr, h1_all,
                                  use_be, open_t, trades, capital_ref)
        capital = capital_ref[0]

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

            bv = df[baseline_col].iat[idx]
            bv_prev = df[baseline_col].iat[idx - 1]
            close = df['close'].iat[idx]
            prev_close = df['close'].iat[idx - 1]
            if bv != bv or bv_prev != bv_prev:
                continue

            bs = Signal.NEUTRAL
            if prev_close <= bv_prev and close > bv:
                bs = Signal.LONG
            elif prev_close >= bv_prev and close < bv:
                bs = Signal.SHORT

            if bs != Signal.NEUTRAL:
                pending[pair] = (bs, PENDING_WINDOW)

            if pair not in pending:
                continue
            p_dir, p_days = pending[pair]
            if p_days <= 0:
                del pending[pair]
                continue

            close = df['close'].iat[idx]
            bv = df[baseline_col].iat[idx]
            if bv != bv:
                continue
            if p_dir == Signal.LONG and close <= bv:
                del pending[pair]
                continue
            if p_dir == Signal.SHORT and close >= bv:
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
            if abs(close - bv) / atr > MAX_DIST:
                pending[pair] = (p_dir, p_days - 1)
                continue

            current_risk = get_risk()
            sl = close - atr * SL_ATR if p_dir == Signal.LONG else close + atr * SL_ATR
            trade = Trade(pair=pair, entry_date=date, entry_price=close,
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


def backtest_dual_alma_be(prepared, all_dates, date_idx_maps, alma_data,
                           c1, c2, volume, trade_start, trade_end, use_be, h1_all):
    """Dual ALMA ueber alle 28 Paare mit optionalem BE."""
    capital = config.INITIAL_CAPITAL
    peak_equity = capital
    ts = pd.Timestamp(trade_start)
    te = pd.Timestamp(trade_end)
    trades = []
    eq = []
    open_t = {}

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

        capital_ref = [capital]
        for pair in list(open_t.keys()):
            dim = date_idx_maps[pair]
            if date not in dim:
                continue
            idx = dim[date]
            df = prepared[pair]
            trade = open_t[pair]
            cur_atr = df['atr'].iat[idx]
            if cur_atr != cur_atr:
                cur_atr = trade.atr_at_entry
            manage_open_trade_1h(trade, pair, date, df, idx, cur_atr, h1_all,
                                  use_be, open_t, trades, capital_ref)
        capital = capital_ref[0]

        if capital > peak_equity:
            peak_equity = capital

        for pair in prepared:
            if pair in open_t:
                continue
            dim = date_idx_maps[pair]
            if date not in dim:
                continue
            idx = dim[date]
            df = prepared[pair]
            if date.dayofweek == 4:
                continue

            a_slow, a_fast = alma_data[pair]

            if idx < 1 or idx >= len(a_slow):
                continue
            as_val = a_slow[idx]
            af_val = a_fast[idx]
            af_prev = a_fast[idx - 1]
            if as_val != as_val or af_val != af_val or af_prev != af_prev:
                continue

            close = df['close'].iat[idx]
            prev_close = df['close'].iat[idx - 1]
            atr = df['atr'].iat[idx]
            if atr != atr or atr <= 0:
                continue

            # Dual ALMA Signal
            signal = Signal.NEUTRAL
            if close > as_val and close > af_val and prev_close <= af_prev:
                signal = Signal.LONG
            elif close < as_val and close < af_val and prev_close >= af_prev:
                signal = Signal.SHORT

            if signal == Signal.NEUTRAL:
                continue

            # Bestaetigungen
            if c1.get_signal(df, idx) != signal:
                continue
            if c2.get_signal(df, idx) != signal:
                continue
            if not volume.has_volume(df, idx):
                continue

            # MaxDist (gegen ALMA slow)
            if abs(close - as_val) / atr > MAX_DIST:
                continue

            current_risk = get_risk()
            sl = close - atr * SL_ATR if signal == Signal.LONG else close + atr * SL_ATR
            trade = Trade(pair=pair, entry_date=date, entry_price=close,
                          direction=signal, initial_sl=sl, atr_at_entry=atr)
            trade.risk_used = current_risk
            open_t[pair] = trade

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
    print('Lade Daily Daten...')
    all_data = load_all_pairs('data')

    baseline = BASELINES['alma'](period=70)
    c1 = CONFIRMATIONS['cci'](period=20)
    c2 = CONFIRMATIONS['stochastic'](k_period=14, d_period=3, smooth=5)
    volume = VOLUME_INDICATORS['wae']()

    # Prepare data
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
        close_vals = df['close'].values
        df['alma_70'] = calc_alma(close_vals, 70)
        prepared[pair] = df
        date_idx_maps[pair] = {d: i for i, d in enumerate(df.index)}

    all_dates = sorted(set().union(*[set(df.index.tolist()) for df in prepared.values()]))

    print('Lade 1H Daten...')
    h1_all = load_1h_with_hours('data/1HCSV')
    print(f'{len(h1_all)} Paare mit 1H Daten geladen')

    # Dual ALMA berechnen (S80/F15 = bester aus vorherigem Test)
    SLOW = 80
    FAST = 15
    alma_data = {}
    for pair in prepared:
        close_vals = prepared[pair]['close'].values
        alma_data[pair] = (calc_alma(close_vals, SLOW), calc_alma(close_vals, FAST))

    # Auch weitere Dual-Configs testen
    dual_configs = [
        (80, 15, 'Dual S80/F15'),
        (70, 15, 'Dual S70/F15'),
        (60, 15, 'Dual S60/F15'),
        (80, 20, 'Dual S80/F20'),
        (100, 15, 'Dual S100/F15'),
    ]

    results = []

    # =====================================================
    # 1. Single ALMA(70) ohne BE
    # =====================================================
    print('\n[1/4+] Single ALMA(70) ohne BE...')
    t, e, cap = backtest_single_alma_be(prepared, all_dates, date_idx_maps, 'alma_70',
                                         c1, c2, volume, '2010-01-01', '2025-12-31',
                                         use_be=False, h1_all=h1_all)
    m = calc_metrics(t, e, cap)
    wins = sum(1 for x in t if x.total_pnl_percent > 0)
    losses = sum(1 for x in t if x.total_pnl_percent < 0)
    pair_pnl = {}
    for x in t:
        pair_pnl[x.pair] = pair_pnl.get(x.pair, 0) + x.total_pnl_percent * 100
    pos_p = sum(1 for v in pair_pnl.values() if v > 0)
    ratio = m['cagr'] / abs(m['max_drawdown']) if m['max_drawdown'] != 0 else 0
    results.append({
        'label': 'Single ALMA(70)', 'be': 'NEIN',
        'cagr': m['cagr'], 'dd': m['max_drawdown'], 'pf': m['profit_factor'],
        'wins': wins, 'losses': losses, 'trades': m['total_trades'],
        'wr': m['win_rate'], 'pos_p': pos_p, 'ratio': ratio, 'cap': cap,
        'pair_pnl': pair_pnl,
    })
    print(f'  CAGR={m["cagr"]:+.1f}% DD={m["max_drawdown"]:.1f}% C/D={ratio:.2f} Trades={m["total_trades"]}')

    # =====================================================
    # 2. Single ALMA(70) + BE
    # =====================================================
    print('[2/4+] Single ALMA(70) + BE (Session 06-24, T=0.10, B=0.05)...')
    t, e, cap = backtest_single_alma_be(prepared, all_dates, date_idx_maps, 'alma_70',
                                         c1, c2, volume, '2010-01-01', '2025-12-31',
                                         use_be=True, h1_all=h1_all)
    m = calc_metrics(t, e, cap)
    wins = sum(1 for x in t if x.total_pnl_percent > 0)
    losses = sum(1 for x in t if x.total_pnl_percent < 0)
    pair_pnl = {}
    for x in t:
        pair_pnl[x.pair] = pair_pnl.get(x.pair, 0) + x.total_pnl_percent * 100
    pos_p = sum(1 for v in pair_pnl.values() if v > 0)
    ratio = m['cagr'] / abs(m['max_drawdown']) if m['max_drawdown'] != 0 else 0
    results.append({
        'label': 'Single ALMA(70)+BE', 'be': 'JA',
        'cagr': m['cagr'], 'dd': m['max_drawdown'], 'pf': m['profit_factor'],
        'wins': wins, 'losses': losses, 'trades': m['total_trades'],
        'wr': m['win_rate'], 'pos_p': pos_p, 'ratio': ratio, 'cap': cap,
        'pair_pnl': pair_pnl,
    })
    print(f'  CAGR={m["cagr"]:+.1f}% DD={m["max_drawdown"]:.1f}% C/D={ratio:.2f} Trades={m["total_trades"]}')

    # =====================================================
    # 3. Dual ALMA ohne BE (mehrere Configs)
    # =====================================================
    for slow, fast, label in dual_configs:
        print(f'[3/4+] {label} ohne BE...', end=' ', flush=True)
        ad = {}
        for pair in prepared:
            close_vals = prepared[pair]['close'].values
            ad[pair] = (calc_alma(close_vals, slow), calc_alma(close_vals, fast))

        t, e, cap = backtest_dual_alma_be(prepared, all_dates, date_idx_maps, ad,
                                           c1, c2, volume, '2010-01-01', '2025-12-31',
                                           use_be=False, h1_all=h1_all)
        m = calc_metrics(t, e, cap)
        wins = sum(1 for x in t if x.total_pnl_percent > 0)
        losses = sum(1 for x in t if x.total_pnl_percent < 0)
        pair_pnl = {}
        for x in t:
            pair_pnl[x.pair] = pair_pnl.get(x.pair, 0) + x.total_pnl_percent * 100
        pos_p = sum(1 for v in pair_pnl.values() if v > 0)
        ratio = m['cagr'] / abs(m['max_drawdown']) if m['max_drawdown'] != 0 else 0
        results.append({
            'label': f'{label}', 'be': 'NEIN',
            'cagr': m['cagr'], 'dd': m['max_drawdown'], 'pf': m['profit_factor'],
            'wins': wins, 'losses': losses, 'trades': m['total_trades'],
            'wr': m['win_rate'], 'pos_p': pos_p, 'ratio': ratio, 'cap': cap,
            'pair_pnl': pair_pnl,
        })
        print(f'CAGR={m["cagr"]:+.1f}% DD={m["max_drawdown"]:.1f}% C/D={ratio:.2f} Trades={m["total_trades"]}')

    # =====================================================
    # 4. Dual ALMA + BE (mehrere Configs)
    # =====================================================
    for slow, fast, label in dual_configs:
        print(f'[4/4+] {label} + BE...', end=' ', flush=True)
        ad = {}
        for pair in prepared:
            close_vals = prepared[pair]['close'].values
            ad[pair] = (calc_alma(close_vals, slow), calc_alma(close_vals, fast))

        t, e, cap = backtest_dual_alma_be(prepared, all_dates, date_idx_maps, ad,
                                           c1, c2, volume, '2010-01-01', '2025-12-31',
                                           use_be=True, h1_all=h1_all)
        m = calc_metrics(t, e, cap)
        wins = sum(1 for x in t if x.total_pnl_percent > 0)
        losses = sum(1 for x in t if x.total_pnl_percent < 0)
        pair_pnl = {}
        for x in t:
            pair_pnl[x.pair] = pair_pnl.get(x.pair, 0) + x.total_pnl_percent * 100
        pos_p = sum(1 for v in pair_pnl.values() if v > 0)
        ratio = m['cagr'] / abs(m['max_drawdown']) if m['max_drawdown'] != 0 else 0
        results.append({
            'label': f'{label}+BE', 'be': 'JA',
            'cagr': m['cagr'], 'dd': m['max_drawdown'], 'pf': m['profit_factor'],
            'wins': wins, 'losses': losses, 'trades': m['total_trades'],
            'wr': m['win_rate'], 'pos_p': pos_p, 'ratio': ratio, 'cap': cap,
            'pair_pnl': pair_pnl,
        })
        print(f'CAGR={m["cagr"]:+.1f}% DD={m["max_drawdown"]:.1f}% C/D={ratio:.2f} Trades={m["total_trades"]}')

    # =====================================================
    # Ergebnis-Tabelle
    # =====================================================
    results_sorted = sorted(results, key=lambda x: x['ratio'], reverse=True)

    print()
    print('=' * 130)
    print('  VERGLEICH: Single vs Dual ALMA, mit und ohne BE (1H-Resolution)')
    print(f'  BE: Session {BE_SESSION_START:02d}-{BE_SESSION_END:02d} UTC, Trigger={BE_TRIGGER_ATR} ATR, Buffer={BE_BUFFER_ATR} ATR')
    print('=' * 130)
    print(f'  {"#":>3s} {"Config":<22s} {"BE":>4s} {"CAGR":>8s} {"MaxDD":>8s} {"C/D":>7s} {"PF":>6s} '
          f'{"W":>5s} {"L":>5s} {"Trades":>6s} {"WR":>5s} '
          f'{"+P":>3s} {"Endkapital":>16s}')
    print(f'  {"---":>3s} {"-"*22} {"-"*4} {"-"*8} {"-"*8} {"-"*7} {"-"*6} '
          f'{"-"*5} {"-"*5} {"-"*6} {"-"*5} '
          f'{"-"*3} {"-"*16}')

    for rank, r in enumerate(results_sorted, 1):
        print(f'  {rank:>3d} {r["label"]:<22s} {r["be"]:>4s} {r["cagr"]:>+7.1f}% {r["dd"]:>7.1f}% '
              f'{r["ratio"]:>6.2f} {r["pf"]:>5.2f} '
              f'{r["wins"]:>5d} {r["losses"]:>5d} {r["trades"]:>6d} {r["wr"]:>4.1f}% '
              f'{r["pos_p"]:>3d} {r["cap"]:>16,.0f}')

    # =====================================================
    # Zusammenfassung: Effekt von BE auf jede Strategie
    # =====================================================
    print()
    print('=' * 130)
    print('  BE-EFFEKT PRO STRATEGIE')
    print('=' * 130)
    print(f'  {"Strategie":<22s} {"ohne BE":>12s} {"mit BE":>12s} {"CAGR Diff":>10s} '
          f'{"DD ohne":>8s} {"DD mit":>8s} {"DD Diff":>8s} '
          f'{"C/D ohne":>8s} {"C/D mit":>8s}')
    print(f'  {"-"*22} {"-"*12} {"-"*12} {"-"*10} {"-"*8} {"-"*8} {"-"*8} {"-"*8} {"-"*8}')

    # Pair: ohne BE vs mit BE
    seen = set()
    for r in results:
        base_label = r['label'].replace('+BE', '')
        if base_label in seen:
            continue
        ohne = [x for x in results if x['label'] == base_label and x['be'] == 'NEIN']
        mit = [x for x in results if (x['label'] == base_label + '+BE' or x['label'] == base_label) and x['be'] == 'JA']
        if ohne and mit:
            o = ohne[0]
            m_val = mit[0]
            print(f'  {base_label:<22s} {o["cagr"]:>+11.1f}% {m_val["cagr"]:>+11.1f}% '
                  f'{m_val["cagr"]-o["cagr"]:>+9.1f}% '
                  f'{o["dd"]:>7.1f}% {m_val["dd"]:>7.1f}% {m_val["dd"]-o["dd"]:>+7.1f}% '
                  f'{o["ratio"]:>7.2f} {m_val["ratio"]:>7.2f}')
            seen.add(base_label)

    print()
