"""
Trade Continuation System Test
==============================
Nach TP: Paar bekommt Continuation-Pending statt permanenter Blockade.
Verschiedene Re-Entry-Bedingungen werden getestet.

Baseline: ALMA(70), SL=0.75, TP=2.0, Pending=7d, BE, DD-Throttle, 24 Paare, 1H.

Varianten:
  V0: Baseline (kein Continuation - aktuelle Strategie)
  V1: Nach TP sofort Pending -> C1+C2+WAE bestätigen (kein neues ALMA-Cross noetig)
  V2: Stoch-Flip-Back: Stoch gibt Gegensignal, dann zurueck -> Re-Entry
  V3: Stoch-Flip-Back + CCI bestaetigt
  V4: Stoch-Flip-Back + CCI + WAE bestaetigt
  V5: Zeitverzoegerter Re-Entry (X Tage warten nach TP, dann C1+C2+WAE)
  V6: Max N Continuations pro Trend (begrenzt Overtrading)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np
from datetime import datetime
from enum import Enum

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

SL_ATR = 0.75
TP_ATR = 2.0
TRAIL_ATR = 2.0
BASE_RISK = 0.02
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


class ContMode(Enum):
    NONE = 0          # V0: No continuation (baseline)
    IMMEDIATE = 1     # V1: Immediate pending after TP, C1+C2+WAE confirm
    STOCH_FLIP = 2    # V2: Stoch flips against, then back = re-entry
    STOCH_CCI = 3     # V3: Stoch flip-back + CCI confirms
    STOCH_CCI_WAE = 4 # V4: Stoch flip-back + CCI + WAE confirms
    DELAYED = 5       # V5: Wait X days after TP, then C1+C2+WAE
    LIMITED = 6       # V6: Like V1 but max N continuations per trend


def backtest_continuation(prepared, all_dates, date_idx_maps, baseline,
                          c1, c2, volume, h1_all,
                          cont_mode=ContMode.NONE,
                          delay_days=5, max_continuations=2,
                          cont_pending_window=7):
    """Backtest mit Continuation-System."""
    capital = config.INITIAL_CAPITAL
    peak_equity = capital
    ts = pd.Timestamp('2010-01-01')
    te = pd.Timestamp('2025-12-31')
    trades = []
    eq = []
    open_t = {}
    pending = {}

    # Continuation state per pair
    # cont_state[pair] = {
    #   'direction': Signal.LONG/SHORT,  # trend direction
    #   'tp_date': date,                 # when TP was hit
    #   'stoch_flipped': bool,           # stoch gave opposite signal
    #   'cont_count': int,               # number of continuations done
    #   'days_since_tp': int,            # days since TP
    # }
    cont_state = {}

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

        # --- TRADE MANAGEMENT ---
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
                                # SL hit = trend may be over, clear continuation state
                                if pair in cont_state:
                                    del cont_state[pair]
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
                                if pair in cont_state:
                                    del cont_state[pair]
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
                            be_sl_target = trade.entry_price + BE_BUFFER * trade.atr_at_entry
                            if be_allowed and trade.current_sl > be_sl_target:
                                be_trig_price = trade.entry_price - BE_TRIGGER * trade.atr_at_entry
                                if hl <= be_trig_price:
                                    trade.current_sl = be_sl_target

                    if trade_closed:
                        continue

                    if became_partial and pair in open_t:
                        # TP was hit! Handle Full Close + Continuation setup
                        tp_val = (trade.entry_price + trade.atr_at_entry * TP_ATR
                                  if trade.direction == Signal.LONG
                                  else trade.entry_price - trade.atr_at_entry * TP_ATR)

                        # Full Close: close remaining at TP
                        _close_remaining(trade, date, tp_val, 'tp_full_close', trade.risk_used, 1.0)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)

                        # Setup continuation state if enabled
                        if cont_mode != ContMode.NONE:
                            prev_count = cont_state.get(pair, {}).get('cont_count', 0)
                            cont_state[pair] = {
                                'direction': trade.direction,
                                'tp_date': date,
                                'stoch_flipped': False,
                                'cont_count': prev_count + 1,
                                'days_since_tp': 0,
                            }

                        del open_t[pair]
                        continue

                    # If still partial (shouldn't happen with full close, but safety)
                    if pair in open_t and open_t[pair].state == TradeState.PARTIAL:
                        # Handle trailing for partial state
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
                    # No 1H data - daily fallback
                    high = df['high'].iat[idx]
                    low = df['low'].iat[idx]
                    if trade.direction == Signal.LONG:
                        if low <= trade.current_sl:
                            _close_trade(trade, date, trade.current_sl, 'stop_loss', trade.risk_used)
                            capital += capital * trade.total_pnl_percent
                            trades.append(trade)
                            if pair in cont_state:
                                del cont_state[pair]
                            del open_t[pair]
                            continue
                        tp = trade.entry_price + trade.atr_at_entry * TP_ATR
                        if high >= tp:
                            sl_d = abs(trade.entry_price - trade.initial_sl)
                            r = (tp - trade.entry_price) / sl_d if sl_d > 0 else 0
                            trade.partial_pnl_percent = trade.risk_used * r * 1.0
                            _close_remaining(trade, date, tp, 'tp_full_close', trade.risk_used, 1.0)
                            capital += capital * trade.total_pnl_percent
                            trades.append(trade)
                            if cont_mode != ContMode.NONE:
                                prev_count = cont_state.get(pair, {}).get('cont_count', 0)
                                cont_state[pair] = {
                                    'direction': trade.direction,
                                    'tp_date': date,
                                    'stoch_flipped': False,
                                    'cont_count': prev_count + 1,
                                    'days_since_tp': 0,
                                }
                            del open_t[pair]
                            continue
                    else:
                        if high >= trade.current_sl:
                            _close_trade(trade, date, trade.current_sl, 'stop_loss', trade.risk_used)
                            capital += capital * trade.total_pnl_percent
                            trades.append(trade)
                            if pair in cont_state:
                                del cont_state[pair]
                            del open_t[pair]
                            continue
                        tp = trade.entry_price - trade.atr_at_entry * TP_ATR
                        if low <= tp:
                            sl_d = abs(trade.entry_price - trade.initial_sl)
                            r = (trade.entry_price - tp) / sl_d if sl_d > 0 else 0
                            trade.partial_pnl_percent = trade.risk_used * r * 1.0
                            _close_remaining(trade, date, tp, 'tp_full_close', trade.risk_used, 1.0)
                            capital += capital * trade.total_pnl_percent
                            trades.append(trade)
                            if cont_mode != ContMode.NONE:
                                prev_count = cont_state.get(pair, {}).get('cont_count', 0)
                                cont_state[pair] = {
                                    'direction': trade.direction,
                                    'tp_date': date,
                                    'stoch_flipped': False,
                                    'cont_count': prev_count + 1,
                                    'days_since_tp': 0,
                                }
                            del open_t[pair]
                            continue

            elif trade.state == TradeState.PARTIAL:
                # Shouldn't reach here with full close, but handle for safety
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

        # --- ENTRY LOGIC ---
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

            cp = df['close'].iat[idx]
            atr = df['atr'].iat[idx]
            if atr != atr or atr <= 0:
                continue
            bv = baseline.get_baseline_value(df, idx)
            if bv != bv:
                continue

            # --- CONTINUATION ENTRY CHECK ---
            if cont_mode != ContMode.NONE and pair in cont_state:
                cs = cont_state[pair]
                cs['days_since_tp'] = cs.get('days_since_tp', 0) + 1
                cont_dir = cs['direction']

                # Check trend still intact: price on right side of ALMA
                trend_ok = (cont_dir == Signal.LONG and cp > bv) or \
                           (cont_dir == Signal.SHORT and cp < bv)

                if not trend_ok:
                    # Trend reversed, cancel continuation
                    del cont_state[pair]
                    # Fall through to normal entry check below
                else:
                    # Check MaxDist
                    if abs(cp - bv) / atr > MAX_DIST:
                        continue  # Too far from baseline

                    cont_entry = False

                    if cont_mode == ContMode.IMMEDIATE:
                        # V1: C1+C2+WAE must confirm
                        if (c1.get_signal(df, idx) == cont_dir and
                            c2.get_signal(df, idx) == cont_dir and
                            volume.has_volume(df, idx)):
                            cont_entry = True

                    elif cont_mode == ContMode.STOCH_FLIP:
                        # V2: Stoch must have flipped against, then back
                        stoch_sig = c2.get_signal(df, idx)
                        if not cs['stoch_flipped']:
                            # Waiting for stoch to go against our direction
                            if cont_dir == Signal.LONG and stoch_sig == Signal.SHORT:
                                cs['stoch_flipped'] = True
                            elif cont_dir == Signal.SHORT and stoch_sig == Signal.LONG:
                                cs['stoch_flipped'] = True
                        else:
                            # Stoch flipped, now waiting for it to come back
                            if stoch_sig == cont_dir:
                                cont_entry = True

                    elif cont_mode == ContMode.STOCH_CCI:
                        # V3: Stoch flip-back + CCI confirms
                        stoch_sig = c2.get_signal(df, idx)
                        if not cs['stoch_flipped']:
                            if cont_dir == Signal.LONG and stoch_sig == Signal.SHORT:
                                cs['stoch_flipped'] = True
                            elif cont_dir == Signal.SHORT and stoch_sig == Signal.LONG:
                                cs['stoch_flipped'] = True
                        else:
                            if stoch_sig == cont_dir and c1.get_signal(df, idx) == cont_dir:
                                cont_entry = True

                    elif cont_mode == ContMode.STOCH_CCI_WAE:
                        # V4: Stoch flip-back + CCI + WAE confirms
                        stoch_sig = c2.get_signal(df, idx)
                        if not cs['stoch_flipped']:
                            if cont_dir == Signal.LONG and stoch_sig == Signal.SHORT:
                                cs['stoch_flipped'] = True
                            elif cont_dir == Signal.SHORT and stoch_sig == Signal.LONG:
                                cs['stoch_flipped'] = True
                        else:
                            if (stoch_sig == cont_dir and
                                c1.get_signal(df, idx) == cont_dir and
                                volume.has_volume(df, idx)):
                                cont_entry = True

                    elif cont_mode == ContMode.DELAYED:
                        # V5: Wait X days, then C1+C2+WAE
                        if cs['days_since_tp'] >= delay_days:
                            if (c1.get_signal(df, idx) == cont_dir and
                                c2.get_signal(df, idx) == cont_dir and
                                volume.has_volume(df, idx)):
                                cont_entry = True

                    elif cont_mode == ContMode.LIMITED:
                        # V6: Like V1 but max N continuations
                        if cs['cont_count'] <= max_continuations:
                            if (c1.get_signal(df, idx) == cont_dir and
                                c2.get_signal(df, idx) == cont_dir and
                                volume.has_volume(df, idx)):
                                cont_entry = True

                    if cont_entry:
                        current_risk = get_risk()
                        sl = cp - atr * SL_ATR if cont_dir == Signal.LONG else cp + atr * SL_ATR
                        trade = Trade(pair=pair, entry_date=date, entry_price=cp,
                                      direction=cont_dir, initial_sl=sl, atr_at_entry=atr)
                        trade.risk_used = current_risk
                        open_t[pair] = trade
                        del cont_state[pair]  # Clear cont state, will be re-set if this trade also hits TP
                        continue  # Skip normal entry for this pair
                    else:
                        continue  # Still waiting for continuation, skip normal entry

            # --- NORMAL ENTRY (ALMA Cross + Pending) ---
            bs = baseline.get_signal(df, idx)
            if bs != Signal.NEUTRAL:
                pending[pair] = (bs, PENDING_WINDOW)
                # New ALMA cross = cancel any old continuation
                if pair in cont_state:
                    del cont_state[pair]

            if pair not in pending:
                continue
            p_dir, p_days = pending[pair]
            if p_days <= 0:
                del pending[pair]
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

        # Expire pending signals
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

        # Expire old continuation states (max 30 days)
        cont_expired = []
        for pair in cont_state:
            if cont_state[pair].get('days_since_tp', 0) > 30:
                cont_expired.append(pair)
        for pair in cont_expired:
            del cont_state[pair]

        eq.append({'date': date, 'equity': capital})

    # Close remaining trades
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
    h1_all = load_1h_with_hours('data/1HCSV')
    print(f'{len(h1_all)} Paare mit 1H Daten geladen')

    # =====================================================
    # Test all variants
    # =====================================================
    test_configs = [
        ('V0: Baseline (kein Cont.)', ContMode.NONE, {}),
        ('V1: Sofort C1+C2+WAE', ContMode.IMMEDIATE, {}),
        ('V2: Stoch Flip-Back', ContMode.STOCH_FLIP, {}),
        ('V3: Stoch Flip + CCI', ContMode.STOCH_CCI, {}),
        ('V4: Stoch Flip + CCI + WAE', ContMode.STOCH_CCI_WAE, {}),
        ('V5: Delay 3d + C1+C2+WAE', ContMode.DELAYED, {'delay_days': 3}),
        ('V5b: Delay 5d + C1+C2+WAE', ContMode.DELAYED, {'delay_days': 5}),
        ('V5c: Delay 7d + C1+C2+WAE', ContMode.DELAYED, {'delay_days': 7}),
        ('V5d: Delay 10d + C1+C2+WAE', ContMode.DELAYED, {'delay_days': 10}),
        ('V6a: V1 max 1 Cont.', ContMode.LIMITED, {'max_continuations': 1}),
        ('V6b: V1 max 2 Cont.', ContMode.LIMITED, {'max_continuations': 2}),
        ('V6c: V1 max 3 Cont.', ContMode.LIMITED, {'max_continuations': 3}),
    ]

    total = len(test_configs)
    print(f'\n{"="*130}')
    print(f'  CONTINUATION SYSTEM TEST: {total} Varianten')
    print(f'  (ALMA(70), SL=0.75, TP=2.0, Pending=7d, BE, DD-Throttle, 24 Paare, 1H)')
    print(f'{"="*130}')

    results = []

    for i, (label, mode, kwargs) in enumerate(test_configs):
        print(f'  [{i+1}/{total}] {label}...', end=' ', flush=True)

        t, e, cap = backtest_continuation(prepared, all_dates, date_idx_maps,
                                           baseline, c1, c2, volume, h1_all,
                                           cont_mode=mode, **kwargs)
        m = calc_metrics(t, e, cap)
        ratio = m['cagr'] / abs(m['max_drawdown']) if m['max_drawdown'] != 0 else 0

        results.append({
            'label': label, 'cagr': m['cagr'], 'dd': m['max_drawdown'],
            'pf': m['profit_factor'], 'ratio': ratio,
            'trades': m['total_trades'], 'wr': m['win_rate'],
        })
        print(f'CAGR={m["cagr"]:+.1f}% DD={m["max_drawdown"]:.1f}% PF={m["profit_factor"]:.2f} '
              f'C/D={ratio:.2f} Trades={m["total_trades"]} WR={m["win_rate"]:.1f}%')

    # Ranking nach PF
    results_sorted = sorted(results, key=lambda x: x['pf'], reverse=True)

    print(f'\n{"="*130}')
    print(f'  RANKING nach PF')
    print(f'{"="*130}')
    print(f'  {"#":>3s} {"Variante":>35s} {"CAGR":>8s} {"MaxDD":>8s} {"PF":>6s} '
          f'{"C/D":>7s} {"Trades":>7s} {"WR":>6s}')
    print(f'  {"---":>3s} {"-"*35} {"-"*8} {"-"*8} {"-"*6} {"-"*7} {"-"*7} {"-"*6}')

    for rank, r in enumerate(results_sorted, 1):
        marker = ' <-- AKTUELL' if 'V0' in r['label'] else ''
        if rank == 1 and 'V0' not in r['label']:
            marker = ' <-- BEST'
        print(f'  {rank:>3d} {r["label"]:>35s} {r["cagr"]:>+7.1f}% {r["dd"]:>7.1f}% '
              f'{r["pf"]:>5.2f} {r["ratio"]:>6.2f} {r["trades"]:>7d} {r["wr"]:>5.1f}%{marker}')

    # Ranking nach C/D
    results_cd = sorted(results, key=lambda x: x['ratio'], reverse=True)

    print(f'\n{"="*130}')
    print(f'  RANKING nach C/D')
    print(f'{"="*130}')
    print(f'  {"#":>3s} {"Variante":>35s} {"CAGR":>8s} {"MaxDD":>8s} {"PF":>6s} '
          f'{"C/D":>7s} {"Trades":>7s} {"WR":>6s}')
    print(f'  {"---":>3s} {"-"*35} {"-"*8} {"-"*8} {"-"*6} {"-"*7} {"-"*7} {"-"*6}')

    for rank, r in enumerate(results_cd, 1):
        marker = ' <-- AKTUELL' if 'V0' in r['label'] else ''
        if rank == 1 and 'V0' not in r['label']:
            marker = ' <-- BEST'
        print(f'  {rank:>3d} {r["label"]:>35s} {r["cagr"]:>+7.1f}% {r["dd"]:>7.1f}% '
              f'{r["pf"]:>5.2f} {r["ratio"]:>6.2f} {r["trades"]:>7d} {r["wr"]:>5.1f}%{marker}')

    elapsed = (datetime.now() - t0).total_seconds()
    print(f'\n  Gesamtzeit: {elapsed:.0f}s')
