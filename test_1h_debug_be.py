"""
Debug: Vergleiche 1H vs 15min Trade-fuer-Trade
Zeige die ersten 20 Trades wo sich 1H und 15m unterscheiden.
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
import config

PAIR = "EURUSD"
SPREAD = 0.5 * 0.0001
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


def backtest_1h_detailed(df_1h, bl, c1, c2, vo):
    """1H backtest with detailed BE tracking per trade."""
    capital = config.INITIAL_CAPITAL
    peak = capital
    ts = pd.Timestamp(TRADE_START)
    te = pd.Timestamp(TRADE_END)
    results = []  # list of dicts with trade details
    open_trade = None
    pending = None
    idx_map = {t: i for i, t in enumerate(df_1h.index)}

    def get_risk():
        dd = (capital - peak) / peak if peak > 0 else 0
        r = BASE_RISK
        for dl, rs in DD_THRESHOLDS:
            if dd < dl: r = BASE_RISK * rs; break
        return r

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
            info = t._debug_info  # our custom field

            if t.state == TradeState.OPEN:
                if t.direction == Signal.LONG:
                    if lo <= t.current_sl:
                        _close_trade(t, timestamp, t.current_sl, 'stop_loss', t.risk_used)
                        capital += capital * t.total_pnl_percent
                        info['exit_reason'] = 'stop_loss'
                        info['exit_time'] = timestamp
                        info['exit_price'] = t.current_sl
                        info['be_was_active'] = info.get('be_activated', False)
                        results.append(info)
                        open_trade = None
                    else:
                        tp = t.entry_price + a * TP_ATR
                        if hi >= tp:
                            sl_d = abs(t.entry_price - t.initial_sl)
                            r = (tp - t.entry_price) / sl_d if sl_d > 0 else 0
                            t.partial_pnl_percent = t.risk_used * r
                            t.current_sl = t.entry_price
                            t.state = TradeState.PARTIAL
                            t.tp_date = timestamp; t.tp_price = tp
                            _close_remaining(t, timestamp, tp, 'take_profit', t.risk_used, 1.0)
                            capital += capital * t.total_pnl_percent
                            info['exit_reason'] = 'take_profit'
                            info['exit_time'] = timestamp
                            info['exit_price'] = tp
                            results.append(info)
                            open_trade = None
                        elif be_ok:
                            be_sl = t.entry_price - BE_BUFFER * a
                            if t.current_sl < be_sl:
                                if hi >= t.entry_price + BE_TRIGGER * a:
                                    t.current_sl = be_sl
                                    info['be_activated'] = True
                                    info['be_candle'] = timestamp
                else:
                    if hi >= t.current_sl:
                        _close_trade(t, timestamp, t.current_sl, 'stop_loss', t.risk_used)
                        capital += capital * t.total_pnl_percent
                        info['exit_reason'] = 'stop_loss'
                        info['exit_time'] = timestamp
                        info['exit_price'] = t.current_sl
                        info['be_was_active'] = info.get('be_activated', False)
                        results.append(info)
                        open_trade = None
                    else:
                        tp = t.entry_price - a * TP_ATR
                        if lo <= tp:
                            sl_d = abs(t.entry_price - t.initial_sl)
                            r = (t.entry_price - tp) / sl_d if sl_d > 0 else 0
                            t.partial_pnl_percent = t.risk_used * r
                            t.current_sl = t.entry_price
                            t.state = TradeState.PARTIAL
                            t.tp_date = timestamp; t.tp_price = tp
                            _close_remaining(t, timestamp, tp, 'take_profit', t.risk_used, 1.0)
                            capital += capital * t.total_pnl_percent
                            info['exit_reason'] = 'take_profit'
                            info['exit_time'] = timestamp
                            info['exit_price'] = tp
                            results.append(info)
                            open_trade = None
                        elif be_ok:
                            be_sl = t.entry_price + BE_BUFFER * a
                            if t.current_sl > be_sl:
                                if lo <= t.entry_price - BE_TRIGGER * a:
                                    t.current_sl = be_sl
                                    info['be_activated'] = True
                                    info['be_candle'] = timestamp

            elif t.state == TradeState.PARTIAL:
                if t.direction == Signal.LONG:
                    if lo <= t.current_sl:
                        _close_remaining(t, timestamp, t.current_sl, 'trailing_stop', t.risk_used, 1.0)
                        capital += capital * t.total_pnl_percent
                        info['exit_reason'] = 'trailing_stop'
                        info['exit_time'] = timestamp
                        results.append(info)
                        open_trade = None
                    else:
                        ns = cl - ca * TRAIL_ATR
                        if ns > t.current_sl: t.current_sl = ns
                else:
                    if hi >= t.current_sl:
                        _close_remaining(t, timestamp, t.current_sl, 'trailing_stop', t.risk_used, 1.0)
                        capital += capital * t.total_pnl_percent
                        info['exit_reason'] = 'trailing_stop'
                        info['exit_time'] = timestamp
                        results.append(info)
                        open_trade = None
                    else:
                        ns = cl + ca * TRAIL_ATR
                        if ns < t.current_sl: t.current_sl = ns

            if open_trade is None and capital > peak:
                peak = capital

        if dow == 4:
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
                                trade.risk_used = get_risk()
                                trade._debug_info = {
                                    'entry_time': timestamp,
                                    'entry_price': ep,
                                    'direction': 'LONG' if p_dir == Signal.LONG else 'SHORT',
                                    'atr': a,
                                    'original_sl': sl,
                                    'be_trigger_price': ep + BE_TRIGGER * a if p_dir == Signal.LONG else ep - BE_TRIGGER * a,
                                    'be_sl_target': ep - BE_BUFFER * a if p_dir == Signal.LONG else ep + BE_BUFFER * a,
                                    'tp_price': ep + a * TP_ATR if p_dir == Signal.LONG else ep - a * TP_ATR,
                                    'be_activated': False,
                                    'pnl': 0,
                                }
                                open_trade = trade
                                pending = None

    return results


if __name__ == '__main__':
    print('Lade Daten...')
    df_1h_raw, df_15m = load_data()
    df_1h, bl, c1, c2, vo = prepare(df_1h_raw)

    print('1H Backtest mit Detail-Tracking...')
    results = backtest_1h_detailed(df_1h, bl, c1, c2, vo)

    # Analyse: BE-Aktivierungen
    be_trades = [r for r in results if r.get('be_activated')]
    be_then_sl = [r for r in be_trades if r['exit_reason'] == 'stop_loss']

    print(f'\nTotal Trades: {len(results)}')
    print(f'BE aktiviert: {len(be_trades)}')
    print(f'BE aktiviert -> dann SL: {len(be_then_sl)} (bei BE-Level gestoppt)')
    print(f'BE aktiviert -> TP: {sum(1 for r in be_trades if r["exit_reason"] == "take_profit")}')

    # Zeige erste 15 BE-Trades im Detail
    print(f'\n{"="*120}')
    print('DETAIL: Erste 15 BE-Trades')
    print(f'{"="*120}')

    idx_map_15m = {t: i for i, t in enumerate(df_15m.index)}
    high_15m = df_15m['high'].values
    low_15m = df_15m['low'].values
    close_15m = df_15m['close'].values

    count = 0
    for r in be_trades[:15]:
        count += 1
        entry = r['entry_time']
        be_candle = r.get('be_candle', 'N/A')
        exit_t = r['exit_time']
        d = r['direction']
        ep = r['entry_price']
        sl_orig = r['original_sl']
        be_trig = r['be_trigger_price']
        be_sl = r['be_sl_target']
        tp = r['tp_price']
        atr = r['atr']

        print(f'\n  Trade #{count}: {d} Entry={entry} @ {ep:.5f}')
        print(f'    ATR={atr:.5f} ({atr/0.0001:.1f} Pips)')
        print(f'    Original SL={sl_orig:.5f} | BE-Trigger={be_trig:.5f} | BE-SL={be_sl:.5f} | TP={tp:.5f}')
        print(f'    BE aktiviert: {be_candle}')
        print(f'    Exit: {r["exit_reason"]} @ {exit_t}')

        # Zeige 15min Kerzen um BE-Aktivierung
        if be_candle != 'N/A':
            print(f'    15min-Kerzen um BE-Aktivierung ({be_candle}):')
            # Zeige 1 Stunde vorher, BE-Stunde, 1 Stunde nachher
            for offset_h in [-1, 0, 1]:
                h_ts = be_candle + pd.Timedelta(hours=offset_h)
                for offset_m in [0, 15, 30, 45]:
                    sub_ts = h_ts + pd.Timedelta(minutes=offset_m)
                    if sub_ts in idx_map_15m:
                        si = idx_map_15m[sub_ts]
                        h15 = high_15m[si]
                        l15 = low_15m[si]
                        c15 = close_15m[si]
                        marker = ''
                        if d == 'LONG':
                            if h15 >= be_trig:
                                marker += ' <-- BE-Trigger!'
                            if l15 <= be_sl:
                                marker += ' <-- BE-SL hit!'
                            if l15 <= sl_orig:
                                marker += ' <-- ORIG-SL hit!'
                        else:
                            if l15 <= be_trig:
                                marker += ' <-- BE-Trigger!'
                            if h15 >= be_sl:
                                marker += ' <-- BE-SL hit!'
                            if h15 >= sl_orig:
                                marker += ' <-- ORIG-SL hit!'
                        hour_marker = ' ***' if sub_ts.hour == be_candle.hour and offset_h == 0 else '    '
                        print(f'      {hour_marker} {sub_ts}  H={h15:.5f} L={l15:.5f} C={c15:.5f}{marker}')

    print()
