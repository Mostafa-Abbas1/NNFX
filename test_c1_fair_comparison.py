"""
FAIRER C1-Vergleich mit ALLEN aktuellen optimierten Parametern
=============================================================
Testet ALLE verfuegbaren C1-Indikatoren unter identischen Bedingungen:
SL=0.75, TP=2.0, Pending=7d, BE(T=0.10, B=0.05, 06-24), DD-Throttle, 24 Paare, 1H-Resolution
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


def backtest_with_c1(prepared_base, all_dates, date_idx_maps, baseline,
                     c1, c2, volume, h1_all,
                     trade_start='2010-01-01', trade_end='2025-12-31'):
    """Backtest mit konfigurierbarem C1, alle anderen Parameter fix."""
    capital = config.INITIAL_CAPITAL
    peak_equity = capital
    ts = pd.Timestamp(trade_start)
    te = pd.Timestamp(trade_end)
    trades = []
    eq = []
    open_t = {}
    pending = {}

    # C1 needs its own calculate pass - prepare data per pair
    prepared = {}
    for pair in ALL_PAIRS:
        if pair not in prepared_base:
            continue
        df = prepared_base[pair].copy()
        df = c1.calculate(df)
        prepared[pair] = df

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

                        if BE_START <= BE_END:
                            be_allowed = BE_START <= hour < BE_END
                        else:
                            be_allowed = hour >= BE_START or hour < BE_END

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
    c2 = CONFIRMATIONS['stochastic'](k_period=14, d_period=3, smooth=5)
    volume = VOLUME_INDICATORS['wae']()

    # Prepare base data (baseline, c2, volume, atr) - C1 wird pro Test berechnet
    prepared_base = {}
    date_idx_maps = {}
    for pair in ALL_PAIRS:
        if pair not in all_data:
            continue
        df = all_data[pair].copy()
        df['atr'] = calculate_atr(df, config.ATR_PERIOD)
        df = baseline.calculate(df)
        df = c2.calculate(df)
        df = volume.calculate(df)
        prepared_base[pair] = df
        date_idx_maps[pair] = {d: i for i, d in enumerate(df.index)}

    all_dates = sorted(set().union(*[set(df.index.tolist()) for df in prepared_base.values()]))

    print('Lade 1H Daten...')
    h1_all = load_1h_with_hours('data/1HCSV')
    print(f'{len(h1_all)} Paare mit 1H Daten geladen')

    # =====================================================
    # Teste alle C1-Indikatoren
    # =====================================================
    c1_configs = [
        ('CCI(20)', CONFIRMATIONS['cci'](period=20)),
        ('CCI(14)', CONFIRMATIONS['cci'](period=14)),
        ('MACD(12,26,9)', CONFIRMATIONS['macd'](fast=12, slow=26, signal=9)),
        ('RSI(14)', CONFIRMATIONS['rsi'](period=14)),
        ('Stochastic(14,3,5)', CONFIRMATIONS['stochastic'](k_period=14, d_period=3, smooth=5)),
        ('ADX(14)', CONFIRMATIONS['adx'](period=14, threshold=25)),
        ('AO(5,34)', CONFIRMATIONS['ao'](fast=5, slow=34)),
        ('Fisher(10)', CONFIRMATIONS['fisher'](period=10)),
    ]

    print(f'\n{"="*120}')
    print(f'  FAIRER C1-VERGLEICH (aktuelle Parameter: SL=0.75, Pending=7d, BE, DD-Throttle, 24 Paare, 1H)')
    print(f'{"="*120}')

    results = []

    for i, (label, c1) in enumerate(c1_configs):
        print(f'  [{i+1}/{len(c1_configs)}] {label}...', end=' ', flush=True)

        t, e, cap = backtest_with_c1(prepared_base, all_dates, date_idx_maps,
                                      baseline, c1, c2, volume, h1_all)
        m = calc_metrics(t, e, cap)
        ratio = m['cagr'] / abs(m['max_drawdown']) if m['max_drawdown'] != 0 else 0

        results.append({
            'label': label, 'cagr': m['cagr'], 'dd': m['max_drawdown'],
            'pf': m['profit_factor'], 'ratio': ratio,
            'trades': m['total_trades'], 'wr': m['win_rate'],
        })
        print(f'CAGR={m["cagr"]:+.1f}% DD={m["max_drawdown"]:.1f}% PF={m["profit_factor"]:.2f} '
              f'C/D={ratio:.2f} Trades={m["total_trades"]} WR={m["win_rate"]:.1f}%')

    # Sortiert nach PF
    results_sorted = sorted(results, key=lambda x: x['pf'], reverse=True)

    print(f'\n{"="*120}')
    print(f'  RANKING nach PF')
    print(f'{"="*120}')
    print(f'  {"#":>3s} {"C1 Indikator":>25s} {"CAGR":>8s} {"MaxDD":>8s} {"PF":>6s} '
          f'{"C/D":>7s} {"Trades":>7s} {"WR":>6s}')
    print(f'  {"---":>3s} {"-"*25} {"-"*8} {"-"*8} {"-"*6} {"-"*7} {"-"*7} {"-"*6}')

    for rank, r in enumerate(results_sorted, 1):
        marker = ' <-- AKTUELL' if r['label'] == 'CCI(20)' else (' <-- BEST' if rank == 1 else '')
        print(f'  {rank:>3d} {r["label"]:>25s} {r["cagr"]:>+7.1f}% {r["dd"]:>7.1f}% '
              f'{r["pf"]:>5.2f} {r["ratio"]:>6.2f} {r["trades"]:>7d} {r["wr"]:>5.1f}%{marker}')

    # =====================================================
    # Jetzt auch C2-Vergleich: Stochastic vs Alternativen
    # =====================================================
    print(f'\n\n{"="*120}')
    print(f'  FAIRER C2-VERGLEICH (C1=CCI(20) fixiert)')
    print(f'{"="*120}')

    c1_fixed = CONFIRMATIONS['cci'](period=20)

    c2_configs = [
        ('Stochastic(14,3,5)', CONFIRMATIONS['stochastic'](k_period=14, d_period=3, smooth=5)),
        ('Stochastic(14,3,3)', CONFIRMATIONS['stochastic'](k_period=14, d_period=3, smooth=3)),
        ('MACD(12,26,9)', CONFIRMATIONS['macd'](fast=12, slow=26, signal=9)),
        ('RSI(14)', CONFIRMATIONS['rsi'](period=14)),
        ('CCI(20)', CONFIRMATIONS['cci'](period=20)),
        ('ADX(14)', CONFIRMATIONS['adx'](period=14, threshold=25)),
        ('AO(5,34)', CONFIRMATIONS['ao'](fast=5, slow=34)),
        ('Fisher(10)', CONFIRMATIONS['fisher'](period=10)),
    ]

    # Re-prepare base data with C1 fixed
    prepared_c2_base = {}
    for pair in ALL_PAIRS:
        if pair not in all_data:
            continue
        df = all_data[pair].copy()
        df['atr'] = calculate_atr(df, config.ATR_PERIOD)
        df = baseline.calculate(df)
        df = c1_fixed.calculate(df)
        df = volume.calculate(df)
        prepared_c2_base[pair] = df

    results_c2 = []

    for i, (label, c2_test) in enumerate(c2_configs):
        print(f'  [{i+1}/{len(c2_configs)}] C2={label}...', end=' ', flush=True)

        # For C2 test, we need to swap C1 and C2 in the function
        # But our function takes c1 as parameter and c2 is from prepared_base
        # Let's do it differently: prepare data with c1_fixed, then use c2_test as c1 param
        # Actually, let's just inline it properly

        # Prepare: base has baseline+c1_fixed+volume. We need to add c2_test.
        prepared_c2 = {}
        for pair in ALL_PAIRS:
            if pair not in prepared_c2_base:
                continue
            df = prepared_c2_base[pair].copy()
            df = c2_test.calculate(df)
            prepared_c2[pair] = df

        # Now backtest with c1_fixed as c1 and c2_test as c2
        # We need a version that doesn't recalculate c1
        capital = config.INITIAL_CAPITAL
        peak_equity = capital
        ts = pd.Timestamp('2010-01-01')
        te = pd.Timestamp('2025-12-31')
        trades_list = []
        eq_list = []
        open_t = {}
        pending_dict = {}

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
                df = prepared_c2[pair]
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

                        for ci_idx in range(n_candles):
                            hh = h_highs[ci_idx]
                            hl = h_lows[ci_idx]
                            hour = h_hours[ci_idx]
                            be_allowed = BE_START <= hour < BE_END

                            if trade.direction == Signal.LONG:
                                if hl <= trade.current_sl:
                                    _close_trade(trade, date, trade.current_sl, 'stop_loss', trade.risk_used)
                                    capital += capital * trade.total_pnl_percent
                                    trades_list.append(trade)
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
                                    trades_list.append(trade)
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
                                            trades_list.append(trade)
                                            del open_t[pair]
                                            break
                                        ns = hc2 - cur_atr * TRAIL_ATR
                                        if ns > trade.current_sl:
                                            trade.current_sl = ns
                                    else:
                                        if hh2 >= trade.current_sl:
                                            _close_remaining(trade, date, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
                                            capital += capital * trade.total_pnl_percent
                                            trades_list.append(trade)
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
                                trades_list.append(trade)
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
                        else:
                            if high >= trade.current_sl:
                                _close_trade(trade, date, trade.current_sl, 'stop_loss', trade.risk_used)
                                capital += capital * trade.total_pnl_percent
                                trades_list.append(trade)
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

                elif trade.state == TradeState.PARTIAL:
                    if h1 is not None:
                        h_highs, h_lows, h_closes = h1[0], h1[1], h1[2]
                        for ci_idx in range(len(h_highs)):
                            hh = h_highs[ci_idx]
                            hl = h_lows[ci_idx]
                            hc = h_closes[ci_idx]
                            if trade.direction == Signal.LONG:
                                if hl <= trade.current_sl:
                                    _close_remaining(trade, date, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
                                    capital += capital * trade.total_pnl_percent
                                    trades_list.append(trade)
                                    del open_t[pair]
                                    break
                                ns = hc - cur_atr * TRAIL_ATR
                                if ns > trade.current_sl:
                                    trade.current_sl = ns
                            else:
                                if hh >= trade.current_sl:
                                    _close_remaining(trade, date, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
                                    capital += capital * trade.total_pnl_percent
                                    trades_list.append(trade)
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
                                trades_list.append(trade)
                                del open_t[pair]
                                continue
                            ns = close_price - cur_atr * TRAIL_ATR
                            if ns > trade.current_sl:
                                trade.current_sl = ns
                        else:
                            if high >= trade.current_sl:
                                _close_remaining(trade, date, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
                                capital += capital * trade.total_pnl_percent
                                trades_list.append(trade)
                                del open_t[pair]
                                continue
                            ns = close_price + cur_atr * TRAIL_ATR
                            if ns < trade.current_sl:
                                trade.current_sl = ns

            if capital > peak_equity:
                peak_equity = capital

            for pair in ACTIVE_PAIRS:
                if pair not in prepared_c2:
                    continue
                if pair in open_t:
                    continue
                dim = date_idx_maps[pair]
                if date not in dim:
                    continue
                idx = dim[date]
                if idx < 70:
                    continue
                df = prepared_c2[pair]
                if date.dayofweek == 4:
                    continue

                bs = baseline.get_signal(df, idx)
                if bs != Signal.NEUTRAL:
                    pending_dict[pair] = (bs, PENDING_WINDOW)
                if pair not in pending_dict:
                    continue
                p_dir, p_days = pending_dict[pair]
                if p_days <= 0:
                    del pending_dict[pair]
                    continue
                cp = df['close'].iat[idx]
                bv = baseline.get_baseline_value(df, idx)
                if bv != bv:
                    continue
                if p_dir == Signal.LONG and cp <= bv:
                    del pending_dict[pair]
                    continue
                if p_dir == Signal.SHORT and cp >= bv:
                    del pending_dict[pair]
                    continue
                if c1_fixed.get_signal(df, idx) != p_dir:
                    pending_dict[pair] = (p_dir, p_days - 1)
                    continue
                if c2_test.get_signal(df, idx) != p_dir:
                    pending_dict[pair] = (p_dir, p_days - 1)
                    continue
                if not volume.has_volume(df, idx):
                    pending_dict[pair] = (p_dir, p_days - 1)
                    continue
                atr = df['atr'].iat[idx]
                if atr != atr or atr <= 0:
                    continue
                if abs(cp - bv) / atr > MAX_DIST:
                    pending_dict[pair] = (p_dir, p_days - 1)
                    continue

                current_risk = get_risk()
                sl = cp - atr * SL_ATR if p_dir == Signal.LONG else cp + atr * SL_ATR
                trade = Trade(pair=pair, entry_date=date, entry_price=cp,
                              direction=p_dir, initial_sl=sl, atr_at_entry=atr)
                trade.risk_used = current_risk
                open_t[pair] = trade
                del pending_dict[pair]

            expired = []
            for pair in pending_dict:
                if pair in open_t:
                    expired.append(pair)
                    continue
                p_dir, p_days = pending_dict[pair]
                pending_dict[pair] = (p_dir, p_days - 1)
                if p_days - 1 <= 0:
                    expired.append(pair)
            for pair in expired:
                del pending_dict[pair]

            eq_list.append({'date': date, 'equity': capital})

        for pair, trade in open_t.items():
            df = prepared_c2[pair]
            fp = df['close'].iloc[-1]
            fd = df.index[-1]
            if trade.state == TradeState.OPEN:
                _close_trade(trade, fd, fp, 'end_of_data', trade.risk_used)
            else:
                _close_remaining(trade, fd, fp, 'end_of_data', trade.risk_used, 1.0)
            capital += capital * trade.total_pnl_percent
            trades_list.append(trade)

        m = calc_metrics(trades_list, eq_list, capital)
        ratio = m['cagr'] / abs(m['max_drawdown']) if m['max_drawdown'] != 0 else 0

        results_c2.append({
            'label': label, 'cagr': m['cagr'], 'dd': m['max_drawdown'],
            'pf': m['profit_factor'], 'ratio': ratio,
            'trades': m['total_trades'], 'wr': m['win_rate'],
        })
        print(f'  CAGR={m["cagr"]:+.1f}% DD={m["max_drawdown"]:.1f}% PF={m["profit_factor"]:.2f} '
              f'C/D={ratio:.2f} Trades={m["total_trades"]} WR={m["win_rate"]:.1f}%')

    results_c2_sorted = sorted(results_c2, key=lambda x: x['pf'], reverse=True)

    print(f'\n{"="*120}')
    print(f'  C2 RANKING nach PF (C1=CCI(20) fixiert)')
    print(f'{"="*120}')
    print(f'  {"#":>3s} {"C2 Indikator":>25s} {"CAGR":>8s} {"MaxDD":>8s} {"PF":>6s} '
          f'{"C/D":>7s} {"Trades":>7s} {"WR":>6s}')
    print(f'  {"---":>3s} {"-"*25} {"-"*8} {"-"*8} {"-"*6} {"-"*7} {"-"*7} {"-"*6}')

    for rank, r in enumerate(results_c2_sorted, 1):
        marker = ' <-- AKTUELL' if r['label'] == 'Stochastic(14,3,5)' else (' <-- BEST' if rank == 1 else '')
        print(f'  {rank:>3d} {r["label"]:>25s} {r["cagr"]:>+7.1f}% {r["dd"]:>7.1f}% '
              f'{r["pf"]:>5.2f} {r["ratio"]:>6.2f} {r["trades"]:>7d} {r["wr"]:>5.1f}%{marker}')

    print(f'\n{"="*120}')
    print(f'  FAZIT')
    print(f'{"="*120}')
