"""
Test: SL-Optimierung auf allen 28 Paaren mit BE-Regel (1H-Resolution)
=====================================================================
Variiert: SL von 0.25 bis 2.50 ATR in 0.05-Schritten
Fixiert: TP=2.0, Trail=2.0, Risk=2%, BE(Session 06-24, T=0.10, B=0.05)
Ziel: Profit Factor (PF) maximieren.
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

TP_ATR = 2.0
TRAIL_ATR = 2.0
BASE_RISK = 0.02
MAX_DIST = 3.0
PENDING_WINDOW = 7
DD_THRESHOLDS = [(-0.15, 0.75), (-0.25, 0.50), (-0.40, 0.25)]

# BE Settings
BE_TRIGGER_ATR = 0.10
BE_BUFFER_ATR = 0.05
BE_SESSION_START = 6
BE_SESSION_END = 24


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


def backtest_with_sl(prepared, all_dates, date_idx_maps, baseline,
                     c1, c2, volume, trade_start, trade_end, sl_atr, h1_all):
    """Backtest mit konfigurierbarem SL + BE auf 1H-Resolution."""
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

        # --- Offene Trades verwalten ---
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

                        be_allowed = BE_SESSION_START <= hour < BE_SESSION_END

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
                            be_sl_target = trade.entry_price - BE_BUFFER_ATR * trade.atr_at_entry
                            if be_allowed and trade.current_sl < be_sl_target:
                                be_trigger = trade.entry_price + BE_TRIGGER_ATR * trade.atr_at_entry
                                if hh >= be_trigger:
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
                            be_sl_target = trade.entry_price + BE_BUFFER_ATR * trade.atr_at_entry
                            if be_allowed and trade.current_sl > be_sl_target:
                                be_trigger = trade.entry_price - BE_TRIGGER_ATR * trade.atr_at_entry
                                if hl <= be_trigger:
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
                    # Daily fallback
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

        # --- Neue Trades ---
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
    print('Lade Daily Daten...')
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

    # SL Levels: 0.25 bis 2.50 in 0.05-Schritten
    sl_levels = [round(x * 0.05, 2) for x in range(5, 51)]  # 0.25, 0.30, ..., 2.50

    total = len(sl_levels)
    print(f'\n{total} SL-Levels zu testen (0.25 - 2.50 ATR)')
    print(f'Fixiert: TP={TP_ATR} ATR, Trail={TRAIL_ATR} ATR, BE(Session 06-24, T=0.10, B=0.05)')
    print('=' * 120)

    results = []

    for i, sl_val in enumerate(sl_levels):
        print(f'  [{i+1}/{total}] SL={sl_val:.2f} ATR...', end=' ', flush=True)

        t, e, cap = backtest_with_sl(prepared, all_dates, date_idx_maps,
                                      baseline, c1, c2, volume,
                                      '2010-01-01', '2025-12-31', sl_val, h1_all)

        m = calc_metrics(t, e, cap)
        wins = sum(1 for x in t if x.total_pnl_percent > 0)
        losses = sum(1 for x in t if x.total_pnl_percent < 0)
        be_exits = sum(1 for x in t if abs(x.total_pnl_percent) < 1e-10)

        pair_pnl = {}
        for x in t:
            pair_pnl[x.pair] = pair_pnl.get(x.pair, 0) + x.total_pnl_percent * 100
        pos_p = sum(1 for v in pair_pnl.values() if v > 0)

        ratio = m['cagr'] / abs(m['max_drawdown']) if m['max_drawdown'] != 0 else 0

        results.append({
            'sl': sl_val, 'cagr': m['cagr'], 'dd': m['max_drawdown'],
            'pf': m['profit_factor'], 'wins': wins, 'losses': losses, 'be': be_exits,
            'trades': m['total_trades'], 'wr': m['win_rate'],
            'pos_p': pos_p, 'ratio': ratio, 'cap': cap,
        })
        print(f'CAGR={m["cagr"]:+.1f}% DD={m["max_drawdown"]:.1f}% PF={m["profit_factor"]:.2f} '
              f'C/D={ratio:.2f} WR={m["win_rate"]:.1f}%')

    # =====================================================
    # Ergebnis-Tabelle sortiert nach PF
    # =====================================================
    results_pf = sorted(results, key=lambda x: x['pf'], reverse=True)

    print()
    print('=' * 130)
    print('  SL-OPTIMIERUNG: Sortiert nach Profit Factor (PF)')
    print(f'  TP={TP_ATR} ATR, Trail={TRAIL_ATR} ATR, BE(Session 06-24, T=0.10, B=0.05)')
    print('=' * 130)
    print(f'  {"#":>3s} {"SL ATR":>7s} {"R:R":>6s} {"CAGR":>8s} {"MaxDD":>8s} {"PF":>6s} '
          f'{"C/D":>7s} {"W":>5s} {"L":>5s} {"BE":>5s} {"Trades":>6s} {"WR":>5s} '
          f'{"+P":>3s} {"Endkapital":>16s}')
    print(f'  {"---":>3s} {"-"*7} {"-"*6} {"-"*8} {"-"*8} {"-"*6} '
          f'{"-"*7} {"-"*5} {"-"*5} {"-"*5} {"-"*6} {"-"*5} '
          f'{"-"*3} {"-"*16}')

    for rank, r in enumerate(results_pf, 1):
        rr = TP_ATR / r['sl'] if r['sl'] > 0 else 0
        marker = ''
        if r['sl'] == 1.50:
            marker = ' <-- AKTUELL'
        elif r['sl'] == 0.65:
            marker = ' <-- AUDCAD'
        elif rank == 1:
            marker = ' <-- BEST PF'
        print(f'  {rank:>3d} {r["sl"]:>6.2f} {rr:>5.1f}x {r["cagr"]:>+7.1f}% {r["dd"]:>7.1f}% '
              f'{r["pf"]:>5.2f} {r["ratio"]:>6.2f} '
              f'{r["wins"]:>5d} {r["losses"]:>5d} {r["be"]:>5d} {r["trades"]:>6d} {r["wr"]:>4.1f}% '
              f'{r["pos_p"]:>3d} {r["cap"]:>16,.0f}{marker}')

    # =====================================================
    # Auch sortiert nach C/D
    # =====================================================
    results_cd = sorted(results, key=lambda x: x['ratio'], reverse=True)

    print()
    print('=' * 130)
    print('  SL-OPTIMIERUNG: Sortiert nach CAGR/DD (C/D)')
    print('=' * 130)
    print(f'  {"#":>3s} {"SL ATR":>7s} {"R:R":>6s} {"CAGR":>8s} {"MaxDD":>8s} {"PF":>6s} '
          f'{"C/D":>7s} {"W":>5s} {"L":>5s} {"BE":>5s} {"Trades":>6s} {"WR":>5s} '
          f'{"+P":>3s} {"Endkapital":>16s}')
    print(f'  {"---":>3s} {"-"*7} {"-"*6} {"-"*8} {"-"*8} {"-"*6} '
          f'{"-"*7} {"-"*5} {"-"*5} {"-"*5} {"-"*6} {"-"*5} '
          f'{"-"*3} {"-"*16}')

    for rank, r in enumerate(results_cd, 1):
        rr = TP_ATR / r['sl'] if r['sl'] > 0 else 0
        marker = ''
        if r['sl'] == 1.50:
            marker = ' <-- AKTUELL'
        elif r['sl'] == 0.65:
            marker = ' <-- AUDCAD'
        elif rank == 1:
            marker = ' <-- BEST C/D'
        print(f'  {rank:>3d} {r["sl"]:>6.2f} {rr:>5.1f}x {r["cagr"]:>+7.1f}% {r["dd"]:>7.1f}% '
              f'{r["pf"]:>5.2f} {r["ratio"]:>6.2f} '
              f'{r["wins"]:>5d} {r["losses"]:>5d} {r["be"]:>5d} {r["trades"]:>6d} {r["wr"]:>4.1f}% '
              f'{r["pos_p"]:>3d} {r["cap"]:>16,.0f}{marker}')

    # =====================================================
    # Sweet-Spot Bereich (Top 10 nach PF)
    # =====================================================
    print()
    print('=' * 80)
    print('  TOP 10 nach PF - Sweet Spot')
    print('=' * 80)
    for rank, r in enumerate(results_pf[:10], 1):
        rr = TP_ATR / r['sl'] if r['sl'] > 0 else 0
        print(f'  {rank:>2d}. SL={r["sl"]:.2f} ATR (R:R={rr:.1f}x) '
              f'PF={r["pf"]:.2f} CAGR={r["cagr"]:+.1f}% DD={r["dd"]:.1f}% C/D={r["ratio"]:.2f}')

    print()
