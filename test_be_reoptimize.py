"""
Test: BE-Parameter Re-Optimierung mit SL=0.75 auf 24 Paaren (1H-Resolution)
============================================================================
Variiert: BE Trigger (0.05-0.50 ATR) x Buffer (0.00-0.15 ATR) x Session Start (4-8) x Session End (20-24)
Fixiert: SL=0.75, TP=2.0, Risk=2%, Pending=7d, 24 Paare.

Phase 1: Trigger x Buffer (Session 06-24 fixiert)
Phase 2: Session Start x End (beste Trigger/Buffer aus Phase 1)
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


def backtest_be(prepared, all_dates, date_idx_maps, baseline,
                c1, c2, volume, trade_start, trade_end,
                be_trigger, be_buffer, be_start, be_end, h1_all):
    """Backtest mit konfigurierbaren BE-Parametern."""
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

                        if be_start <= be_end:
                            be_allowed = be_start <= hour < be_end
                        else:
                            be_allowed = hour >= be_start or hour < be_end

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
                            be_sl_target = trade.entry_price - be_buffer * trade.atr_at_entry
                            if be_allowed and trade.current_sl < be_sl_target:
                                be_trig_price = trade.entry_price + be_trigger * trade.atr_at_entry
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
                            be_sl_target = trade.entry_price + be_buffer * trade.atr_at_entry
                            if be_allowed and trade.current_sl > be_sl_target:
                                be_trig_price = trade.entry_price - be_trigger * trade.atr_at_entry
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
    # Referenz: KEIN BE
    # =====================================================
    print('\nReferenz: KEIN BE...')
    # Trick: BE mit Trigger=999 wird nie getriggert
    t, e, cap = backtest_be(prepared, all_dates, date_idx_maps,
                             baseline, c1, c2, volume,
                             '2010-01-01', '2025-12-31',
                             999.0, 0.0, 0, 24, h1_all)
    m = calc_metrics(t, e, cap)
    ratio = m['cagr'] / abs(m['max_drawdown']) if m['max_drawdown'] != 0 else 0
    print(f'  KEIN BE: CAGR={m["cagr"]:+.1f}% DD={m["max_drawdown"]:.1f}% PF={m["profit_factor"]:.2f} C/D={ratio:.2f}')
    ref_no_be = {'cagr': m['cagr'], 'dd': m['max_drawdown'], 'pf': m['profit_factor'], 'ratio': ratio}

    # =====================================================
    # Phase 1: Trigger x Buffer (Session 06-24 fixiert)
    # =====================================================
    triggers = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
    buffers = [0.00, 0.03, 0.05, 0.07, 0.10, 0.15]

    configs = []
    for trig in triggers:
        for buf in buffers:
            configs.append((trig, buf))

    total = len(configs)
    print(f'\nPhase 1: {total} Trigger x Buffer Configs (Session 06-24 fixiert)')
    print('=' * 120)

    results_p1 = []

    for i, (trig, buf) in enumerate(configs):
        print(f'  [{i+1}/{total}] T={trig:.2f} B={buf:.2f}...', end=' ', flush=True)

        t, e, cap = backtest_be(prepared, all_dates, date_idx_maps,
                                 baseline, c1, c2, volume,
                                 '2010-01-01', '2025-12-31',
                                 trig, buf, 6, 24, h1_all)

        m = calc_metrics(t, e, cap)
        ratio = m['cagr'] / abs(m['max_drawdown']) if m['max_drawdown'] != 0 else 0

        results_p1.append({
            'trig': trig, 'buf': buf,
            'cagr': m['cagr'], 'dd': m['max_drawdown'],
            'pf': m['profit_factor'], 'ratio': ratio,
            'trades': m['total_trades'], 'wr': m['win_rate'], 'cap': cap,
        })
        print(f'CAGR={m["cagr"]:+.1f}% DD={m["max_drawdown"]:.1f}% PF={m["profit_factor"]:.2f} C/D={ratio:.2f}')

    # Top 15 nach PF
    results_p1_sorted = sorted(results_p1, key=lambda x: x['pf'], reverse=True)

    print()
    print('=' * 120)
    print('  Phase 1: TOP 15 nach PF (Session 06-24 fixiert)')
    print('=' * 120)
    print(f'  {"#":>3s} {"Trigger":>8s} {"Buffer":>7s} {"CAGR":>8s} {"MaxDD":>8s} {"PF":>6s} '
          f'{"C/D":>7s} {"Trades":>6s} {"WR":>5s}')
    print(f'  {"---":>3s} {"-"*8} {"-"*7} {"-"*8} {"-"*8} {"-"*6} '
          f'{"-"*7} {"-"*6} {"-"*5}')

    for rank, r in enumerate(results_p1_sorted[:15], 1):
        marker = ''
        if r['trig'] == 0.10 and r['buf'] == 0.05:
            marker = ' <-- AKTUELL'
        elif rank == 1:
            marker = ' <-- BEST'
        print(f'  {rank:>3d} {r["trig"]:>7.2f} {r["buf"]:>6.2f} {r["cagr"]:>+7.1f}% {r["dd"]:>7.1f}% '
              f'{r["pf"]:>5.2f} {r["ratio"]:>6.2f} {r["trades"]:>6d} {r["wr"]:>4.1f}%{marker}')

    # Heatmap: PF nach Trigger x Buffer
    print()
    print('=' * 120)
    print('  HEATMAP: PF nach Trigger x Buffer')
    print('=' * 120)
    header = f'  {"Trigger":>8s}'
    for buf in buffers:
        header += f'  B={buf:.2f}'
    print(header)
    print('  ' + '-' * (8 + 8 * len(buffers)))
    for trig in triggers:
        row = f'  {trig:>8.2f}'
        for buf in buffers:
            match = [r for r in results_p1 if r['trig'] == trig and r['buf'] == buf]
            if match:
                row += f'  {match[0]["pf"]:>6.2f}'
            else:
                row += '       -'
        print(row)

    # Heatmap: C/D nach Trigger x Buffer
    print()
    print('  HEATMAP: C/D nach Trigger x Buffer')
    print('  ' + '-' * (8 + 8 * len(buffers)))
    header = f'  {"Trigger":>8s}'
    for buf in buffers:
        header += f'  B={buf:.2f}'
    print(header)
    print('  ' + '-' * (8 + 8 * len(buffers)))
    for trig in triggers:
        row = f'  {trig:>8.2f}'
        for buf in buffers:
            match = [r for r in results_p1 if r['trig'] == trig and r['buf'] == buf]
            if match:
                row += f'  {match[0]["ratio"]:>6.2f}'
            else:
                row += '       -'
        print(row)

    # =====================================================
    # Phase 2: Session Start x End (beste Trigger/Buffer)
    # =====================================================
    best = results_p1_sorted[0]
    best_trig = best['trig']
    best_buf = best['buf']

    starts = [0, 2, 4, 5, 6, 7, 8, 10]
    ends = [18, 20, 22, 23, 24]

    session_configs = []
    for s in starts:
        for e in ends:
            if e > s:
                session_configs.append((s, e))

    total2 = len(session_configs)
    print(f'\nPhase 2: {total2} Session Configs (T={best_trig:.2f}, B={best_buf:.2f})')
    print('=' * 120)

    results_p2 = []

    for i, (s, e) in enumerate(session_configs):
        print(f'  [{i+1}/{total2}] Session {s:02d}-{e:02d}...', end=' ', flush=True)

        t, eq_data, cap = backtest_be(prepared, all_dates, date_idx_maps,
                                       baseline, c1, c2, volume,
                                       '2010-01-01', '2025-12-31',
                                       best_trig, best_buf, s, e, h1_all)

        m = calc_metrics(t, eq_data, cap)
        ratio = m['cagr'] / abs(m['max_drawdown']) if m['max_drawdown'] != 0 else 0

        results_p2.append({
            'start': s, 'end': e,
            'cagr': m['cagr'], 'dd': m['max_drawdown'],
            'pf': m['profit_factor'], 'ratio': ratio,
            'trades': m['total_trades'], 'cap': cap,
        })
        print(f'CAGR={m["cagr"]:+.1f}% DD={m["max_drawdown"]:.1f}% PF={m["profit_factor"]:.2f} C/D={ratio:.2f}')

    results_p2_sorted = sorted(results_p2, key=lambda x: x['pf'], reverse=True)

    print()
    print('=' * 120)
    print(f'  Phase 2: TOP 10 nach PF (T={best_trig:.2f}, B={best_buf:.2f})')
    print('=' * 120)
    print(f'  {"#":>3s} {"Session":>10s} {"CAGR":>8s} {"MaxDD":>8s} {"PF":>6s} {"C/D":>7s} {"Trades":>6s}')
    print(f'  {"---":>3s} {"-"*10} {"-"*8} {"-"*8} {"-"*6} {"-"*7} {"-"*6}')

    for rank, r in enumerate(results_p2_sorted[:10], 1):
        marker = ''
        if r['start'] == 6 and r['end'] == 24:
            marker = ' <-- AKTUELL'
        elif rank == 1:
            marker = ' <-- BEST'
        session_label = f'{r["start"]:02d}-{r["end"]:02d} UTC'
        print(f'  {rank:>3d} {session_label:>10s} {r["cagr"]:>+7.1f}% {r["dd"]:>7.1f}% '
              f'{r["pf"]:>5.2f} {r["ratio"]:>6.2f} {r["trades"]:>6d}{marker}')

    # =====================================================
    # Finale Zusammenfassung
    # =====================================================
    best_p2 = results_p2_sorted[0]
    print()
    print('=' * 120)
    print('  ZUSAMMENFASSUNG')
    print('=' * 120)
    print(f'  Referenz KEIN BE:   CAGR={ref_no_be["cagr"]:+.1f}% DD={ref_no_be["dd"]:.1f}% '
          f'PF={ref_no_be["pf"]:.2f} C/D={ref_no_be["ratio"]:.2f}')
    aktuell = [r for r in results_p1 if r['trig'] == 0.10 and r['buf'] == 0.05]
    if aktuell:
        a = aktuell[0]
        print(f'  Aktuell (T=0.10 B=0.05 06-24): CAGR={a["cagr"]:+.1f}% DD={a["dd"]:.1f}% '
              f'PF={a["pf"]:.2f} C/D={a["ratio"]:.2f}')
    print(f'  Best Phase 1 (T={best_trig:.2f} B={best_buf:.2f} 06-24): '
          f'CAGR={best["cagr"]:+.1f}% DD={best["dd"]:.1f}% PF={best["pf"]:.2f} C/D={best["ratio"]:.2f}')
    print(f'  Best Phase 2 (T={best_trig:.2f} B={best_buf:.2f} {best_p2["start"]:02d}-{best_p2["end"]:02d}): '
          f'CAGR={best_p2["cagr"]:+.1f}% DD={best_p2["dd"]:.1f}% PF={best_p2["pf"]:.2f} C/D={best_p2["ratio"]:.2f}')
    print()
