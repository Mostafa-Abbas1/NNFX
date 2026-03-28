"""
Max offene Trades MIT News-Filter testen
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from data.loader import load_all_pairs
from indicators.base import Signal, calculate_atr
from indicators.baselines import BASELINES
from indicators.confirmations import CONFIRMATIONS
from indicators.volume import VOLUME_INDICATORS
from test_rsi_confirmation import calc_metrics
from test_baseline_fair_comparison import load_1h_with_hours, ALL_PAIRS, ACTIVE_PAIRS
from test_news_filter import load_news_calendar, build_blocked_dates, backtest_news_filter, is_blocked
from current_strategy_summary import Trade, TradeState, _close_trade, _close_remaining
import config
import pandas as pd


def backtest_max_news(prepared, date_idx_maps, all_dates_global, h1_all, blocked_dates, max_open):
    """Backtest mit News-Filter UND Max-Trades Limit."""
    capital = config.INITIAL_CAPITAL
    ts, te = pd.Timestamp('2010-01-01'), pd.Timestamp('2025-12-31')
    trades, eq, open_t, pending = [], [], {}, {}
    risk, max_dist, pending_window = 0.02, 3.0, 7
    skipped, max_sim = 0, 0
    BE_T, BE_B, BE_S, BE_E = 0.10, 0.05, 6, 24
    volume_ind = VOLUME_INDICATORS['wae']()

    for date in all_dates_global:
        if date < ts or date > te:
            continue

        for pair in list(open_t.keys()):
            dim = date_idx_maps.get(pair, {})
            if date not in dim:
                continue
            idx = dim[date]
            df = prepared[pair]
            trade = open_t[pair]
            cur_atr = df['atr'].iat[idx]
            if cur_atr != cur_atr:
                cur_atr = trade.atr_at_entry
            h1 = h1_all.get(pair, {}).get(date)

            if trade.state == TradeState.OPEN:
                if h1 is not None:
                    h_highs, h_lows, h_closes, h_hours = h1
                    tc = False
                    bp = False
                    for ci in range(len(h_highs)):
                        hh, hl, hour = h_highs[ci], h_lows[ci], h_hours[ci]
                        be_ok = BE_S <= hour < BE_E
                        if trade.direction == Signal.LONG:
                            if hl <= trade.current_sl:
                                _close_trade(trade, date, trade.current_sl, 'stop_loss', risk)
                                capital += capital * trade.total_pnl_percent
                                trades.append(trade)
                                del open_t[pair]
                                tc = True
                                break
                            tp = trade.entry_price + trade.atr_at_entry * 2.0
                            if hh >= tp:
                                sl_d = abs(trade.entry_price - trade.initial_sl)
                                r = (tp - trade.entry_price) / sl_d if sl_d > 0 else 0
                                trade.partial_pnl_percent = risk * r
                                trade.current_sl = trade.entry_price
                                trade.state = TradeState.PARTIAL
                                trade.tp_date = date
                                trade.tp_price = tp
                                bp = True
                                break
                            be_t = trade.entry_price - BE_B * trade.atr_at_entry
                            if be_ok and trade.current_sl < be_t:
                                if hh >= trade.entry_price + BE_T * trade.atr_at_entry:
                                    trade.current_sl = be_t
                        else:
                            if hh >= trade.current_sl:
                                _close_trade(trade, date, trade.current_sl, 'stop_loss', risk)
                                capital += capital * trade.total_pnl_percent
                                trades.append(trade)
                                del open_t[pair]
                                tc = True
                                break
                            tp = trade.entry_price - trade.atr_at_entry * 2.0
                            if hl <= tp:
                                sl_d = abs(trade.entry_price - trade.initial_sl)
                                r = (trade.entry_price - tp) / sl_d if sl_d > 0 else 0
                                trade.partial_pnl_percent = risk * r
                                trade.current_sl = trade.entry_price
                                trade.state = TradeState.PARTIAL
                                trade.tp_date = date
                                trade.tp_price = tp
                                bp = True
                                break
                            be_t = trade.entry_price + BE_B * trade.atr_at_entry
                            if be_ok and trade.current_sl > be_t:
                                if hl <= trade.entry_price - BE_T * trade.atr_at_entry:
                                    trade.current_sl = be_t
                    if tc:
                        continue
                    if bp and pair in open_t:
                        tp_val = trade.entry_price + trade.atr_at_entry * 2.0 if trade.direction == Signal.LONG else trade.entry_price - trade.atr_at_entry * 2.0
                        tp_ci = -1
                        for ci2 in range(len(h_highs)):
                            if trade.direction == Signal.LONG and h_highs[ci2] >= tp_val:
                                tp_ci = ci2
                                break
                            elif trade.direction == Signal.SHORT and h_lows[ci2] <= tp_val:
                                tp_ci = ci2
                                break
                        if tp_ci >= 0:
                            for ci2 in range(tp_ci + 1, len(h_highs)):
                                if trade.direction == Signal.LONG:
                                    if h_lows[ci2] <= trade.current_sl:
                                        _close_remaining(trade, date, trade.current_sl, 'trailing_stop', risk, 1.0)
                                        capital += capital * trade.total_pnl_percent
                                        trades.append(trade)
                                        del open_t[pair]
                                        break
                                    ns = h_closes[ci2] - cur_atr * 2.0
                                    if ns > trade.current_sl:
                                        trade.current_sl = ns
                                else:
                                    if h_highs[ci2] >= trade.current_sl:
                                        _close_remaining(trade, date, trade.current_sl, 'trailing_stop', risk, 1.0)
                                        capital += capital * trade.total_pnl_percent
                                        trades.append(trade)
                                        del open_t[pair]
                                        break
                                    ns = h_closes[ci2] + cur_atr * 2.0
                                    if ns < trade.current_sl:
                                        trade.current_sl = ns
                else:
                    high, low = df['high'].iat[idx], df['low'].iat[idx]
                    close_price = df['close'].iat[idx]
                    if trade.direction == Signal.LONG:
                        if low <= trade.current_sl:
                            _close_trade(trade, date, trade.current_sl, 'stop_loss', risk)
                            capital += capital * trade.total_pnl_percent
                            trades.append(trade)
                            del open_t[pair]
                            continue
                        tp = trade.entry_price + trade.atr_at_entry * 2.0
                        if high >= tp:
                            sl_d = abs(trade.entry_price - trade.initial_sl)
                            r = (tp - trade.entry_price) / sl_d if sl_d > 0 else 0
                            trade.partial_pnl_percent = risk * r
                            trade.current_sl = trade.entry_price
                            trade.state = TradeState.PARTIAL
                            trade.tp_date = date
                            trade.tp_price = tp
                    else:
                        if high >= trade.current_sl:
                            _close_trade(trade, date, trade.current_sl, 'stop_loss', risk)
                            capital += capital * trade.total_pnl_percent
                            trades.append(trade)
                            del open_t[pair]
                            continue
                        tp = trade.entry_price - trade.atr_at_entry * 2.0
                        if low <= tp:
                            sl_d = abs(trade.entry_price - trade.initial_sl)
                            r = (trade.entry_price - tp) / sl_d if sl_d > 0 else 0
                            trade.partial_pnl_percent = risk * r
                            trade.current_sl = trade.entry_price
                            trade.state = TradeState.PARTIAL
                            trade.tp_date = date
                            trade.tp_price = tp

            elif trade.state == TradeState.PARTIAL:
                if h1 is not None:
                    for ci in range(len(h1[0])):
                        hh, hl, hc = h1[0][ci], h1[1][ci], h1[2][ci]
                        if trade.direction == Signal.LONG:
                            if hl <= trade.current_sl:
                                _close_remaining(trade, date, trade.current_sl, 'trailing_stop', risk, 1.0)
                                capital += capital * trade.total_pnl_percent
                                trades.append(trade)
                                del open_t[pair]
                                break
                            ns = hc - cur_atr * 2.0
                            if ns > trade.current_sl:
                                trade.current_sl = ns
                        else:
                            if hh >= trade.current_sl:
                                _close_remaining(trade, date, trade.current_sl, 'trailing_stop', risk, 1.0)
                                capital += capital * trade.total_pnl_percent
                                trades.append(trade)
                                del open_t[pair]
                                break
                            ns = hc + cur_atr * 2.0
                            if ns < trade.current_sl:
                                trade.current_sl = ns
                else:
                    high, low = df['high'].iat[idx], df['low'].iat[idx]
                    close_price = df['close'].iat[idx]
                    if trade.direction == Signal.LONG:
                        if low <= trade.current_sl:
                            _close_remaining(trade, date, trade.current_sl, 'trailing_stop', risk, 1.0)
                            capital += capital * trade.total_pnl_percent
                            trades.append(trade)
                            del open_t[pair]
                            continue
                        ns = close_price - cur_atr * 2.0
                        if ns > trade.current_sl:
                            trade.current_sl = ns
                    else:
                        if high >= trade.current_sl:
                            _close_remaining(trade, date, trade.current_sl, 'trailing_stop', risk, 1.0)
                            capital += capital * trade.total_pnl_percent
                            trades.append(trade)
                            del open_t[pair]
                            continue
                        ns = close_price + cur_atr * 2.0
                        if ns < trade.current_sl:
                            trade.current_sl = ns

        # ENTRIES
        for pair in ACTIVE_PAIRS:
            if pair not in prepared or pair in open_t:
                continue
            dim = date_idx_maps.get(pair, {})
            if date not in dim:
                continue
            idx = dim[date]
            if idx < 70:
                continue
            df = prepared[pair]
            if date.dayofweek == 4:
                continue
            bl = df['alma_70']
            bs_now, bs_prev = df['close'].iat[idx], df['close'].iat[idx - 1]
            bl_now, bl_prev = bl.iat[idx], bl.iat[idx - 1]
            if pd.isna(bl_now) or pd.isna(bl_prev):
                continue
            bs = Signal.NEUTRAL
            if bs_prev <= bl_prev and bs_now > bl_now:
                bs = Signal.LONG
            elif bs_prev >= bl_prev and bs_now < bl_now:
                bs = Signal.SHORT
            if bs != Signal.NEUTRAL:
                pending[pair] = (bs, pending_window)
            if pair not in pending:
                continue
            p_dir, p_days = pending[pair]
            if p_days <= 0:
                del pending[pair]
                continue
            cp, bv = df['close'].iat[idx], bl.iat[idx]
            if bv != bv:
                continue
            if p_dir == Signal.LONG and cp <= bv:
                del pending[pair]
                continue
            if p_dir == Signal.SHORT and cp >= bv:
                del pending[pair]
                continue
            cci_val = df['cci'].iat[idx]
            if pd.isna(cci_val):
                pending[pair] = (p_dir, p_days - 1)
                continue
            c1_sig = Signal.LONG if cci_val > 0 else (Signal.SHORT if cci_val < 0 else Signal.NEUTRAL)
            if c1_sig != p_dir:
                pending[pair] = (p_dir, p_days - 1)
                continue
            sk, sd = df['stoch_k'].iat[idx], df['stoch_d'].iat[idx]
            if pd.isna(sk) or pd.isna(sd):
                pending[pair] = (p_dir, p_days - 1)
                continue
            if p_dir == Signal.LONG and not (sk > sd):
                pending[pair] = (p_dir, p_days - 1)
                continue
            if p_dir == Signal.SHORT and not (sk < sd):
                pending[pair] = (p_dir, p_days - 1)
                continue
            if not volume_ind.has_volume(df, idx):
                pending[pair] = (p_dir, p_days - 1)
                continue
            atr = df['atr'].iat[idx]
            if atr != atr or atr <= 0:
                continue
            if max_dist > 0 and abs(cp - bv) / atr > max_dist:
                pending[pair] = (p_dir, p_days - 1)
                continue
            if blocked_dates is not None and is_blocked(pair, date, blocked_dates):
                pending[pair] = (p_dir, p_days - 1)
                continue
            if max_open > 0 and len(open_t) >= max_open:
                skipped += 1
                pending[pair] = (p_dir, p_days - 1)
                continue

            sl = cp - atr * 0.75 if p_dir == Signal.LONG else cp + atr * 0.75
            trade = Trade(pair=pair, entry_date=date, entry_price=cp,
                          direction=p_dir, initial_sl=sl, atr_at_entry=atr)
            trade.risk_used = risk
            open_t[pair] = trade
            del pending[pair]

        if len(open_t) > max_sim:
            max_sim = len(open_t)

        expired = []
        for pair in pending:
            if pair in open_t:
                expired.append(pair)
                continue
            d2, days2 = pending[pair]
            pending[pair] = (d2, days2 - 1)
            if days2 - 1 <= 0:
                expired.append(pair)
        for pair in expired:
            if pair in pending:
                del pending[pair]

        eq.append({'date': date, 'equity': capital})

    for pair, trade in open_t.items():
        df = prepared[pair]
        fp = df['close'].iloc[-1]
        fd = df.index[-1]
        if trade.state == TradeState.OPEN:
            _close_trade(trade, fd, fp, 'end_of_data', risk)
        else:
            _close_remaining(trade, fd, fp, 'end_of_data', risk, 1.0)
        capital += capital * trade.total_pnl_percent
        trades.append(trade)

    return trades, eq, capital, skipped, max_sim


if __name__ == '__main__':
    from datetime import datetime
    t0 = datetime.now()
    print('Lade Daten...')
    all_data = load_all_pairs('data')
    baseline = BASELINES['alma'](period=70)
    c1 = CONFIRMATIONS['cci'](period=20)
    c2 = CONFIRMATIONS['stochastic'](k_period=14, d_period=3, smooth=5)
    vol = VOLUME_INDICATORS['wae']()
    all_dates_global = sorted(set().union(*[
        set(all_data[p].index.tolist()) for p in ALL_PAIRS if p in all_data
    ]))
    print('Lade 1H Daten...')
    h1_all = load_1h_with_hours('data/1HCSV')
    print('Berechne Indikatoren...')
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
        df = vol.calculate(df)
        prepared[pair] = df
        date_idx_maps[pair] = {d: i for i, d in enumerate(df.index)}

    print('Lade News-Kalender...')
    news = load_news_calendar('data/forex_factory_calendar.csv', 'rate_nfp')
    blocked = build_blocked_dates(news, 0, 0)

    limits = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15]

    print(f'\n{"="*120}')
    print(f'  MAX OFFENE TRADES MIT NEWS-FILTER')
    print(f'  Baseline: C/D=2.10, CAGR=+76.4%, DD=-36.4% (kein Limit, mit News-Filter)')
    print(f'{"="*120}')

    results = []
    for limit in limits:
        label = 'Kein Limit (Baseline)' if limit == 0 else f'Max {limit:>2d} Trades'
        print(f'  {label:.<28s}', end=' ', flush=True)
        t, e, cap, skip, ms = backtest_max_news(
            prepared, date_idx_maps, all_dates_global, h1_all, blocked, limit)
        m = calc_metrics(t, e, cap)
        r = m['cagr'] / abs(m['max_drawdown']) if m['max_drawdown'] != 0 else 0
        results.append({'label': label, 'limit': limit, 'cagr': m['cagr'], 'dd': m['max_drawdown'],
                        'pf': m['profit_factor'], 'ratio': r, 'trades': m['total_trades'],
                        'wr': m['win_rate'], 'skip': skip, 'ms': ms})
        marker = ' <-- BASE' if limit == 0 else ''
        print(f'CAGR={m["cagr"]:>+7.1f}% DD={m["max_drawdown"]:>7.1f}% PF={m["profit_factor"]:>5.2f} '
              f'C/D={r:>6.2f} Tr={m["total_trades"]:>5d} Skip={skip:>5d} MaxSim={ms:>2d}{marker}')

    results_sorted = sorted(results, key=lambda x: x['ratio'], reverse=True)
    print(f'\n  RANKING nach C/D:')
    for rank, r in enumerate(results_sorted, 1):
        marker = ' <--' if r['limit'] == 0 else ''
        print(f'  {rank:>3d}. {r["label"]:<28s} CAGR={r["cagr"]:>+7.1f}% DD={r["dd"]:>7.1f}% '
              f'PF={r["pf"]:>5.2f} C/D={r["ratio"]:>6.2f}{marker}')

    elapsed = (datetime.now() - t0).total_seconds()
    print(f'\n  Gesamtzeit: {elapsed:.0f}s')
