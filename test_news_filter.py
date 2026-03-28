"""
News-Filter Test
=================
Kein Trade an Tagen mit High-Impact News Events.
Daten: Forex Factory Calendar (2007-2025)

Logik: Wenn am Tag X ein High-Impact Event fuer eine Waehrung im Paar ist,
dann kein Entry an dem Tag. Teste verschiedene Puffer (Tage vor/nach Event).

WICHTIG: Unser Entry basiert auf dem CLOSE einer Kerze.
"Kein Trade am 21.03" heisst: der Close vom 20.03 wird nicht gehandelt
(weil der Entry am 21.03 stattfinden wuerde).
In der Praxis: Wir blocken den Entry-Tag, nicht den Signal-Tag.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from data.loader import load_all_pairs
from indicators.base import Signal, calculate_atr
from indicators.baselines import BASELINES
from indicators.confirmations import CONFIRMATIONS
from indicators.volume import VOLUME_INDICATORS
from current_strategy_summary import Trade, TradeState, _close_trade, _close_remaining
from test_rsi_confirmation import calc_metrics
from test_baseline_fair_comparison import load_1h_with_hours, ALL_PAIRS, ACTIVE_PAIRS
import config


def load_news_calendar(path='data/forex_factory_calendar.csv', filter_mode='all_high'):
    """Lade und bereite News-Kalender auf.
    filter_mode:
      'all_high' = alle High Impact Events
      'top3' = nur Rate Decisions + NFP + CPI
      'rate_only' = nur Zentralbank Rate Decisions
      'nfp_only' = nur Non-Farm Payrolls
      'cpi_only' = nur CPI
      'rate_nfp' = Rate Decisions + NFP
      'rate_cpi' = Rate Decisions + CPI
    """
    df = pd.read_csv(path)
    high = df[df['Impact'] == 'High Impact Expected'].copy()
    high['date'] = pd.to_datetime(high['DateTime'], utc=True).dt.date
    our_currencies = {'USD', 'EUR', 'GBP', 'JPY', 'AUD', 'NZD', 'CAD', 'CHF'}
    high = high[high['Currency'].isin(our_currencies)]

    # Rate Decision Events (die eigentliche Entscheidung, nicht Speeches/Minutes)
    rate_keywords = [
        'Federal Funds Rate', 'Official Bank Rate', 'Main Refinancing Rate',
        'Cash Rate', 'Official Cash Rate', 'Overnight Rate', 'BOJ Policy Rate',
        'Libor Rate', 'SNB Policy Rate', 'Overnight Call Rate',
    ]
    # NFP
    nfp_keywords = ['Non-Farm Employment Change']
    # CPI (die Hauptzahlen, nicht Flash/Prelim)
    cpi_keywords = ['CPI m/m', 'CPI y/y', 'CPI q/q', 'Core CPI m/m']

    if filter_mode == 'all_high':
        filtered = high
    elif filter_mode == 'top3':
        mask = high['Event'].isin(rate_keywords + nfp_keywords + cpi_keywords)
        filtered = high[mask]
    elif filter_mode == 'rate_only':
        filtered = high[high['Event'].isin(rate_keywords)]
    elif filter_mode == 'nfp_only':
        filtered = high[high['Event'].isin(nfp_keywords)]
    elif filter_mode == 'cpi_only':
        filtered = high[high['Event'].isin(cpi_keywords)]
    elif filter_mode == 'rate_nfp':
        filtered = high[high['Event'].isin(rate_keywords + nfp_keywords)]
    elif filter_mode == 'rate_cpi':
        filtered = high[high['Event'].isin(rate_keywords + cpi_keywords)]
    else:
        filtered = high

    news_dates = {}
    for _, row in filtered.iterrows():
        ccy = row['Currency']
        d = pd.Timestamp(row['date'])
        if ccy not in news_dates:
            news_dates[ccy] = set()
        news_dates[ccy].add(d)

    return news_dates


def get_pair_currencies(pair):
    """Extrahiere Base und Quote Waehrung aus Paarname."""
    return pair[:3], pair[3:]


def build_blocked_dates(news_dates, days_before, days_after):
    """Erweitere News-Dates um Puffer-Tage.
    Erstellt Dict: currency -> set of blocked dates
    """
    blocked = {}
    for ccy, dates in news_dates.items():
        expanded = set()
        for d in dates:
            for offset in range(-days_before, days_after + 1):
                expanded.add(d + pd.Timedelta(days=offset))
        blocked[ccy] = expanded
    return blocked


def is_blocked(pair, date, blocked_dates):
    """Pruefe ob ein Paar an einem Tag geblockt ist."""
    base, quote = get_pair_currencies(pair)
    if base in blocked_dates and date in blocked_dates[base]:
        return True
    if quote in blocked_dates and date in blocked_dates[quote]:
        return True
    return False


def backtest_news_filter(prepared, date_idx_maps, all_dates_global, h1_all, blocked_dates):
    """Backtest mit News-Filter. Kein Entry wenn blocked."""
    capital = config.INITIAL_CAPITAL
    ts = pd.Timestamp('2010-01-01')
    te = pd.Timestamp('2025-12-31')
    trades = []
    eq = []
    open_t = {}
    pending = {}
    risk = 0.02
    max_dist = 3.0
    pending_window = 7
    filtered_count = 0

    BE_TRIGGER = 0.10
    BE_BUFFER = 0.05
    BE_START = 6
    BE_END = 24

    volume_ind = VOLUME_INDICATORS['wae']()

    for date in all_dates_global:
        if date < ts or date > te:
            continue

        # === MANAGE OPEN TRADES (identisch) ===
        for pair in list(open_t.keys()):
            dim = date_idx_maps.get(pair, {})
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
                                _close_trade(trade, date, trade.current_sl, 'stop_loss', risk)
                                capital += capital * trade.total_pnl_percent
                                trades.append(trade)
                                del open_t[pair]
                                trade_closed = True
                                break
                            tp = trade.entry_price + trade.atr_at_entry * 2.0
                            if hh >= tp:
                                sl_d = abs(trade.entry_price - trade.initial_sl)
                                r = (tp - trade.entry_price) / sl_d if sl_d > 0 else 0
                                trade.partial_pnl_percent = risk * r * 1.0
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
                                _close_trade(trade, date, trade.current_sl, 'stop_loss', risk)
                                capital += capital * trade.total_pnl_percent
                                trades.append(trade)
                                del open_t[pair]
                                trade_closed = True
                                break
                            tp = trade.entry_price - trade.atr_at_entry * 2.0
                            if hl <= tp:
                                sl_d = abs(trade.entry_price - trade.initial_sl)
                                r = (trade.entry_price - tp) / sl_d if sl_d > 0 else 0
                                trade.partial_pnl_percent = risk * r * 1.0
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
                        tp_val = (trade.entry_price + trade.atr_at_entry * 2.0
                                  if trade.direction == Signal.LONG
                                  else trade.entry_price - trade.atr_at_entry * 2.0)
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
                                        _close_remaining(trade, date, trade.current_sl, 'trailing_stop', risk, 1.0)
                                        capital += capital * trade.total_pnl_percent
                                        trades.append(trade)
                                        del open_t[pair]
                                        break
                                    ns = hc2 - cur_atr * 2.0
                                    if ns > trade.current_sl:
                                        trade.current_sl = ns
                                else:
                                    if hh2 >= trade.current_sl:
                                        _close_remaining(trade, date, trade.current_sl, 'trailing_stop', risk, 1.0)
                                        capital += capital * trade.total_pnl_percent
                                        trades.append(trade)
                                        del open_t[pair]
                                        break
                                    ns = hc2 + cur_atr * 2.0
                                    if ns < trade.current_sl:
                                        trade.current_sl = ns
                else:
                    high = df['high'].iat[idx]
                    low = df['low'].iat[idx]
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
                            trade.partial_pnl_percent = risk * r * 1.0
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
                            trade.partial_pnl_percent = risk * r * 1.0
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
                    high = df['high'].iat[idx]
                    low = df['low'].iat[idx]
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

        # === NEW ENTRIES ===
        for pair in ACTIVE_PAIRS:
            if pair not in prepared:
                continue
            if pair in open_t:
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
            bs_now = df['close'].iat[idx]
            bs_prev = df['close'].iat[idx - 1]
            bl_now = bl.iat[idx]
            bl_prev = bl.iat[idx - 1]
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
            cp = df['close'].iat[idx]
            bv = bl.iat[idx]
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

            stoch_k = df['stoch_k'].iat[idx]
            stoch_d = df['stoch_d'].iat[idx]
            if pd.isna(stoch_k) or pd.isna(stoch_d):
                pending[pair] = (p_dir, p_days - 1)
                continue
            if p_dir == Signal.LONG and not (stoch_k > stoch_d):
                pending[pair] = (p_dir, p_days - 1)
                continue
            if p_dir == Signal.SHORT and not (stoch_k < stoch_d):
                pending[pair] = (p_dir, p_days - 1)
                continue

            if not volume_ind.has_volume(df, idx):
                pending[pair] = (p_dir, p_days - 1)
                continue

            atr = df['atr'].iat[idx]
            if atr != atr or atr <= 0:
                continue

            dist_atr = abs(cp - bv) / atr
            if max_dist > 0 and dist_atr > max_dist:
                pending[pair] = (p_dir, p_days - 1)
                continue

            # === NEWS FILTER ===
            # Entry wuerde MORGEN stattfinden (wir handeln den Close von heute)
            # Also checken wir ob MORGEN (date + 1 Handelstag) geblockt ist
            # Aber im Backtest ist date = der Tag an dem wir den Close handeln
            # und der Entry findet am selben Tag statt (Close-based)
            # Daher: blocked_dates bezieht sich auf den Entry-Tag = date
            if blocked_dates is not None and is_blocked(pair, date, blocked_dates):
                filtered_count += 1
                pending[pair] = (p_dir, p_days - 1)
                continue

            sl = cp - atr * 0.75 if p_dir == Signal.LONG else cp + atr * 0.75
            trade = Trade(pair=pair, entry_date=date, entry_price=cp,
                          direction=p_dir, initial_sl=sl, atr_at_entry=atr)
            trade.risk_used = risk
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
            _close_trade(trade, fd, fp, 'end_of_data', risk)
        else:
            _close_remaining(trade, fd, fp, 'end_of_data', risk, 1.0)
        capital += capital * trade.total_pnl_percent
        trades.append(trade)

    return trades, eq, capital, filtered_count


if __name__ == '__main__':
    t0 = datetime.now()
    print('Lade Daten...')
    all_data = load_all_pairs('data')

    baseline = BASELINES['alma'](period=70)
    c1 = CONFIRMATIONS['cci'](period=20)
    c2 = CONFIRMATIONS['stochastic'](k_period=14, d_period=3, smooth=5)
    volume_ind = VOLUME_INDICATORS['wae']()

    all_dates_global = sorted(set().union(*[
        set(all_data[p].index.tolist()) for p in ALL_PAIRS if p in all_data
    ]))

    print('Lade 1H Daten...')
    h1_all = load_1h_with_hours('data/1HCSV')
    print(f'{len(h1_all)} Paare mit 1H Daten geladen')

    print('Lade News-Kalender...')
    # Lade alle Varianten vor
    news_variants = {}
    for mode in ['all_high', 'top3', 'rate_only', 'nfp_only', 'cpi_only', 'rate_nfp', 'rate_cpi']:
        news_variants[mode] = load_news_calendar('data/forex_factory_calendar.csv', filter_mode=mode)
        total_events = sum(len(v) for v in news_variants[mode].values())
        print(f'  {mode:>12s}: {total_events:>5d} News-Tage')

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
        df = volume_ind.calculate(df)
        prepared[pair] = df
        date_idx_maps[pair] = {d: i for i, d in enumerate(df.index)}

    # Configs: (days_before, days_after, filter_mode, label)
    configs = [
        (0, 0, None, 'Kein Filter (Baseline)'),
        # Top 3 Events (Rate + NFP + CPI)
        (0, 0, 'top3', 'Top3: Nur News-Tag'),
        (1, 0, 'top3', 'Top3: 1d vor + News'),
        (0, 1, 'top3', 'Top3: News + 1d nach'),
        (1, 1, 'top3', 'Top3: 1d vor + News + 1d'),
        (2, 1, 'top3', 'Top3: 2d vor + News + 1d'),
        # Nur Rate Decisions
        (0, 0, 'rate_only', 'Rate: Nur News-Tag'),
        (1, 0, 'rate_only', 'Rate: 1d vor + News'),
        (1, 1, 'rate_only', 'Rate: 1d vor + News + 1d'),
        # Nur NFP
        (0, 0, 'nfp_only', 'NFP: Nur News-Tag'),
        (1, 0, 'nfp_only', 'NFP: 1d vor + News'),
        (1, 1, 'nfp_only', 'NFP: 1d vor + News + 1d'),
        # Nur CPI
        (0, 0, 'cpi_only', 'CPI: Nur News-Tag'),
        (1, 0, 'cpi_only', 'CPI: 1d vor + News'),
        (1, 1, 'cpi_only', 'CPI: 1d vor + News + 1d'),
        # Rate + NFP
        (0, 0, 'rate_nfp', 'Rate+NFP: Nur News-Tag'),
        (1, 1, 'rate_nfp', 'Rate+NFP: 1d vor+nach'),
        # Rate + CPI
        (0, 0, 'rate_cpi', 'Rate+CPI: Nur News-Tag'),
        (1, 1, 'rate_cpi', 'Rate+CPI: 1d vor+nach'),
        # Alle High Impact nochmal zum Vergleich
        (0, 0, 'all_high', 'Alle High: Nur News-Tag'),
    ]

    total = len(configs)
    print(f'\n{"="*120}')
    print(f'  NEWS-FILTER: {total} Configs')
    print(f'  Logik: Kein Entry wenn High-Impact News fuer Base oder Quote Waehrung')
    print(f'{"="*120}')

    results = []
    for i, (before, after, mode, label) in enumerate(configs):
        print(f'  [{i+1:>2d}/{total}] {label:.<36s}', end=' ', flush=True)

        if mode is None:
            t, e, cap, filt = backtest_news_filter(
                prepared, date_idx_maps, all_dates_global, h1_all, None)
        else:
            blocked = build_blocked_dates(news_variants[mode], before, after)
            t, e, cap, filt = backtest_news_filter(
                prepared, date_idx_maps, all_dates_global, h1_all, blocked)

        m = calc_metrics(t, e, cap)
        ratio = m['cagr'] / abs(m['max_drawdown']) if m['max_drawdown'] != 0 else 0
        results.append({
            'label': label, 'before': before, 'after': after,
            'cagr': m['cagr'], 'dd': m['max_drawdown'], 'pf': m['profit_factor'],
            'ratio': ratio, 'trades': m['total_trades'], 'wr': m['win_rate'],
            'filtered': filt,
        })
        marker = ' <-- BASE' if mode is None else ''
        print(f'CAGR={m["cagr"]:>+7.1f}% DD={m["max_drawdown"]:>7.1f}% PF={m["profit_factor"]:>5.2f} '
              f'C/D={ratio:>6.2f} Tr={m["total_trades"]:>5d} WR={m["win_rate"]:>5.1f}% '
              f'Filtered={filt:>5d}{marker}')

    # Ranking
    results_sorted = sorted(results, key=lambda x: x['ratio'], reverse=True)
    print(f'\n{"="*120}')
    print(f'  RANKING nach C/D')
    print(f'{"="*120}')
    print(f'  {"#":>3s} {"Config":<36s} {"CAGR":>8s} {"MaxDD":>8s} {"PF":>6s} '
          f'{"C/D":>7s} {"Trades":>7s} {"WR":>6s} {"Filtered":>8s}')
    print(f'  {"---":>3s} {"-"*36} {"-"*8} {"-"*8} {"-"*6} {"-"*7} {"-"*7} {"-"*6} {"-"*8}')
    for rank, r in enumerate(results_sorted, 1):
        marker = ' <--' if r['label'] == 'Kein Filter (Baseline)' else ''
        print(f'  {rank:>3d} {r["label"]:<36s} {r["cagr"]:>+7.1f}% {r["dd"]:>7.1f}% {r["pf"]:>5.2f} '
              f'{r["ratio"]:>6.2f} {r["trades"]:>7d} {r["wr"]:>5.1f}% '
              f'{r["filtered"]:>8d}{marker}')

    elapsed = (datetime.now() - t0).total_seconds()
    print(f'\n  Gesamtzeit: {elapsed:.0f}s')
