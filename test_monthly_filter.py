"""
Monats-/Saisonalitaets-Filter Test
====================================
Analysiert welche Monate gut/schlecht performen und testet
ob das Skippen bestimmter Monate die Strategie verbessert.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np
from datetime import datetime

from data.loader import load_all_pairs
from indicators.base import Signal, calculate_atr
from indicators.baselines import BASELINES
from indicators.confirmations import CONFIRMATIONS
from indicators.volume import VOLUME_INDICATORS
from current_strategy_summary import Trade, TradeState, _close_trade, _close_remaining
from test_rsi_confirmation import calc_metrics
from test_baseline_fair_comparison import load_1h_with_hours, ALL_PAIRS, ACTIVE_PAIRS
import config

SL_ATR = 0.75
TP_ATR = 2.0
MAX_DIST = 3.0
BASE_RISK = 0.02
PENDING_WINDOW = 7
BE_TRIGGER = 0.10
BE_BUFFER = 0.05
BE_START = 6
BE_END = 24

MONTH_NAMES = {1: 'Jan', 2: 'Feb', 3: 'Mar', 4: 'Apr', 5: 'Mai', 6: 'Jun',
               7: 'Jul', 8: 'Aug', 9: 'Sep', 10: 'Okt', 11: 'Nov', 12: 'Dez'}


def backtest_monthly(prepared, date_idx_maps, all_dates_global, h1_all, skip_months):
    """Backtest mit konfigurierbarem Monats-Filter."""
    capital = config.INITIAL_CAPITAL
    ts = pd.Timestamp('2010-01-01')
    te = pd.Timestamp('2025-12-31')
    trades = []
    eq = []
    open_t = {}
    pending = {}
    volume_ind = VOLUME_INDICATORS['wae']()

    for date in all_dates_global:
        if date < ts or date > te:
            continue

        # --- TRADE MANAGEMENT ---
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
                                    ns = hc2 - cur_atr * 2.0
                                    if ns > trade.current_sl:
                                        trade.current_sl = ns
                                else:
                                    if hh2 >= trade.current_sl:
                                        _close_remaining(trade, date, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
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
                            ns = hc - cur_atr * 2.0
                            if ns > trade.current_sl:
                                trade.current_sl = ns
                        else:
                            if hh >= trade.current_sl:
                                _close_remaining(trade, date, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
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
                            _close_remaining(trade, date, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
                            capital += capital * trade.total_pnl_percent
                            trades.append(trade)
                            del open_t[pair]
                            continue
                        ns = close_price - cur_atr * 2.0
                        if ns > trade.current_sl:
                            trade.current_sl = ns
                    else:
                        if high >= trade.current_sl:
                            _close_remaining(trade, date, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
                            capital += capital * trade.total_pnl_percent
                            trades.append(trade)
                            del open_t[pair]
                            continue
                        ns = close_price + cur_atr * 2.0
                        if ns < trade.current_sl:
                            trade.current_sl = ns

        # --- ENTRY LOGIC with month filter ---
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

            # Monats-Filter
            if date.month in skip_months:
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
                pending[pair] = (bs, PENDING_WINDOW)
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

            stoch_k = df['stoch_k'].iat[idx] if 'stoch_k' in df.columns else None
            stoch_d = df['stoch_d'].iat[idx] if 'stoch_d' in df.columns else None
            if stoch_k is None or stoch_d is None or pd.isna(stoch_k) or pd.isna(stoch_d):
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

            if MAX_DIST > 0 and abs(cp - bv) / atr > MAX_DIST:
                pending[pair] = (p_dir, p_days - 1)
                continue

            sl = cp - atr * SL_ATR if p_dir == Signal.LONG else cp + atr * SL_ATR
            trade = Trade(pair=pair, entry_date=date, entry_price=cp,
                          direction=p_dir, initial_sl=sl, atr_at_entry=atr)
            trade.risk_used = BASE_RISK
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
    print(f'{len(h1_all)} Paare mit 1H Daten')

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

    # --- ANALYSE: Performance pro Monat ---
    print(f'\n{"="*110}')
    print(f'  MONATS-ANALYSE (aktuelle Strategie)')
    print(f'{"="*110}')

    t_base, e_base, c_base = backtest_monthly(
        prepared, date_idx_maps, all_dates_global, h1_all, set())

    # Per-month stats
    month_entries = {m: 0 for m in range(1, 13)}
    month_wins = {m: 0 for m in range(1, 13)}
    month_pnl = {m: 0.0 for m in range(1, 13)}
    month_losses_count = {m: 0 for m in range(1, 13)}

    for t in t_base:
        m = t.entry_date.month
        month_entries[m] += 1
        pnl = (t.total_pnl_percent or 0) * 100
        month_pnl[m] += pnl
        if pnl > 0.01:
            month_wins[m] += 1
        elif pnl < -0.01:
            month_losses_count[m] += 1

    print(f'\n  {"Monat":>5s} {"Entries":>8s} {"Wins":>6s} {"Losses":>7s} {"WR":>7s} {"PnL":>9s} {"Avg PnL":>9s} {"PF":>6s}')
    print(f'  {"-"*5} {"-"*8} {"-"*6} {"-"*7} {"-"*7} {"-"*9} {"-"*9} {"-"*6}')

    for m in range(1, 13):
        n = month_entries[m]
        w = month_wins[m]
        l = month_losses_count[m]
        wr = w / n * 100 if n > 0 else 0
        pnl = month_pnl[m]
        avg = pnl / n if n > 0 else 0
        # PF
        win_pnl = sum((t.total_pnl_percent or 0) * 100 for t in t_base
                      if t.entry_date.month == m and (t.total_pnl_percent or 0) > 0)
        loss_pnl = abs(sum((t.total_pnl_percent or 0) * 100 for t in t_base
                           if t.entry_date.month == m and (t.total_pnl_percent or 0) < 0))
        pf = win_pnl / loss_pnl if loss_pnl > 0 else 0
        print(f'  {MONTH_NAMES[m]:>5s} {n:>8d} {w:>6d} {l:>7d} {wr:>6.1f}% {pnl:>+8.1f}% {avg:>+8.3f}% {pf:>5.2f}')

    # --- CONFIGS ---
    # Basierend auf der Analyse: teste schlechteste Monate skippen
    worst_months = sorted(range(1, 13), key=lambda m: month_pnl[m])
    w1, w2, w3 = worst_months[0], worst_months[1], worst_months[2]

    configs = [
        ("Kein Monats-Filter [AKTUELL]", set()),
        # Einzelne schlechteste Monate
        (f"Skip {MONTH_NAMES[w1]}", {w1}),
        (f"Skip {MONTH_NAMES[w2]}", {w2}),
        (f"Skip {MONTH_NAMES[w3]}", {w3}),
        # Kombinationen der schlechtesten
        (f"Skip {MONTH_NAMES[w1]}+{MONTH_NAMES[w2]}", {w1, w2}),
        (f"Skip {MONTH_NAMES[w1]}+{MONTH_NAMES[w2]}+{MONTH_NAMES[w3]}", {w1, w2, w3}),
        # Klassische Empfehlungen
        ("Skip Dez", {12}),
        ("Skip Aug", {8}),
        ("Skip Dez+Aug", {8, 12}),
        ("Skip Jun+Jul+Aug (Sommer)", {6, 7, 8}),
        # Nur beste Monate
        ("Nur Q1+Q4 (Jan-Mar, Okt-Dez)", {4, 5, 6, 7, 8, 9}),
    ]

    print(f'\n{"="*110}')
    print(f'  MONATS-FILTER TEST: {len(configs)} Configs')
    print(f'{"="*110}')
    print(f'  Schlechteste Monate: {MONTH_NAMES[w1]} ({month_pnl[w1]:+.1f}%), '
          f'{MONTH_NAMES[w2]} ({month_pnl[w2]:+.1f}%), '
          f'{MONTH_NAMES[w3]} ({month_pnl[w3]:+.1f}%)')
    print()

    results = []
    for i, (label, skip) in enumerate(configs):
        print(f'  [{i+1}/{len(configs)}] {label:.<55s}', end=' ', flush=True)

        t, e, cap = backtest_monthly(
            prepared, date_idx_maps, all_dates_global, h1_all, skip)
        m_res = calc_metrics(t, e, cap)
        ratio = m_res['cagr'] / abs(m_res['max_drawdown']) if m_res['max_drawdown'] != 0 else 0

        results.append({
            'label': label,
            'cagr': m_res['cagr'], 'dd': m_res['max_drawdown'],
            'pf': m_res['profit_factor'], 'ratio': ratio,
            'trades': m_res['total_trades'], 'wr': m_res['win_rate'],
        })
        marker = ' <-- AKTUELL' if 'AKTUELL' in label else ''
        print(f'CAGR={m_res["cagr"]:+.1f}% DD={m_res["max_drawdown"]:.1f}% PF={m_res["profit_factor"]:.2f} '
              f'C/D={ratio:.2f} Trades={m_res["total_trades"]} WR={m_res["win_rate"]:.1f}%{marker}')

    # Rankings
    for sort_key, sort_label in [('ratio', 'C/D'), ('cagr', 'CAGR')]:
        results_sorted = sorted(results, key=lambda x: x[sort_key], reverse=True)
        print(f'\n{"="*110}')
        print(f'  RANKING nach {sort_label}')
        print(f'{"="*110}')
        print(f'  {"#":>3s} {"Config":>55s} {"CAGR":>8s} {"MaxDD":>8s} {"PF":>6s} '
              f'{"C/D":>7s} {"Trades":>7s} {"WR":>6s}')
        print(f'  {"---":>3s} {"-"*55} {"-"*8} {"-"*8} {"-"*6} {"-"*7} {"-"*7} {"-"*6}')

        for rank, r in enumerate(results_sorted, 1):
            marker = ' <--' if 'AKTUELL' in r['label'] else ''
            print(f'  {rank:>3d} {r["label"]:>55s} {r["cagr"]:>+7.1f}% {r["dd"]:>7.1f}% '
                  f'{r["pf"]:>5.2f} {r["ratio"]:>6.2f} {r["trades"]:>7d} {r["wr"]:>5.1f}%{marker}')

    elapsed = (datetime.now() - t0).total_seconds()
    print(f'\n  Gesamtzeit: {elapsed:.0f}s')
