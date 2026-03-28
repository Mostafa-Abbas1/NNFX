"""
Test: Ohne BE-Regel, SL=1.5 ATR, TP=2.0 ATR
=============================================
Vergleich mit aktueller Strategie (SL=0.75, BE aktiv)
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


def backtest_configurable(prepared, date_idx_maps, all_dates_global, h1_all,
                          sl_atr, tp_atr, use_be, be_trigger=0.10, be_buffer=0.05,
                          be_start=6, be_end=24, risk_pct=0.02):
    """Backtest mit konfigurierbarem SL/TP und optionalem BE."""
    capital = config.INITIAL_CAPITAL
    ts = pd.Timestamp('2010-01-01')
    te = pd.Timestamp('2025-12-31')
    trades = []
    eq = []
    open_t = {}
    pending = {}
    risk = risk_pct
    max_dist = 3.0
    pending_window = 7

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

                        if trade.direction == Signal.LONG:
                            if hl <= trade.current_sl:
                                _close_trade(trade, date, trade.current_sl, 'stop_loss', risk)
                                capital += capital * trade.total_pnl_percent
                                trades.append(trade)
                                del open_t[pair]
                                trade_closed = True
                                break
                            tp = trade.entry_price + trade.atr_at_entry * tp_atr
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
                            # BE logic (only if enabled)
                            if use_be:
                                be_allowed = be_start <= hour < be_end
                                be_sl_target = trade.entry_price - be_buffer * trade.atr_at_entry
                                if be_allowed and trade.current_sl < be_sl_target:
                                    be_trig_price = trade.entry_price + be_trigger * trade.atr_at_entry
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
                            tp = trade.entry_price - trade.atr_at_entry * tp_atr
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
                            if use_be:
                                be_allowed = be_start <= hour < be_end
                                be_sl_target = trade.entry_price + be_buffer * trade.atr_at_entry
                                if be_allowed and trade.current_sl > be_sl_target:
                                    be_trig_price = trade.entry_price - be_trigger * trade.atr_at_entry
                                    if hl <= be_trig_price:
                                        trade.current_sl = be_sl_target

                    if trade_closed:
                        continue
                    if became_partial and pair in open_t:
                        tp_val = (trade.entry_price + trade.atr_at_entry * tp_atr
                                  if trade.direction == Signal.LONG
                                  else trade.entry_price - trade.atr_at_entry * tp_atr)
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
                        tp = trade.entry_price + trade.atr_at_entry * tp_atr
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
                        tp = trade.entry_price - trade.atr_at_entry * tp_atr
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

            if max_dist > 0 and abs(cp - bv) / atr > max_dist:
                pending[pair] = (p_dir, p_days - 1)
                continue

            sl = cp - atr * sl_atr if p_dir == Signal.LONG else cp + atr * sl_atr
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
    print(f'{len(h1_all)} Paare mit 1H Daten geladen')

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

    # Grid: SL x TP ohne BE
    sl_values = [0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 2.00]
    tp_values = [0.50, 0.75, 1.00, 1.25, 1.50, 2.00, 2.50, 3.00]

    configs = []
    # Referenz mit BE
    configs.append(('AKTUELL: SL=0.75 TP=2.0 +BE', 0.75, 2.0, True))
    # Grid ohne BE
    for sl in sl_values:
        for tp in tp_values:
            if tp <= sl:
                continue  # TP muss groesser als SL sein
            configs.append((f'SL={sl:.2f} TP={tp:.2f}', sl, tp, False))

    print(f'\n{"="*120}')
    print(f'  SL/TP GRID OHNE BE ({len(configs)} Configs)')
    print(f'{"="*120}')
    print(f'  {"#":>3s} {"Config":<28s} {"CAGR":>8s} {"MaxDD":>8s} {"PF":>6s} '
          f'{"C/D":>7s} {"Trades":>7s} {"WR":>6s} {"AvgWin":>8s} {"AvgLoss":>8s}')
    print(f'  {"---":>3s} {"-"*28} {"-"*8} {"-"*8} {"-"*6} {"-"*7} {"-"*7} {"-"*6} {"-"*8} {"-"*8}')

    results = []
    for i, (label, sl, tp, use_be) in enumerate(configs):
        print(f'  [{i+1}/{len(configs)}] {label:.<28s}', end=' ', flush=True)
        t, e, cap = backtest_configurable(prepared, date_idx_maps, all_dates_global, h1_all,
                                          sl_atr=sl, tp_atr=tp, use_be=use_be)
        m = calc_metrics(t, e, cap)
        ratio = m['cagr'] / abs(m['max_drawdown']) if m['max_drawdown'] != 0 else 0
        results.append({
            'label': label, 'sl': sl, 'tp': tp, 'be': use_be,
            'cagr': m['cagr'], 'dd': m['max_drawdown'], 'pf': m['profit_factor'],
            'ratio': ratio, 'trades': m['total_trades'], 'wr': m['win_rate'],
            'avg_win': m['avg_win'], 'avg_loss': m['avg_loss'],
        })
        marker = ' <-- AKTUELL' if 'AKTUELL' in label else ''
        print(f'CAGR={m["cagr"]:>+7.1f}% DD={m["max_drawdown"]:>7.1f}% PF={m["profit_factor"]:>5.2f} '
              f'C/D={ratio:>6.2f} Tr={m["total_trades"]:>5d} WR={m["win_rate"]:>5.1f}%{marker}')

    # Ranking nach C/D
    results_sorted = sorted(results, key=lambda x: x['ratio'], reverse=True)
    print(f'\n{"="*120}')
    print(f'  RANKING nach C/D (CAGR/|MaxDD|)')
    print(f'{"="*120}')
    print(f'  {"#":>3s} {"Config":<28s} {"CAGR":>8s} {"MaxDD":>8s} {"PF":>6s} '
          f'{"C/D":>7s} {"Trades":>7s} {"WR":>6s} {"AvgWin":>8s} {"AvgLoss":>8s}')
    print(f'  {"---":>3s} {"-"*28} {"-"*8} {"-"*8} {"-"*6} {"-"*7} {"-"*7} {"-"*6} {"-"*8} {"-"*8}')
    for rank, r in enumerate(results_sorted, 1):
        marker = ' <--' if 'AKTUELL' in r['label'] else ''
        print(f'  {rank:>3d} {r["label"]:<28s} {r["cagr"]:>+7.1f}% {r["dd"]:>7.1f}% {r["pf"]:>5.2f} '
              f'{r["ratio"]:>6.2f} {r["trades"]:>7d} {r["wr"]:>5.1f}% '
              f'{r["avg_win"]:>7.2f}% {r["avg_loss"]:>7.2f}%{marker}')

    # Ranking nach CAGR
    results_sorted2 = sorted(results, key=lambda x: x['cagr'], reverse=True)
    print(f'\n{"="*120}')
    print(f'  RANKING nach CAGR')
    print(f'{"="*120}')
    print(f'  {"#":>3s} {"Config":<28s} {"CAGR":>8s} {"MaxDD":>8s} {"PF":>6s} '
          f'{"C/D":>7s} {"Trades":>7s} {"WR":>6s}')
    print(f'  {"---":>3s} {"-"*28} {"-"*8} {"-"*8} {"-"*6} {"-"*7} {"-"*7} {"-"*6}')
    for rank, r in enumerate(results_sorted2[:20], 1):
        marker = ' <--' if 'AKTUELL' in r['label'] else ''
        print(f'  {rank:>3d} {r["label"]:<28s} {r["cagr"]:>+7.1f}% {r["dd"]:>7.1f}% {r["pf"]:>5.2f} '
              f'{r["ratio"]:>6.2f} {r["trades"]:>7d} {r["wr"]:>5.1f}%{marker}')

    elapsed = (datetime.now() - t0).total_seconds()
    print(f'\n  Gesamtzeit: {elapsed:.0f}s')
