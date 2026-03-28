"""
Exit-Indikatoren Test v2 - Community-Empfehlungen
===================================================
Testet 5 neue Exit-Indikatoren aus der NNFX Discord Community:
1. TSI mit MA-Overlay (verschiedene Perioden)
2. QQE (Quantitative Qualitative Estimation)
3. Chandelier Exit (ATR-basiert, verschiedene Multiplikatoren)
4. Heiken Ashi (2 und 3 konsekutive Kerzen)
5. CCI-Flip (C1 als Exit)

Exit wird auf OPEN Trades angewendet (vor SL/TP Check) UND auf PARTIAL Trades.
Alle anderen Parameter fix: ALMA(70), CCI(20), Stoch(14,3,5), WAE,
SL=0.75, TP=2.0, Pending=7d, BE, DD-Throttle, 24 Paare, 1H.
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
from indicators.exits import EXIT_INDICATORS
from current_strategy_summary import Trade, TradeState, _close_trade, _close_remaining
from test_rsi_confirmation import calc_metrics
from test_baseline_fair_comparison import load_1h_with_hours, ALL_PAIRS, ACTIVE_PAIRS
import config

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


def backtest_with_exit(raw_data, all_dates_global, exit_indicator, h1_all,
                       baseline, c1, c2, volume, use_be=True):
    """Backtest mit konfigurierbarem Exit-Indikator, alle anderen Parameter fix."""
    prepared = {}
    date_idx_maps = {}
    for pair in ALL_PAIRS:
        if pair not in raw_data:
            continue
        df = raw_data[pair].copy()
        df['atr'] = calculate_atr(df, config.ATR_PERIOD)
        df = baseline.calculate(df)
        df = c1.calculate(df)
        df = c2.calculate(df)
        df = volume.calculate(df)
        if exit_indicator is not None:
            df = exit_indicator.calculate(df)
        prepared[pair] = df
        date_idx_maps[pair] = {d: i for i, d in enumerate(df.index)}

    capital = config.INITIAL_CAPITAL
    peak_equity = capital
    ts = pd.Timestamp('2010-01-01')
    te = pd.Timestamp('2025-12-31')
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

    for date in all_dates_global:
        if date < ts or date > te:
            continue

        # === Trade Management ===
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

            # --- Exit Indicator Check (daily, before SL/TP) ---
            exit_triggered = False
            if exit_indicator is not None:
                if exit_indicator.should_exit(df, idx, trade.direction):
                    exit_triggered = True
                    if trade.state == TradeState.OPEN:
                        _close_trade(trade, date, close_price, 'exit_indicator', trade.risk_used)
                    else:
                        _close_remaining(trade, date, close_price, 'exit_indicator', trade.risk_used, 1.0)
                    capital += capital * trade.total_pnl_percent
                    trades.append(trade)
                    del open_t[pair]

            if exit_triggered:
                continue

            # --- Normal Trade Management (same as backtest_with_baseline) ---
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
                            if use_be:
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
                            if use_be:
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

        # === Entry Logic ===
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
    t0 = datetime.now()
    print('Lade Daten...')
    all_data = load_all_pairs('data')

    baseline = BASELINES['alma'](period=70)
    c1 = CONFIRMATIONS['cci'](period=20)
    c2 = CONFIRMATIONS['stochastic'](k_period=14, d_period=3, smooth=5)
    volume = VOLUME_INDICATORS['wae']()

    all_dates_global = sorted(set().union(*[
        set(all_data[p].index.tolist()) for p in ALL_PAIRS if p in all_data
    ]))

    print('Lade 1H Daten...')
    h1_all = load_1h_with_hours('data/1HCSV')
    print(f'{len(h1_all)} Paare mit 1H Daten geladen')

    # =====================================================
    # Exit Indicator Configs
    # =====================================================
    exit_configs = []

    # Reference: No exit indicator
    exit_configs.append(('Kein Exit [REF]', None))

    # 1. TSI mit MA-Overlay (verschiedene Perioden)
    exit_configs.append(('TSI(25,13,7)', EXIT_INDICATORS['tsi'](long_period=25, short_period=13, signal_period=7)))
    exit_configs.append(('TSI(25,13,5)', EXIT_INDICATORS['tsi'](long_period=25, short_period=13, signal_period=5)))
    exit_configs.append(('TSI(25,13,3)', EXIT_INDICATORS['tsi'](long_period=25, short_period=13, signal_period=3)))
    exit_configs.append(('TSI(13,7,5)', EXIT_INDICATORS['tsi'](long_period=13, short_period=7, signal_period=5)))
    exit_configs.append(('TSI(13,7,3)', EXIT_INDICATORS['tsi'](long_period=13, short_period=7, signal_period=3)))

    # 2. QQE
    exit_configs.append(('QQE(14,4.236,5)', EXIT_INDICATORS['qqe'](rsi_period=14, smooth_factor=4.236, ema_period=5)))
    exit_configs.append(('QQE(14,4.236,8)', EXIT_INDICATORS['qqe'](rsi_period=14, smooth_factor=4.236, ema_period=8)))
    exit_configs.append(('QQE(14,3.0,5)', EXIT_INDICATORS['qqe'](rsi_period=14, smooth_factor=3.0, ema_period=5)))
    exit_configs.append(('QQE(6,2.618,5)', EXIT_INDICATORS['qqe'](rsi_period=6, smooth_factor=2.618, ema_period=5)))

    # 3. Chandelier Exit (verschiedene ATR-Multiplikatoren und Perioden)
    exit_configs.append(('Chandelier(22,2.0)', EXIT_INDICATORS['chandelier'](period=22, atr_mult=2.0)))
    exit_configs.append(('Chandelier(22,3.0)', EXIT_INDICATORS['chandelier'](period=22, atr_mult=3.0)))
    exit_configs.append(('Chandelier(22,4.0)', EXIT_INDICATORS['chandelier'](period=22, atr_mult=4.0)))
    exit_configs.append(('Chandelier(14,2.0)', EXIT_INDICATORS['chandelier'](period=14, atr_mult=2.0)))
    exit_configs.append(('Chandelier(14,3.0)', EXIT_INDICATORS['chandelier'](period=14, atr_mult=3.0)))

    # 4. Heiken Ashi (2 und 3 konsekutive Kerzen)
    exit_configs.append(('HeikenAshi(2)', EXIT_INDICATORS['heiken_ashi'](consecutive=2)))
    exit_configs.append(('HeikenAshi(3)', EXIT_INDICATORS['heiken_ashi'](consecutive=3)))
    exit_configs.append(('HeikenAshi(4)', EXIT_INDICATORS['heiken_ashi'](consecutive=4)))

    # 5. CCI-Flip
    exit_configs.append(('CCI-Flip(20)', EXIT_INDICATORS['cci_flip'](period=20)))
    exit_configs.append(('CCI-Flip(14)', EXIT_INDICATORS['cci_flip'](period=14)))

    total = len(exit_configs)

    # =====================================================
    # PHASE 1: OHNE BE - Exit-Indikatoren als BE-Ersatz
    # =====================================================
    print(f'\n{"="*130}')
    print(f'  PHASE 1: OHNE BE - Exit als BE-Ersatz: {total} Configs')
    print(f'  (ALMA70, CCI20, Stoch1435, WAE, SL=0.75, TP=2.0, Pending=7d, KEIN BE, DD-Throttle, 24P, 1H)')
    print(f'{"="*130}')

    results = []

    for i, (label, exit_ind) in enumerate(exit_configs):
        print(f'  [{i+1}/{total}] {label:.<30s}', end=' ', flush=True)

        t, e, cap = backtest_with_exit(all_data, all_dates_global, exit_ind, h1_all,
                                        baseline, c1, c2, volume, use_be=False)
        m = calc_metrics(t, e, cap)
        ratio = m['cagr'] / abs(m['max_drawdown']) if m['max_drawdown'] != 0 else 0

        # Count exit indicator exits
        exit_count = sum(1 for tr in t if hasattr(tr, 'exit_reason') and tr.exit_reason == 'exit_indicator')

        results.append({
            'label': label, 'cagr': m['cagr'], 'dd': m['max_drawdown'],
            'pf': m['profit_factor'], 'ratio': ratio,
            'trades': m['total_trades'], 'wr': m['win_rate'],
            'exit_exits': exit_count,
        })
        print(f'CAGR={m["cagr"]:+.1f}% DD={m["max_drawdown"]:.1f}% PF={m["profit_factor"]:.2f} '
              f'C/D={ratio:.2f} Trades={m["total_trades"]} WR={m["win_rate"]:.1f}% '
              f'ExitHits={exit_count}')

    # =====================================================
    # Rankings
    # =====================================================
    results_pf = sorted(results, key=lambda x: x['pf'], reverse=True)
    print(f'\n{"="*130}')
    print(f'  RANKING nach PF')
    print(f'{"="*130}')
    print(f'  {"#":>3s} {"Exit":>25s} {"CAGR":>8s} {"MaxDD":>8s} {"PF":>6s} '
          f'{"C/D":>7s} {"Trades":>7s} {"WR":>6s} {"Exits":>6s}')
    print(f'  {"---":>3s} {"-"*25} {"-"*8} {"-"*8} {"-"*6} {"-"*7} {"-"*7} {"-"*6} {"-"*6}')

    for rank, r in enumerate(results_pf, 1):
        marker = ' <-- AKTUELL' if 'REF' in r['label'] else ''
        print(f'  {rank:>3d} {r["label"]:>25s} {r["cagr"]:>+7.1f}% {r["dd"]:>7.1f}% '
              f'{r["pf"]:>5.2f} {r["ratio"]:>6.2f} {r["trades"]:>7d} {r["wr"]:>5.1f}% '
              f'{r["exit_exits"]:>5d}{marker}')

    results_cd = sorted(results, key=lambda x: x['ratio'], reverse=True)
    print(f'\n{"="*130}')
    print(f'  RANKING nach C/D')
    print(f'{"="*130}')
    print(f'  {"#":>3s} {"Exit":>25s} {"CAGR":>8s} {"MaxDD":>8s} {"PF":>6s} '
          f'{"C/D":>7s} {"Trades":>7s} {"WR":>6s} {"Exits":>6s}')
    print(f'  {"---":>3s} {"-"*25} {"-"*8} {"-"*8} {"-"*6} {"-"*7} {"-"*7} {"-"*6} {"-"*6}')

    for rank, r in enumerate(results_cd, 1):
        marker = ' <-- AKTUELL' if 'REF' in r['label'] else ''
        print(f'  {rank:>3d} {r["label"]:>25s} {r["cagr"]:>+7.1f}% {r["dd"]:>7.1f}% '
              f'{r["pf"]:>5.2f} {r["ratio"]:>6.2f} {r["trades"]:>7d} {r["wr"]:>5.1f}% '
              f'{r["exit_exits"]:>5d}{marker}')

    # Best per category
    print(f'\n{"="*130}')
    print(f'  BESTE PRO KATEGORIE (nach PF)')
    print(f'{"="*130}')
    categories = {
        'Kein Exit [REF]': [r for r in results if 'REF' in r['label']],
        'TSI': [r for r in results if r['label'].startswith('TSI')],
        'QQE': [r for r in results if r['label'].startswith('QQE')],
        'Chandelier': [r for r in results if r['label'].startswith('Chand')],
        'Heiken Ashi': [r for r in results if r['label'].startswith('Heiken')],
        'CCI-Flip': [r for r in results if r['label'].startswith('CCI')],
    }

    for cat, cat_results in categories.items():
        if not cat_results:
            continue
        best = sorted(cat_results, key=lambda x: x['pf'], reverse=True)[0]
        print(f'  {cat:>15s}: {best["label"]:>25s}  PF={best["pf"]:.2f}  C/D={best["ratio"]:.2f}  '
              f'CAGR={best["cagr"]:+.1f}%  DD={best["dd"]:.1f}%  Trades={best["trades"]}')

    # =====================================================
    # PHASE 2: MIT BE - Exit on top of BE
    # =====================================================
    print(f'\n{"="*130}')
    print(f'  PHASE 2: MIT BE - Exit zusaetzlich zu BE: {total} Configs')
    print(f'  (ALMA70, CCI20, Stoch1435, WAE, SL=0.75, TP=2.0, Pending=7d, MIT BE, DD-Throttle, 24P, 1H)')
    print(f'{"="*130}')

    results_be = []

    for i, (label, exit_ind) in enumerate(exit_configs):
        print(f'  [{i+1}/{total}] {label:.<30s}', end=' ', flush=True)

        t, e, cap = backtest_with_exit(all_data, all_dates_global, exit_ind, h1_all,
                                        baseline, c1, c2, volume, use_be=True)
        m = calc_metrics(t, e, cap)
        ratio = m['cagr'] / abs(m['max_drawdown']) if m['max_drawdown'] != 0 else 0
        exit_count = sum(1 for tr in t if hasattr(tr, 'exit_reason') and tr.exit_reason == 'exit_indicator')

        results_be.append({
            'label': label, 'cagr': m['cagr'], 'dd': m['max_drawdown'],
            'pf': m['profit_factor'], 'ratio': ratio,
            'trades': m['total_trades'], 'wr': m['win_rate'],
            'exit_exits': exit_count,
        })
        print(f'CAGR={m["cagr"]:+.1f}% DD={m["max_drawdown"]:.1f}% PF={m["profit_factor"]:.2f} '
              f'C/D={ratio:.2f} Trades={m["total_trades"]} WR={m["win_rate"]:.1f}% '
              f'ExitHits={exit_count}')

    # =====================================================
    # VERGLEICH: Ohne BE vs Mit BE
    # =====================================================
    print(f'\n{"="*130}')
    print(f'  VERGLEICH: Ohne BE vs Mit BE (nach PF)')
    print(f'{"="*130}')
    print(f'  {"Exit":>25s}  {"PF(noBE)":>8s} {"C/D(noBE)":>9s} {"DD(noBE)":>8s}  |  '
          f'{"PF(+BE)":>7s} {"C/D(+BE)":>8s} {"DD(+BE)":>7s}')
    print(f'  {"-"*25}  {"-"*8} {"-"*9} {"-"*8}  |  {"-"*7} {"-"*8} {"-"*7}')

    # Sort by PF without BE
    combined = list(zip(results, results_be))
    combined.sort(key=lambda x: x[0]['pf'], reverse=True)

    for r_no, r_be in combined:
        print(f'  {r_no["label"]:>25s}  {r_no["pf"]:>7.2f}  {r_no["ratio"]:>8.2f}  {r_no["dd"]:>7.1f}%  |  '
              f'{r_be["pf"]:>6.2f}  {r_be["ratio"]:>7.2f}  {r_be["dd"]:>6.1f}%')

    elapsed = (datetime.now() - t0).total_seconds()
    print(f'\n  Gesamtzeit: {elapsed:.0f}s')
