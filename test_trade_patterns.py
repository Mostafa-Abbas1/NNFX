"""
Trade Pattern Analyse & Risk-Anpassung
=======================================
Analysiert Trade-Sequenzen auf Muster:
1. Streak-Analyse (consecutive W/L)
2. Bedingte Win-Rate nach N vorherigen Losses/Wins
3. Transition-Matrix (W->W, W->L, L->W, L->L)
4. Simulation von Risk-Anpassungsregeln basierend auf Mustern
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np
from datetime import datetime
from collections import Counter, defaultdict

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
DD_THRESHOLDS = [(-0.15, 0.75), (-0.25, 0.50), (-0.40, 0.25)]
BE_TRIGGER = 0.10
BE_BUFFER = 0.05
BE_START = 6
BE_END = 24


def run_baseline_backtest(prepared, date_idx_maps, all_dates_global, h1_all):
    """Standard backtest - returns list of trades in chronological order."""
    capital = config.INITIAL_CAPITAL
    peak_equity = capital
    ts = pd.Timestamp('2010-01-01')
    te = pd.Timestamp('2025-12-31')
    trades = []
    open_t = {}
    pending = {}
    eq = []

    volume_ind = VOLUME_INDICATORS['wae']()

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


def classify_trade(trade):
    """Classify trade as W (win), L (loss), or BE (breakeven)."""
    pnl = trade.total_pnl_percent
    if pnl > 0.001:
        return 'W'
    elif pnl < -0.001:
        return 'L'
    else:
        return 'BE'


def analyze_patterns(trades):
    """Comprehensive pattern analysis on trade sequence."""
    # Sort by close date
    sorted_trades = sorted(trades, key=lambda t: t.exit_date if t.exit_date else t.entry_date)
    outcomes = [classify_trade(t) for t in sorted_trades]
    pnls = [t.total_pnl_percent for t in sorted_trades]
    n = len(outcomes)

    print(f'\n{"="*100}')
    print(f'  1. GRUNDSTATISTIKEN')
    print(f'{"="*100}')
    counts = Counter(outcomes)
    print(f'  Total Trades: {n}')
    print(f'  Wins:   {counts["W"]:>5d} ({counts["W"]/n*100:.1f}%)')
    print(f'  Losses: {counts["L"]:>5d} ({counts["L"]/n*100:.1f}%)')
    print(f'  BE:     {counts["BE"]:>5d} ({counts["BE"]/n*100:.1f}%)')
    avg_win = np.mean([p for p, o in zip(pnls, outcomes) if o == 'W']) if counts['W'] > 0 else 0
    avg_loss = np.mean([p for p, o in zip(pnls, outcomes) if o == 'L']) if counts['L'] > 0 else 0
    print(f'  Avg Win:  {avg_win*100:+.3f}%')
    print(f'  Avg Loss: {avg_loss*100:+.3f}%')
    print(f'  Avg W/L Ratio: {abs(avg_win/avg_loss):.2f}x' if avg_loss != 0 else '')

    # === 2. STREAK ANALYSE ===
    print(f'\n{"="*100}')
    print(f'  2. STREAK ANALYSE (aufeinanderfolgende W oder L)')
    print(f'{"="*100}')

    # Count streaks
    win_streaks = []
    loss_streaks = []
    current_type = None
    current_len = 0
    for o in outcomes:
        if o == current_type:
            current_len += 1
        else:
            if current_type == 'W' and current_len > 0:
                win_streaks.append(current_len)
            elif current_type == 'L' and current_len > 0:
                loss_streaks.append(current_len)
            current_type = o
            current_len = 1
    if current_type == 'W':
        win_streaks.append(current_len)
    elif current_type == 'L':
        loss_streaks.append(current_len)

    print(f'\n  Win-Streaks:')
    ws_counter = Counter(win_streaks)
    for length in sorted(ws_counter.keys()):
        print(f'    {length}x Win:  {ws_counter[length]:>4d} mal')
    if win_streaks:
        print(f'    Max Win-Streak:  {max(win_streaks)}')
        print(f'    Avg Win-Streak:  {np.mean(win_streaks):.1f}')

    print(f'\n  Loss-Streaks:')
    ls_counter = Counter(loss_streaks)
    for length in sorted(ls_counter.keys()):
        print(f'    {length}x Loss: {ls_counter[length]:>4d} mal')
    if loss_streaks:
        print(f'    Max Loss-Streak: {max(loss_streaks)}')
        print(f'    Avg Loss-Streak: {np.mean(loss_streaks):.1f}')

    # === 3. BEDINGTE WIN-RATE ===
    print(f'\n{"="*100}')
    print(f'  3. BEDINGTE WIN-RATE (WR nach N vorherigen Losses/Wins)')
    print(f'{"="*100}')

    # After N consecutive losses, what is WR of next trade?
    print(f'\n  Nach N aufeinanderfolgenden LOSSES:')
    print(f'  {"N Losses":>10s} {"Naechster W":>12s} {"Naechster L":>12s} {"Naechster BE":>12s} {"WR":>8s} {"Gesamt":>8s}')
    print(f'  {"-"*10} {"-"*12} {"-"*12} {"-"*12} {"-"*8} {"-"*8}')

    for n_prev in range(1, 16):
        next_w = 0
        next_l = 0
        next_be = 0
        for i in range(n_prev, n):
            # Check if previous n_prev trades were all losses
            if all(outcomes[i-j-1] == 'L' for j in range(n_prev)):
                # And the one before (if exists) was NOT a loss (to get exactly n_prev)
                if i - n_prev - 1 >= 0 and outcomes[i - n_prev - 1] == 'L' and n_prev < 15:
                    continue  # This is part of a longer streak
                if outcomes[i] == 'W':
                    next_w += 1
                elif outcomes[i] == 'L':
                    next_l += 1
                else:
                    next_be += 1
        total = next_w + next_l + next_be
        if total > 0:
            wr = next_w / total * 100
            print(f'  {n_prev:>10d} {next_w:>12d} {next_l:>12d} {next_be:>12d} {wr:>7.1f}% {total:>8d}')

    # After N consecutive losses (AT LEAST, not exactly)
    print(f'\n  Nach MINDESTENS N aufeinanderfolgenden LOSSES:')
    print(f'  {">=N Losses":>10s} {"Naechster W":>12s} {"Naechster L":>12s} {"Naechster BE":>12s} {"WR":>8s} {"Gesamt":>8s}')
    print(f'  {"-"*10} {"-"*12} {"-"*12} {"-"*12} {"-"*8} {"-"*8}')

    for n_prev in range(1, 16):
        next_w = 0
        next_l = 0
        next_be = 0
        for i in range(n_prev, n):
            if all(outcomes[i-j-1] == 'L' for j in range(n_prev)):
                if outcomes[i] == 'W':
                    next_w += 1
                elif outcomes[i] == 'L':
                    next_l += 1
                else:
                    next_be += 1
        total = next_w + next_l + next_be
        if total > 0:
            wr = next_w / total * 100
            print(f'  {n_prev:>10d} {next_w:>12d} {next_l:>12d} {next_be:>12d} {wr:>7.1f}% {total:>8d}')

    # After N consecutive wins
    print(f'\n  Nach MINDESTENS N aufeinanderfolgenden WINS:')
    print(f'  {">=N Wins":>10s} {"Naechster W":>12s} {"Naechster L":>12s} {"Naechster BE":>12s} {"WR":>8s} {"Gesamt":>8s}')
    print(f'  {"-"*10} {"-"*12} {"-"*12} {"-"*12} {"-"*8} {"-"*8}')

    for n_prev in range(1, 8):
        next_w = 0
        next_l = 0
        next_be = 0
        for i in range(n_prev, n):
            if all(outcomes[i-j-1] == 'W' for j in range(n_prev)):
                if outcomes[i] == 'W':
                    next_w += 1
                elif outcomes[i] == 'L':
                    next_l += 1
                else:
                    next_be += 1
        total = next_w + next_l + next_be
        if total > 0:
            wr = next_w / total * 100
            print(f'  {n_prev:>10d} {next_w:>12d} {next_l:>12d} {next_be:>12d} {wr:>7.1f}% {total:>8d}')

    # === 4. TRANSITION MATRIX ===
    print(f'\n{"="*100}')
    print(f'  4. TRANSITION MATRIX')
    print(f'{"="*100}')

    transitions = defaultdict(int)
    for i in range(1, n):
        key = f'{outcomes[i-1]}->{outcomes[i]}'
        transitions[key] += 1

    print(f'\n  Von -> Nach:')
    for from_state in ['W', 'L', 'BE']:
        total_from = sum(transitions[f'{from_state}->{to}'] for to in ['W', 'L', 'BE'])
        if total_from == 0:
            continue
        print(f'    {from_state} -> ', end='')
        for to_state in ['W', 'L', 'BE']:
            cnt = transitions[f'{from_state}->{to_state}']
            pct = cnt / total_from * 100
            print(f'{to_state}:{cnt}({pct:.1f}%)  ', end='')
        print()

    # === 5. MUSTER-BASIERTE WIN-RATE (letzte 2-3 Trades) ===
    print(f'\n{"="*100}')
    print(f'  5. MUSTER-BASIERTE WIN-RATE (Sequenzen)')
    print(f'{"="*100}')

    # 2-trade patterns
    print(f'\n  2-Trade Muster -> naechster Trade:')
    print(f'  {"Muster":>8s} {"->W":>6s} {"->L":>6s} {"->BE":>6s} {"WR":>7s} {"N":>5s}')
    print(f'  {"-"*8} {"-"*6} {"-"*6} {"-"*6} {"-"*7} {"-"*5}')

    for p1 in ['W', 'L', 'BE']:
        for p2 in ['W', 'L', 'BE']:
            pattern = f'{p1}{p2}'
            next_counts = {'W': 0, 'L': 0, 'BE': 0}
            for i in range(2, n):
                if outcomes[i-2] == p1 and outcomes[i-1] == p2:
                    next_counts[outcomes[i]] += 1
            total = sum(next_counts.values())
            if total >= 5:
                wr = next_counts['W'] / total * 100
                print(f'  {pattern:>8s} {next_counts["W"]:>6d} {next_counts["L"]:>6d} '
                      f'{next_counts["BE"]:>6d} {wr:>6.1f}% {total:>5d}')

    # 3-trade patterns (only meaningful ones)
    print(f'\n  3-Trade Muster -> naechster Trade (nur N>=5):')
    print(f'  {"Muster":>8s} {"->W":>6s} {"->L":>6s} {"->BE":>6s} {"WR":>7s} {"N":>5s}')
    print(f'  {"-"*8} {"-"*6} {"-"*6} {"-"*6} {"-"*7} {"-"*5}')

    for p1 in ['W', 'L', 'BE']:
        for p2 in ['W', 'L', 'BE']:
            for p3 in ['W', 'L', 'BE']:
                pattern = f'{p1}{p2}{p3}'
                next_counts = {'W': 0, 'L': 0, 'BE': 0}
                for i in range(3, n):
                    if outcomes[i-3] == p1 and outcomes[i-2] == p2 and outcomes[i-1] == p3:
                        next_counts[outcomes[i]] += 1
                total = sum(next_counts.values())
                if total >= 5:
                    wr = next_counts['W'] / total * 100
                    print(f'  {pattern:>8s} {next_counts["W"]:>6d} {next_counts["L"]:>6d} '
                          f'{next_counts["BE"]:>6d} {wr:>6.1f}% {total:>5d}')

    # === 6. ERWARTUNGSWERT nach Streak-Laenge ===
    print(f'\n{"="*100}')
    print(f'  6. ERWARTUNGSWERT (avg PnL%) nach vorheriger Loss-Streak')
    print(f'{"="*100}')

    print(f'\n  {"Streak":>8s} {"Avg PnL naechster":>18s} {"Median PnL":>12s} {"N":>5s}')
    print(f'  {"-"*8} {"-"*18} {"-"*12} {"-"*5}')

    for streak_len in range(0, 16):
        next_pnls = []
        for i in range(streak_len, n):
            if streak_len == 0:
                # No prior loss streak requirement
                next_pnls.append(pnls[i])
            else:
                if all(outcomes[i-j-1] == 'L' for j in range(streak_len)):
                    if streak_len == 0 or i - streak_len - 1 < 0 or outcomes[i - streak_len - 1] != 'L':
                        next_pnls.append(pnls[i])
        if len(next_pnls) >= 3:
            avg = np.mean(next_pnls) * 100
            med = np.median(next_pnls) * 100
            label = f'{streak_len}L' if streak_len > 0 else 'Alle'
            print(f'  {label:>8s} {avg:>+17.4f}% {med:>+11.4f}% {len(next_pnls):>5d}')

    # === 7. PER-PAIR PATTERN (ist es pair-spezifisch?) ===
    print(f'\n{"="*100}')
    print(f'  7. PER-PAIR WIN-RATE nach Loss-Streak (>=3 Losses)')
    print(f'{"="*100}')

    pair_trades = defaultdict(list)
    for t in sorted_trades:
        pair_trades[t.pair].append(classify_trade(t))

    print(f'\n  {"Pair":>8s} {"Base WR":>8s} {"WR nach 3L":>11s} {"N(3L)":>6s} {"WR nach 5L":>11s} {"N(5L)":>6s}')
    print(f'  {"-"*8} {"-"*8} {"-"*11} {"-"*6} {"-"*11} {"-"*6}')

    for pair in sorted(ACTIVE_PAIRS):
        po = pair_trades.get(pair, [])
        if len(po) < 10:
            continue
        base_wr = sum(1 for o in po if o == 'W') / len(po) * 100

        # WR after 3 consecutive losses
        w3, t3 = 0, 0
        for i in range(3, len(po)):
            if all(po[i-j-1] == 'L' for j in range(3)):
                t3 += 1
                if po[i] == 'W':
                    w3 += 1
        wr3 = f'{w3/t3*100:.1f}%' if t3 > 0 else '-'
        n3 = str(t3) if t3 > 0 else '-'

        # WR after 5 consecutive losses
        w5, t5 = 0, 0
        for i in range(5, len(po)):
            if all(po[i-j-1] == 'L' for j in range(5)):
                t5 += 1
                if po[i] == 'W':
                    w5 += 1
        wr5 = f'{w5/t5*100:.1f}%' if t5 > 0 else '-'
        n5 = str(t5) if t5 > 0 else '-'

        print(f'  {pair:>8s} {base_wr:>7.1f}% {wr3:>11s} {n3:>6s} {wr5:>11s} {n5:>6s}')

    return outcomes, pnls, sorted_trades


def simulate_risk_rules(outcomes, pnls):
    """Simulate various risk adjustment rules."""
    print(f'\n{"="*100}')
    print(f'  8. SIMULATION: RISK-ANPASSUNG BASIEREND AUF MUSTERN')
    print(f'{"="*100}')
    print(f'  Basis: 2% Risk, DD-Throttle. Simulation aendert nur das Basis-Risk.')
    print(f'  PnL wird proportional zum Risk skaliert.')

    n = len(outcomes)

    rules = [
        ('Baseline (2% flat)', lambda i, outs: 0.02),
        # After losses, increase risk (expecting win)
        ('Nach 3L -> 3%', lambda i, outs: 0.03 if i >= 3 and all(outs[i-j-1] == 'L' for j in range(3)) else 0.02),
        ('Nach 5L -> 3%', lambda i, outs: 0.03 if i >= 5 and all(outs[i-j-1] == 'L' for j in range(5)) else 0.02),
        ('Nach 7L -> 3%', lambda i, outs: 0.03 if i >= 7 and all(outs[i-j-1] == 'L' for j in range(7)) else 0.02),
        ('Nach 3L -> 4%', lambda i, outs: 0.04 if i >= 3 and all(outs[i-j-1] == 'L' for j in range(3)) else 0.02),
        # After losses, decrease risk (protect capital)
        ('Nach 3L -> 1%', lambda i, outs: 0.01 if i >= 3 and all(outs[i-j-1] == 'L' for j in range(3)) else 0.02),
        ('Nach 5L -> 1%', lambda i, outs: 0.01 if i >= 5 and all(outs[i-j-1] == 'L' for j in range(5)) else 0.02),
        # After win, decrease risk (expecting loss)
        ('Nach 1W -> 1%', lambda i, outs: 0.01 if i >= 1 and outs[i-1] == 'W' else 0.02),
        ('Nach 1W -> 1.5%', lambda i, outs: 0.015 if i >= 1 and outs[i-1] == 'W' else 0.02),
        # After win, increase risk (momentum)
        ('Nach 1W -> 3%', lambda i, outs: 0.03 if i >= 1 and outs[i-1] == 'W' else 0.02),
        ('Nach 2W -> 3%', lambda i, outs: 0.03 if i >= 2 and all(outs[i-j-1] == 'W' for j in range(2)) else 0.02),
        # Graduated: more losses = higher risk
        ('Graduated up', lambda i, outs: (
            0.04 if i >= 7 and all(outs[i-j-1] == 'L' for j in range(7)) else
            0.03 if i >= 5 and all(outs[i-j-1] == 'L' for j in range(5)) else
            0.025 if i >= 3 and all(outs[i-j-1] == 'L' for j in range(3)) else 0.02)),
        # Graduated: more losses = lower risk
        ('Graduated down', lambda i, outs: (
            0.005 if i >= 7 and all(outs[i-j-1] == 'L' for j in range(7)) else
            0.01 if i >= 5 and all(outs[i-j-1] == 'L' for j in range(5)) else
            0.015 if i >= 3 and all(outs[i-j-1] == 'L' for j in range(3)) else 0.02)),
        # Anti-Martingale: increase after win, reset after loss
        ('Anti-Martingale', lambda i, outs: (
            0.03 if i >= 1 and outs[i-1] == 'W' else 0.02)),
    ]

    print(f'\n  {"Regel":>25s} {"Endkapital":>12s} {"vs Base":>10s} {"CAGR":>8s} {"MaxDD":>8s}')
    print(f'  {"-"*25} {"-"*12} {"-"*10} {"-"*8} {"-"*8}')

    base_result = None

    for label, rule_fn in rules:
        capital = 10000.0
        peak = capital
        max_dd = 0

        for i in range(n):
            risk = rule_fn(i, outcomes)
            # Apply DD throttle
            dd_pct = (capital - peak) / peak if peak > 0 else 0
            for dd_level, risk_scale in DD_THRESHOLDS:
                if dd_pct < dd_level:
                    risk = risk * risk_scale
                    break

            # Scale PnL proportionally: original pnl was at original risk
            # We need to adjust: new_pnl = pnl * (new_risk / original_risk_used)
            # But we don't know original risk per trade here, so we use raw R-multiple approach
            # pnl = risk * R where R is the R-multiple
            original_risk = 0.02  # base
            if pnls[i] != 0 and original_risk != 0:
                r_multiple = pnls[i] / original_risk  # approximate R-multiple
                new_pnl = risk * r_multiple
            else:
                new_pnl = 0

            capital += capital * new_pnl
            if capital > peak:
                peak = capital
            dd = (capital - peak) / peak
            if dd < max_dd:
                max_dd = dd

        years = 15.0
        cagr = ((capital / 10000) ** (1 / years) - 1) * 100

        if base_result is None:
            base_result = capital

        vs_base = (capital / base_result - 1) * 100
        print(f'  {label:>25s} {capital:>11,.0f} {vs_base:>+9.1f}% {cagr:>+7.1f}% {max_dd*100:>7.1f}%')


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

    print('Fuehre Backtest durch...')
    trades, eq, cap = run_baseline_backtest(prepared, date_idx_maps, all_dates_global, h1_all)
    print(f'  {len(trades)} Trades generiert')

    outcomes, pnls, sorted_trades = analyze_patterns(trades)
    simulate_risk_rules(outcomes, pnls)

    elapsed = (datetime.now() - t0).total_seconds()
    print(f'\n  Gesamtzeit: {elapsed:.0f}s')
