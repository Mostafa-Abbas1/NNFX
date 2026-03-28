"""
Win-basierte Risk-Anpassung - Detailtest
==========================================
Testet verschiedene Kombinationen von:
1. Basis-Risk (1% vs 2%)
2. Erhoehtes Risk nach Win (2.5%, 3%, 3.5%, 4%)
3. Dauer: naechster Trade, naechste 2, naechste 3, bis Loss
4. Reset: nach 1 Loss, nach 2 Losses
5. BE als Loss oder nicht

Voller Backtest (nicht Simulation), damit DD-Throttle korrekt greift.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np
from datetime import datetime
from collections import defaultdict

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
PENDING_WINDOW = 7
DD_THRESHOLDS = [(-0.15, 0.75), (-0.25, 0.50), (-0.40, 0.25)]
BE_TRIGGER = 0.10
BE_BUFFER = 0.05
BE_START = 6
BE_END = 24


def backtest_win_risk(prepared, date_idx_maps, all_dates_global, h1_all,
                      base_risk, boosted_risk, boost_duration, reset_after_n_losses,
                      be_counts_as_loss):
    """
    Backtest mit win-basierter Risk-Anpassung.

    base_risk: normales Risk (z.B. 0.02 oder 0.01)
    boosted_risk: erhoehtes Risk nach Win (z.B. 0.03)
    boost_duration: wie viele Trades erhoehtes Risk gilt
                    0 = bis zum naechsten Loss (unlimited)
                    1 = nur naechster Trade
                    2 = naechste 2 Trades
                    etc.
    reset_after_n_losses: nach wie vielen Losses zurueck auf base_risk
                          1 = sofort nach 1 Loss
                          2 = erst nach 2 Losses
    be_counts_as_loss: True = BE zaehlt als Loss fuer Reset
    """
    capital = config.INITIAL_CAPITAL
    peak_equity = capital
    ts = pd.Timestamp('2010-01-01')
    te = pd.Timestamp('2025-12-31')
    trades = []
    eq = []
    open_t = {}
    pending = {}

    # Risk state tracking
    is_boosted = False
    boost_trades_remaining = 0
    consecutive_losses = 0  # for reset logic

    volume_ind = VOLUME_INDICATORS['wae']()

    def get_current_base_risk():
        if is_boosted:
            return boosted_risk
        return base_risk

    def apply_dd_throttle(risk_val):
        dd = (capital - peak_equity) / peak_equity if peak_equity > 0 else 0
        for dd_level, risk_scale in DD_THRESHOLDS:
            if dd < dd_level:
                return risk_val * risk_scale
        return risk_val

    # We need to track when trades close to update risk state
    # Process trade closures and update state
    closed_this_day = []

    for date in all_dates_global:
        if date < ts or date > te:
            continue

        closed_this_day.clear()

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
                                closed_this_day.append(trade)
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
                                closed_this_day.append(trade)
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
                                        closed_this_day.append(trade)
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
                                        closed_this_day.append(trade)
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
                            closed_this_day.append(trade)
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
                            closed_this_day.append(trade)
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
                                closed_this_day.append(trade)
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
                                closed_this_day.append(trade)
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
                            closed_this_day.append(trade)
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
                            closed_this_day.append(trade)
                            del open_t[pair]
                            continue
                        ns = close_price + cur_atr * 2.0
                        if ns < trade.current_sl:
                            trade.current_sl = ns

        # Update risk state based on closed trades
        for ct in closed_this_day:
            pnl = ct.total_pnl_percent
            is_win = pnl > 0.001
            is_be = abs(pnl) <= 0.001
            is_loss = pnl < -0.001

            if is_win:
                # Activate boost
                is_boosted = True
                consecutive_losses = 0
                if boost_duration > 0:
                    boost_trades_remaining = boost_duration
                else:
                    boost_trades_remaining = 999999  # unlimited until loss
            elif is_loss or (is_be and be_counts_as_loss):
                consecutive_losses += 1
                if consecutive_losses >= reset_after_n_losses:
                    is_boosted = False
                    boost_trades_remaining = 0
                    consecutive_losses = 0
            # BE not counting as loss: don't change state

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

            current_risk = apply_dd_throttle(get_current_base_risk())
            sl = cp - atr * SL_ATR if p_dir == Signal.LONG else cp + atr * SL_ATR
            trade = Trade(pair=pair, entry_date=date, entry_price=cp,
                          direction=p_dir, initial_sl=sl, atr_at_entry=atr)
            trade.risk_used = current_risk
            open_t[pair] = trade
            del pending[pair]

            # Decrement boost counter
            if is_boosted and boost_duration > 0:
                boost_trades_remaining -= 1
                if boost_trades_remaining <= 0:
                    is_boosted = False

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

    # =====================================================
    # Configs: (label, base_risk, boosted_risk, boost_duration, reset_after, be_as_loss)
    # boost_duration: 0=unlimited (until loss), 1=next trade, 2=next 2, etc.
    # =====================================================
    configs = []

    # --- REFERENZEN ---
    configs.append(('2% flat [AKTUELL]', 0.02, 0.02, 1, 1, True))
    configs.append(('1% flat', 0.01, 0.01, 1, 1, True))

    # --- BASIS 2%, VERSCHIEDENE BOOST-LEVELS ---
    # Dauer: bis Loss (dur=0), Reset nach 1 Loss
    for boost in [0.025, 0.03, 0.035, 0.04]:
        configs.append((f'2%->{ boost*100:.1f}% bisL R1 BE=L', 0.02, boost, 0, 1, True))
        configs.append((f'2%->{ boost*100:.1f}% bisL R1 BE!=L', 0.02, boost, 0, 1, False))

    # Dauer: nur naechster Trade
    for boost in [0.025, 0.03, 0.035, 0.04]:
        configs.append((f'2%->{boost*100:.1f}% nur1 R1 BE=L', 0.02, boost, 1, 1, True))

    # Dauer: naechste 2 Trades
    for boost in [0.025, 0.03, 0.035, 0.04]:
        configs.append((f'2%->{boost*100:.1f}% nur2 R1 BE=L', 0.02, boost, 2, 1, True))

    # Dauer: naechste 3 Trades
    for boost in [0.03, 0.04]:
        configs.append((f'2%->{boost*100:.1f}% nur3 R1 BE=L', 0.02, boost, 3, 1, True))

    # Reset nach 2 Losses statt 1
    for boost in [0.03, 0.04]:
        configs.append((f'2%->{boost*100:.1f}% bisL R2 BE=L', 0.02, boost, 0, 2, True))
        configs.append((f'2%->{boost*100:.1f}% bisL R2 BE!=L', 0.02, boost, 0, 2, False))

    # --- BASIS 1%, BOOST NACH WIN ---
    for boost in [0.02, 0.025, 0.03, 0.035, 0.04]:
        configs.append((f'1%->{boost*100:.1f}% bisL R1 BE=L', 0.01, boost, 0, 1, True))
        configs.append((f'1%->{boost*100:.1f}% bisL R1 BE!=L', 0.01, boost, 0, 1, False))

    # 1% mit nur naechster Trade
    for boost in [0.02, 0.03, 0.04]:
        configs.append((f'1%->{boost*100:.1f}% nur1 R1 BE=L', 0.01, boost, 1, 1, True))

    # 1% mit naechste 2 Trades
    for boost in [0.02, 0.03, 0.04]:
        configs.append((f'1%->{boost*100:.1f}% nur2 R1 BE=L', 0.01, boost, 2, 1, True))

    total = len(configs)
    print(f'\n{"="*130}')
    print(f'  WIN-BASIERTE RISK-ANPASSUNG: {total} Configs')
    print(f'  bisL=bis Loss, nur1/2/3=naechste N Trades, R1/R2=Reset nach N Losses, BE=L/!=L')
    print(f'{"="*130}')

    results = []

    for i, (label, br, bst, dur, rst, bel) in enumerate(configs):
        print(f'  [{i+1}/{total}] {label:.<45s}', end=' ', flush=True)

        t, e, cap = backtest_win_risk(prepared, date_idx_maps, all_dates_global, h1_all,
                                       br, bst, dur, rst, bel)
        m = calc_metrics(t, e, cap)
        ratio = m['cagr'] / abs(m['max_drawdown']) if m['max_drawdown'] != 0 else 0

        results.append({
            'label': label, 'base': br, 'boost': bst, 'dur': dur, 'reset': rst, 'be_loss': bel,
            'cagr': m['cagr'], 'dd': m['max_drawdown'],
            'pf': m['profit_factor'], 'ratio': ratio,
            'trades': m['total_trades'], 'wr': m['win_rate'],
            'endcap': cap,
        })
        marker = ' <-- AKTUELL' if label == '2% flat [AKTUELL]' else ''
        print(f'CAGR={m["cagr"]:+.1f}% DD={m["max_drawdown"]:.1f}% PF={m["profit_factor"]:.2f} '
              f'C/D={ratio:.2f} Trades={m["total_trades"]} WR={m["win_rate"]:.1f}%{marker}')

    # === RANKING nach C/D ===
    results_cd = sorted(results, key=lambda x: x['ratio'], reverse=True)
    print(f'\n{"="*130}')
    print(f'  TOP 20 RANKING nach C/D')
    print(f'{"="*130}')
    print(f'  {"#":>3s} {"Config":>45s} {"CAGR":>8s} {"MaxDD":>8s} {"PF":>6s} '
          f'{"C/D":>7s} {"Trades":>7s} {"WR":>6s}')
    print(f'  {"---":>3s} {"-"*45} {"-"*8} {"-"*8} {"-"*6} {"-"*7} {"-"*7} {"-"*6}')

    for rank, r in enumerate(results_cd[:20], 1):
        marker = ' <--' if r['label'] == '2% flat [AKTUELL]' else ''
        print(f'  {rank:>3d} {r["label"]:>45s} {r["cagr"]:>+7.1f}% {r["dd"]:>7.1f}% '
              f'{r["pf"]:>5.2f} {r["ratio"]:>6.2f} {r["trades"]:>7d} {r["wr"]:>5.1f}%{marker}')

    # === RANKING nach CAGR ===
    results_cagr = sorted(results, key=lambda x: x['cagr'], reverse=True)
    print(f'\n{"="*130}')
    print(f'  TOP 20 RANKING nach CAGR')
    print(f'{"="*130}')
    print(f'  {"#":>3s} {"Config":>45s} {"CAGR":>8s} {"MaxDD":>8s} {"PF":>6s} '
          f'{"C/D":>7s} {"Trades":>7s} {"WR":>6s}')
    print(f'  {"---":>3s} {"-"*45} {"-"*8} {"-"*8} {"-"*6} {"-"*7} {"-"*7} {"-"*6}')

    for rank, r in enumerate(results_cagr[:20], 1):
        marker = ' <--' if r['label'] == '2% flat [AKTUELL]' else ''
        print(f'  {rank:>3d} {r["label"]:>45s} {r["cagr"]:>+7.1f}% {r["dd"]:>7.1f}% '
              f'{r["pf"]:>5.2f} {r["ratio"]:>6.2f} {r["trades"]:>7d} {r["wr"]:>5.1f}%{marker}')

    # === RANKING nach PF ===
    results_pf = sorted(results, key=lambda x: x['pf'], reverse=True)
    print(f'\n{"="*130}')
    print(f'  TOP 10 RANKING nach PF')
    print(f'{"="*130}')
    print(f'  {"#":>3s} {"Config":>45s} {"CAGR":>8s} {"MaxDD":>8s} {"PF":>6s} '
          f'{"C/D":>7s} {"Trades":>7s} {"WR":>6s}')
    print(f'  {"---":>3s} {"-"*45} {"-"*8} {"-"*8} {"-"*6} {"-"*7} {"-"*7} {"-"*6}')

    for rank, r in enumerate(results_pf[:10], 1):
        marker = ' <--' if r['label'] == '2% flat [AKTUELL]' else ''
        print(f'  {rank:>3d} {r["label"]:>45s} {r["cagr"]:>+7.1f}% {r["dd"]:>7.1f}% '
              f'{r["pf"]:>5.2f} {r["ratio"]:>6.2f} {r["trades"]:>7d} {r["wr"]:>5.1f}%{marker}')

    # === Basis 1% vs 2% Vergleich ===
    print(f'\n{"="*130}')
    print(f'  VERGLEICH: Beste 1%-Basis vs Beste 2%-Basis vs Aktuell')
    print(f'{"="*130}')
    best_1 = max([r for r in results if r['base'] == 0.01], key=lambda x: x['ratio'])
    best_2 = max([r for r in results if r['base'] == 0.02 and r['boost'] > 0.02], key=lambda x: x['ratio'])
    aktuell = [r for r in results if r['label'] == '2% flat [AKTUELL]'][0]

    for label_tag, r in [('Aktuell', aktuell), ('Beste 2%-Basis', best_2), ('Beste 1%-Basis', best_1)]:
        print(f'  {label_tag:>16s}: {r["label"]:>45s}')
        print(f'  {"":>16s}  CAGR={r["cagr"]:+.1f}% DD={r["dd"]:.1f}% PF={r["pf"]:.2f} C/D={r["ratio"]:.2f}')

    elapsed = (datetime.now() - t0).total_seconds()
    print(f'\n  Gesamtzeit: {elapsed:.0f}s')
