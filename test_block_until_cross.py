"""
Test: Block bis ALMA Cross statt virtuelles Trailing nach TP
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
from current_strategy_summary import Trade, TradeState, _close_trade
from test_rsi_confirmation import calc_metrics
from test_baseline_fair_comparison import load_1h_with_hours, ALL_PAIRS, ACTIVE_PAIRS
from test_news_filter import load_news_calendar, build_blocked_dates, backtest_news_filter, is_blocked
import config


def backtest_block_until_cross(prepared, date_idx_maps, all_dates_global, h1_all, blocked_dates):
    """Nach TP: Paar blockiert bis neuer ALMA Cross. Kein virtueller Trailing."""
    capital = config.INITIAL_CAPITAL
    ts = pd.Timestamp('2010-01-01')
    te = pd.Timestamp('2025-12-31')
    trades = []
    eq = []
    open_t = {}
    pending = {}
    blocked_pairs = set()
    risk = 0.02
    max_dist = 3.0
    pending_window = 7
    BE_TRIGGER = 0.10
    BE_BUFFER = 0.05
    BE_START = 6
    BE_END = 24
    volume_ind = VOLUME_INDICATORS['wae']()

    for date in all_dates_global:
        if date < ts or date > te:
            continue

        # MANAGE OPEN TRADES
        for pair in list(open_t.keys()):
            dim = date_idx_maps.get(pair, {})
            if date not in dim:
                continue
            idx = dim[date]
            df = prepared[pair]
            trade = open_t[pair]
            atr_e = trade.atr_at_entry
            h1 = h1_all.get(pair, {}).get(date)

            if trade.state != TradeState.OPEN:
                continue

            if h1 is not None:
                h_highs, h_lows, h_closes, h_hours = h1
                trade_closed = False
                for ci in range(len(h_highs)):
                    hh = h_highs[ci]
                    hl = h_lows[ci]
                    hour = h_hours[ci]
                    be_allowed = BE_START <= hour < BE_END

                    if trade.direction == Signal.LONG:
                        # SL hit
                        if hl <= trade.current_sl:
                            _close_trade(trade, date, trade.current_sl, 'stop_loss', risk)
                            capital += capital * trade.total_pnl_percent
                            trades.append(trade)
                            del open_t[pair]
                            trade_closed = True
                            break
                        # TP hit -> close + block
                        tp = trade.entry_price + atr_e * 2.0
                        if hh >= tp:
                            sl_d = abs(trade.entry_price - trade.initial_sl)
                            r = (tp - trade.entry_price) / sl_d if sl_d > 0 else 0
                            trade.total_pnl_percent = risk * r
                            trade.exit_date = date
                            trade.exit_price = tp
                            trade.exit_reason = 'take_profit'
                            capital += capital * trade.total_pnl_percent
                            trades.append(trade)
                            del open_t[pair]
                            blocked_pairs.add(pair)
                            trade_closed = True
                            break
                        # BE
                        be_sl_target = trade.entry_price - BE_BUFFER * atr_e
                        if be_allowed and trade.current_sl < be_sl_target:
                            if hh >= trade.entry_price + BE_TRIGGER * atr_e:
                                trade.current_sl = be_sl_target
                    else:
                        if hh >= trade.current_sl:
                            _close_trade(trade, date, trade.current_sl, 'stop_loss', risk)
                            capital += capital * trade.total_pnl_percent
                            trades.append(trade)
                            del open_t[pair]
                            trade_closed = True
                            break
                        tp = trade.entry_price - atr_e * 2.0
                        if hl <= tp:
                            sl_d = abs(trade.entry_price - trade.initial_sl)
                            r = (trade.entry_price - tp) / sl_d if sl_d > 0 else 0
                            trade.total_pnl_percent = risk * r
                            trade.exit_date = date
                            trade.exit_price = tp
                            trade.exit_reason = 'take_profit'
                            capital += capital * trade.total_pnl_percent
                            trades.append(trade)
                            del open_t[pair]
                            blocked_pairs.add(pair)
                            trade_closed = True
                            break
                        be_sl_target = trade.entry_price + BE_BUFFER * atr_e
                        if be_allowed and trade.current_sl > be_sl_target:
                            if hl <= trade.entry_price - BE_TRIGGER * atr_e:
                                trade.current_sl = be_sl_target
                if trade_closed:
                    continue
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
                    tp = trade.entry_price + atr_e * 2.0
                    if high >= tp:
                        sl_d = abs(trade.entry_price - trade.initial_sl)
                        r = (tp - trade.entry_price) / sl_d if sl_d > 0 else 0
                        trade.total_pnl_percent = risk * r
                        trade.exit_date = date
                        trade.exit_price = tp
                        trade.exit_reason = 'take_profit'
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        blocked_pairs.add(pair)
                        continue
                else:
                    if high >= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, 'stop_loss', risk)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue
                    tp = trade.entry_price - atr_e * 2.0
                    if low <= tp:
                        sl_d = abs(trade.entry_price - trade.initial_sl)
                        r = (trade.entry_price - tp) / sl_d if sl_d > 0 else 0
                        trade.total_pnl_percent = risk * r
                        trade.exit_date = date
                        trade.exit_price = tp
                        trade.exit_reason = 'take_profit'
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        blocked_pairs.add(pair)
                        continue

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

            # ALMA Cross -> unblock + set pending
            if bs != Signal.NEUTRAL:
                blocked_pairs.discard(pair)
                pending[pair] = (bs, pending_window)

            # Blocked?
            if pair in blocked_pairs:
                continue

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
            if blocked_dates is not None and is_blocked(pair, date, blocked_dates):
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
            if pair in pending:
                del pending[pair]

        eq.append({'date': date, 'equity': capital})

    for pair, trade in open_t.items():
        df = prepared[pair]
        _close_trade(trade, df.index[-1], df['close'].iloc[-1], 'end_of_data', risk)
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

    # Test 1: Aktuelle Strategie
    print('\nBacktest: Aktuell (PARTIAL + Trailing)...', flush=True)
    t1, e1, c1_val, _ = backtest_news_filter(prepared, date_idx_maps, all_dates_global, h1_all, blocked)
    m1 = calc_metrics(t1, e1, c1_val)
    r1 = m1['cagr'] / abs(m1['max_drawdown']) if m1['max_drawdown'] != 0 else 0
    print(f'  CAGR={m1["cagr"]:>+7.1f}% DD={m1["max_drawdown"]:>7.1f}% PF={m1["profit_factor"]:>5.2f} '
          f'C/D={r1:>6.2f} Tr={m1["total_trades"]:>5d} WR={m1["win_rate"]:>5.1f}%')

    # Test 2: Block bis ALMA Cross
    print('Backtest: Block bis ALMA Cross...', flush=True)
    t2, e2, c2_val = backtest_block_until_cross(prepared, date_idx_maps, all_dates_global, h1_all, blocked)
    m2 = calc_metrics(t2, e2, c2_val)
    r2 = m2['cagr'] / abs(m2['max_drawdown']) if m2['max_drawdown'] != 0 else 0
    print(f'  CAGR={m2["cagr"]:>+7.1f}% DD={m2["max_drawdown"]:>7.1f}% PF={m2["profit_factor"]:>5.2f} '
          f'C/D={r2:>6.2f} Tr={m2["total_trades"]:>5d} WR={m2["win_rate"]:>5.1f}%')

    print(f'\n  Differenz: CAGR {m2["cagr"]-m1["cagr"]:>+.1f}%, DD {m2["max_drawdown"]-m1["max_drawdown"]:>+.1f}%, '
          f'Trades {m2["total_trades"]-m1["total_trades"]:>+d}')

    elapsed = (datetime.now() - t0).total_seconds()
    print(f'\n  Gesamtzeit: {elapsed:.0f}s')
