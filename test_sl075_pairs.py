"""
Test: SL=0.75 ATR - Pair-by-Pair Analyse
=========================================
Zeigt welche Paare profitabel sind und welche nicht.
Testet auch Eliminierung schwacher Paare.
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

SL_ATR = 0.75
TP_ATR = 2.0
TRAIL_ATR = 2.0
BASE_RISK = 0.02
MAX_DIST = 3.0
PENDING_WINDOW = 7
DD_THRESHOLDS = [(-0.15, 0.75), (-0.25, 0.50), (-0.40, 0.25)]

BE_TRIGGER_ATR = 0.10
BE_BUFFER_ATR = 0.05
BE_SESSION_START = 6
BE_SESSION_END = 24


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


def backtest_portfolio(prepared, all_dates, date_idx_maps, baseline,
                       c1, c2, volume, trade_start, trade_end, h1_all, active_pairs):
    """Backtest mit SL=0.75 + BE auf 1H-Resolution."""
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

        for pair in active_pairs:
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
    # 1. Alle 28 Paare mit SL=0.75 - Pair-by-Pair Analyse
    # =====================================================
    print(f'\nBacktest: SL={SL_ATR} ATR, TP={TP_ATR} ATR, alle 28 Paare...')
    t, e, cap = backtest_portfolio(prepared, all_dates, date_idx_maps,
                                    baseline, c1, c2, volume,
                                    '2010-01-01', '2025-12-31', h1_all, ALL_PAIRS)

    # Per-pair Statistiken
    pair_stats = {}
    for pair in ALL_PAIRS:
        pt = [x for x in t if x.pair == pair]
        if not pt:
            continue
        wins = sum(1 for x in pt if x.total_pnl_percent > 0)
        losses = sum(1 for x in pt if x.total_pnl_percent < 0)
        be_exits = sum(1 for x in pt if abs(x.total_pnl_percent) < 1e-10)
        total_pnl = sum(x.total_pnl_percent for x in pt) * 100
        gross_profit = sum(x.total_pnl_percent for x in pt if x.total_pnl_percent > 0) * 100
        gross_loss = abs(sum(x.total_pnl_percent for x in pt if x.total_pnl_percent < 0)) * 100
        pf = gross_profit / gross_loss if gross_loss > 0 else 999
        wr = wins / len(pt) * 100 if pt else 0
        pair_stats[pair] = {
            'pair': pair, 'trades': len(pt), 'wins': wins, 'losses': losses,
            'be': be_exits, 'pnl': total_pnl, 'pf': pf, 'wr': wr,
            'gross_profit': gross_profit, 'gross_loss': gross_loss,
        }

    m = calc_metrics(t, e, cap)
    ratio = m['cagr'] / abs(m['max_drawdown']) if m['max_drawdown'] != 0 else 0

    print(f'\nPortfolio: CAGR={m["cagr"]:+.1f}% DD={m["max_drawdown"]:.1f}% PF={m["profit_factor"]:.2f} C/D={ratio:.2f}')

    # Sortiert nach PnL
    sorted_pairs = sorted(pair_stats.values(), key=lambda x: x['pnl'], reverse=True)

    print()
    print('=' * 100)
    print(f'  PAIR-BY-PAIR: SL={SL_ATR} ATR, TP={TP_ATR} ATR + BE(Session 06-24)')
    print('=' * 100)
    print(f'  {"#":>3s} {"Pair":<10s} {"PnL%":>8s} {"PF":>6s} {"WR":>6s} '
          f'{"W":>4s} {"L":>4s} {"BE":>4s} {"Trades":>6s} '
          f'{"GrossP%":>9s} {"GrossL%":>9s}')
    print(f'  {"---":>3s} {"-"*10} {"-"*8} {"-"*6} {"-"*6} '
          f'{"-"*4} {"-"*4} {"-"*4} {"-"*6} '
          f'{"-"*9} {"-"*9}')

    for rank, ps in enumerate(sorted_pairs, 1):
        marker = ' <-- NEGATIV' if ps['pnl'] < 0 else ''
        print(f'  {rank:>3d} {ps["pair"]:<10s} {ps["pnl"]:>+7.1f}% {ps["pf"]:>5.2f} {ps["wr"]:>5.1f}% '
              f'{ps["wins"]:>4d} {ps["losses"]:>4d} {ps["be"]:>4d} {ps["trades"]:>6d} '
              f'{ps["gross_profit"]:>+8.1f}% {ps["gross_loss"]:>8.1f}%{marker}')

    pos_pairs = [ps['pair'] for ps in sorted_pairs if ps['pnl'] > 0]
    neg_pairs = [ps['pair'] for ps in sorted_pairs if ps['pnl'] <= 0]
    print(f'\n  Profitabel: {len(pos_pairs)}/28')
    print(f'  Negativ: {len(neg_pairs)} -> {", ".join(neg_pairs)}')

    # =====================================================
    # 2. Eliminierung: nur profitable Paare
    # =====================================================
    if neg_pairs:
        print(f'\n{"="*100}')
        print(f'  TEST: Eliminierung der {len(neg_pairs)} negativen Paare')
        print(f'{"="*100}')

        t2, e2, cap2 = backtest_portfolio(prepared, all_dates, date_idx_maps,
                                           baseline, c1, c2, volume,
                                           '2010-01-01', '2025-12-31', h1_all, pos_pairs)
        m2 = calc_metrics(t2, e2, cap2)
        ratio2 = m2['cagr'] / abs(m2['max_drawdown']) if m2['max_drawdown'] != 0 else 0
        print(f'  {len(pos_pairs)} Paare: CAGR={m2["cagr"]:+.1f}% DD={m2["max_drawdown"]:.1f}% '
              f'PF={m2["profit_factor"]:.2f} C/D={ratio2:.2f} Trades={m2["total_trades"]}')

    # =====================================================
    # 3. Schrittweise Eliminierung (Bottom-Up)
    # =====================================================
    print(f'\n{"="*100}')
    print(f'  SCHRITTWEISE ELIMINIERUNG (schlechtestes Paar zuerst entfernen)')
    print(f'{"="*100}')
    print(f'  {"Entfernt":<12s} {"Paare":>5s} {"CAGR":>8s} {"MaxDD":>8s} {"PF":>6s} '
          f'{"C/D":>7s} {"Trades":>6s}')
    print(f'  {"-"*12} {"-"*5} {"-"*8} {"-"*8} {"-"*6} {"-"*7} {"-"*6}')

    # Start mit allen
    print(f'  {"(alle)":<12s} {28:>5d} {m["cagr"]:>+7.1f}% {m["max_drawdown"]:>7.1f}% '
          f'{m["profit_factor"]:>5.2f} {ratio:>6.2f} {m["total_trades"]:>6d}')

    current_pairs = list(ALL_PAIRS)
    # Entferne schrittweise die schlechtesten
    worst_order = [ps['pair'] for ps in reversed(sorted_pairs)]

    for i in range(min(8, len(worst_order))):
        remove_pair = worst_order[i]
        current_pairs = [p for p in current_pairs if p != remove_pair]

        t3, e3, cap3 = backtest_portfolio(prepared, all_dates, date_idx_maps,
                                           baseline, c1, c2, volume,
                                           '2010-01-01', '2025-12-31', h1_all, current_pairs)
        m3 = calc_metrics(t3, e3, cap3)
        ratio3 = m3['cagr'] / abs(m3['max_drawdown']) if m3['max_drawdown'] != 0 else 0
        print(f'  -{remove_pair:<11s} {len(current_pairs):>5d} {m3["cagr"]:>+7.1f}% {m3["max_drawdown"]:>7.1f}% '
              f'{m3["profit_factor"]:>5.2f} {ratio3:>6.2f} {m3["total_trades"]:>6d}')

    print()
