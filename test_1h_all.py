"""
Test: Daily-Only BE vs 1H-Resolution BE - ALLE 28 Paare
========================================================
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

BE_ATR = 0.10
SL_ATR = 1.5
TP_ATR = 2.0
BASE_RISK = 0.02
MAX_DIST = 3.0
PENDING_WINDOW = 7
DD_THRESHOLDS = [(-0.15, 0.75), (-0.25, 0.50), (-0.40, 0.25)]


def load_1h_data(filepath):
    df = pd.read_csv(filepath, sep='\t', header=None,
                     names=['datetime', 'open', 'high', 'low', 'close', 'volume'])
    df['datetime'] = pd.to_datetime(df['datetime'])
    df['date'] = df['datetime'].dt.date
    return df


def build_1h_by_date(df_1h):
    grouped = {}
    for date_val, group in df_1h.groupby('date'):
        date_ts = pd.Timestamp(date_val)
        grouped[date_ts] = group.sort_values('datetime').reset_index(drop=True)
    return grouped


def load_all_1h(folder='data/1HCSV'):
    """Lade alle 1H/4H CSV Dateien und baue date-lookup pro Paar."""
    h1_data = {}
    p = Path(folder)
    for pair in ALL_PAIRS:
        # Versuche 60min, dann 240min
        f60 = p / f'{pair}60.csv'
        f240 = p / f'{pair}240.csv'
        if f60.exists():
            df_1h = load_1h_data(f60)
            h1_data[pair] = build_1h_by_date(df_1h)
        elif f240.exists():
            df_1h = load_1h_data(f240)
            h1_data[pair] = build_1h_by_date(df_1h)
        else:
            print(f'  WARNUNG: Keine 1H Daten fuer {pair}')
    return h1_data


def backtest(prepared, all_dates, date_idx_maps, baseline, c1, volume, c2,
             trade_start, trade_end, use_1h=False, h1_all=None):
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

        # ============================================================
        # OFFENE TRADES VERWALTEN
        # ============================================================
        for pair in list(open_t.keys()):
            dim = date_idx_maps[pair]
            if date not in dim:
                continue
            idx = dim[date]
            df = prepared[pair]
            trade = open_t[pair]
            high = df['high'].iat[idx]
            low = df['low'].iat[idx]
            close = df['close'].iat[idx]
            cur_atr = df['atr'].iat[idx]
            if cur_atr != cur_atr:
                cur_atr = trade.atr_at_entry

            # Hole 1H candles fuer diesen Tag/Paar
            h1_candles = None
            if use_1h and h1_all and pair in h1_all:
                h1_candles = h1_all[pair].get(date)

            if trade.state == TradeState.OPEN:
                if h1_candles is not None:
                    # ========================================
                    # 1H RESOLUTION
                    # ========================================
                    trade_closed = False
                    became_partial = False

                    for _, hc in h1_candles.iterrows():
                        hh = hc['high']
                        hl = hc['low']
                        hc_close = hc['close']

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
                            if trade.current_sl < trade.entry_price:
                                be_level = trade.entry_price + BE_ATR * trade.atr_at_entry
                                if hh >= be_level:
                                    trade.current_sl = trade.entry_price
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
                            if trade.current_sl > trade.entry_price:
                                be_level = trade.entry_price - BE_ATR * trade.atr_at_entry
                                if hl <= be_level:
                                    trade.current_sl = trade.entry_price

                    if trade_closed:
                        continue

                    # Falls PARTIAL geworden, Rest-Candles als trailing
                    if became_partial and pair in open_t:
                        partial_started = False
                        for _, hc in h1_candles.iterrows():
                            hh = hc['high']
                            hl = hc['low']
                            hc_close = hc['close']
                            if not partial_started:
                                tp = (trade.entry_price + trade.atr_at_entry * TP_ATR
                                      if trade.direction == Signal.LONG
                                      else trade.entry_price - trade.atr_at_entry * TP_ATR)
                                if trade.direction == Signal.LONG and hh >= tp:
                                    partial_started = True
                                elif trade.direction == Signal.SHORT and hl <= tp:
                                    partial_started = True
                                continue
                            if trade.direction == Signal.LONG:
                                if hl <= trade.current_sl:
                                    _close_remaining(trade, date, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
                                    capital += capital * trade.total_pnl_percent
                                    trades.append(trade)
                                    del open_t[pair]
                                    break
                                ns = hc_close - cur_atr * 2.0
                                if ns > trade.current_sl:
                                    trade.current_sl = ns
                            else:
                                if hh >= trade.current_sl:
                                    _close_remaining(trade, date, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
                                    capital += capital * trade.total_pnl_percent
                                    trades.append(trade)
                                    del open_t[pair]
                                    break
                                ns = hc_close + cur_atr * 2.0
                                if ns < trade.current_sl:
                                    trade.current_sl = ns

                else:
                    # ========================================
                    # DAILY RESOLUTION (Fallback)
                    # ========================================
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
                        elif trade.current_sl < trade.entry_price:
                            be_level = trade.entry_price + BE_ATR * trade.atr_at_entry
                            if high >= be_level:
                                trade.current_sl = trade.entry_price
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
                        elif trade.current_sl > trade.entry_price:
                            be_level = trade.entry_price - BE_ATR * trade.atr_at_entry
                            if low <= be_level:
                                trade.current_sl = trade.entry_price

            elif trade.state == TradeState.PARTIAL:
                if h1_candles is not None:
                    for _, hc in h1_candles.iterrows():
                        hh = hc['high']
                        hl = hc['low']
                        hc_close = hc['close']
                        if trade.direction == Signal.LONG:
                            if hl <= trade.current_sl:
                                _close_remaining(trade, date, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
                                capital += capital * trade.total_pnl_percent
                                trades.append(trade)
                                del open_t[pair]
                                break
                            ns = hc_close - cur_atr * 2.0
                            if ns > trade.current_sl:
                                trade.current_sl = ns
                        else:
                            if hh >= trade.current_sl:
                                _close_remaining(trade, date, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
                                capital += capital * trade.total_pnl_percent
                                trades.append(trade)
                                del open_t[pair]
                                break
                            ns = hc_close + cur_atr * 2.0
                            if ns < trade.current_sl:
                                trade.current_sl = ns
                else:
                    if trade.direction == Signal.LONG:
                        if low <= trade.current_sl:
                            _close_remaining(trade, date, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
                            capital += capital * trade.total_pnl_percent
                            trades.append(trade)
                            del open_t[pair]
                            continue
                        ns = close - cur_atr * 2.0
                        if ns > trade.current_sl:
                            trade.current_sl = ns
                    else:
                        if high >= trade.current_sl:
                            _close_remaining(trade, date, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
                            capital += capital * trade.total_pnl_percent
                            trades.append(trade)
                            del open_t[pair]
                            continue
                        ns = close + cur_atr * 2.0
                        if ns < trade.current_sl:
                            trade.current_sl = ns

        if capital > peak_equity:
            peak_equity = capital

        # ============================================================
        # ENTRY LOGIK
        # ============================================================
        for pair in prepared:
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
    print('Lade Daily Daten...')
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
    print(f'{len(prepared)} Paare geladen')

    print('Lade 1H Daten...')
    h1_all = load_all_1h('data/1HCSV')
    print(f'{len(h1_all)} Paare mit 1H Daten geladen')

    for mode_name, use_1h in [('DAILY-ONLY', False), ('1H-RESOLUTION', True)]:
        print()
        print('=' * 130)
        print(f'  {mode_name} - ALLE 28 PAARE')
        print('=' * 130)

        is_t, is_eq, is_cap = backtest(prepared, all_dates, date_idx_maps,
                                        baseline, c1, volume, c2,
                                        '2010-01-01', '2018-12-31',
                                        use_1h=use_1h, h1_all=h1_all)
        oos_t, oos_eq, oos_cap = backtest(prepared, all_dates, date_idx_maps,
                                           baseline, c1, volume, c2,
                                           '2019-01-01', '2025-12-31',
                                           use_1h=use_1h, h1_all=h1_all)
        full_t, full_eq, full_cap = backtest(prepared, all_dates, date_idx_maps,
                                              baseline, c1, volume, c2,
                                              '2010-01-01', '2025-12-31',
                                              use_1h=use_1h, h1_all=h1_all)

        is_m = calc_metrics(is_t, is_eq, is_cap)
        oos_m = calc_metrics(oos_t, oos_eq, oos_cap)
        full_m = calc_metrics(full_t, full_eq, full_cap)

        wins = sum(1 for t in full_t if t.total_pnl_percent > 0)
        losses = sum(1 for t in full_t if t.total_pnl_percent < 0)
        be_exits = sum(1 for t in full_t if t.total_pnl_percent == 0)

        print(f'  IS:   CAGR={is_m["cagr"]:>+8.1f}%  DD={is_m["max_drawdown"]:>7.1f}%  PF={is_m["profit_factor"]:.2f}  Trades={is_m["total_trades"]}')
        print(f'  OOS:  CAGR={oos_m["cagr"]:>+8.1f}%  DD={oos_m["max_drawdown"]:>7.1f}%  PF={oos_m["profit_factor"]:.2f}  Trades={oos_m["total_trades"]}')
        print(f'  FULL: CAGR={full_m["cagr"]:>+8.1f}%  DD={full_m["max_drawdown"]:>7.1f}%  PF={full_m["profit_factor"]:.2f}  Trades={full_m["total_trades"]}')
        print(f'  W={wins} L={losses} BE={be_exits}  WR={full_m["win_rate"]:.1f}%  Endkapital={full_cap:,.0f}')

        # Per-pair PnL
        pair_pnl = {}
        pair_trades = {}
        pair_wins = {}
        for t in full_t:
            if t.pair not in pair_pnl:
                pair_pnl[t.pair] = 0
                pair_trades[t.pair] = 0
                pair_wins[t.pair] = 0
            pair_pnl[t.pair] += t.total_pnl_percent * 100
            pair_trades[t.pair] += 1
            if t.total_pnl_percent > 0:
                pair_wins[t.pair] += 1

        pos_p = sum(1 for v in pair_pnl.values() if v > 0)
        neg_p = sum(1 for v in pair_pnl.values() if v <= 0)
        print(f'  +Paare={pos_p}  -Paare={neg_p}')

        print(f'\n  Per-Pair PnL:')
        sorted_pairs = sorted(pair_pnl.items(), key=lambda x: x[1], reverse=True)
        for p, pnl in sorted_pairs:
            marker = ' NEGATIV!' if pnl <= 0 else ''
            print(f'    {p}: {pnl:>+8.1f}%  ({pair_trades[p]:3d} Trades, {pair_wins[p]:2d} Wins){marker}')

    # ============================================================
    # DIREKT-VERGLEICH pro Paar
    # ============================================================
    print()
    print('=' * 130)
    print('  DIREKT-VERGLEICH: Daily vs 1H pro Paar (Full 2010-2025)')
    print('=' * 130)

    # Nochmal laufen fuer Full
    daily_t, _, daily_cap = backtest(prepared, all_dates, date_idx_maps,
                                      baseline, c1, volume, c2,
                                      '2010-01-01', '2025-12-31',
                                      use_1h=False)
    h1_t, _, h1_cap = backtest(prepared, all_dates, date_idx_maps,
                                baseline, c1, volume, c2,
                                '2010-01-01', '2025-12-31',
                                use_1h=True, h1_all=h1_all)

    # Per-pair PnL berechnen
    daily_pp = {}
    h1_pp = {}
    daily_pw = {}
    h1_pw = {}
    daily_pt = {}
    h1_pt = {}
    for t in daily_t:
        daily_pp[t.pair] = daily_pp.get(t.pair, 0) + t.total_pnl_percent * 100
        daily_pt[t.pair] = daily_pt.get(t.pair, 0) + 1
        daily_pw[t.pair] = daily_pw.get(t.pair, 0) + (1 if t.total_pnl_percent > 0 else 0)
    for t in h1_t:
        h1_pp[t.pair] = h1_pp.get(t.pair, 0) + t.total_pnl_percent * 100
        h1_pt[t.pair] = h1_pt.get(t.pair, 0) + 1
        h1_pw[t.pair] = h1_pw.get(t.pair, 0) + (1 if t.total_pnl_percent > 0 else 0)

    print(f'  {"Paar":<8s} {"Daily PnL":>10s} {"1H PnL":>10s} {"Diff":>8s}  {"D-Wins":>6s} {"1H-Wins":>7s} {"D-Trades":>8s} {"1H-Trades":>9s}')
    print(f'  {"-"*8} {"-"*10} {"-"*10} {"-"*8}  {"-"*6} {"-"*7} {"-"*8} {"-"*9}')

    total_daily = 0
    total_h1 = 0
    for pair in sorted(ALL_PAIRS):
        dp = daily_pp.get(pair, 0)
        hp = h1_pp.get(pair, 0)
        diff = hp - dp
        dw = daily_pw.get(pair, 0)
        hw = h1_pw.get(pair, 0)
        dt = daily_pt.get(pair, 0)
        ht = h1_pt.get(pair, 0)
        total_daily += dp
        total_h1 += hp
        marker = ' ***' if diff < -5 else ''
        print(f'  {pair:<8s} {dp:>+9.1f}% {hp:>+9.1f}% {diff:>+7.1f}%  {dw:>6d} {hw:>7d} {dt:>8d} {ht:>9d}{marker}')

    print(f'  {"TOTAL":<8s} {total_daily:>+9.1f}% {total_h1:>+9.1f}% {total_h1-total_daily:>+7.1f}%')
    print()
