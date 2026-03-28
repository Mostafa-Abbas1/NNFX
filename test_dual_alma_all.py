"""
Test: Dual ALMA auf allen 28 Paaren vs Single ALMA(70)
=======================================================
Top ALMA-Kombinationen aus AUDCAD-Test + Referenz Single ALMA(70).
Alle ohne BE, SL=1.5 ATR, TP=2.0 ATR, Full Period 2010-2025.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np

from data.loader import load_all_pairs
from indicators.base import Signal, calculate_atr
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

SL_ATR = 1.5
TP_ATR = 2.0
BASE_RISK = 0.02
MAX_DIST = 3.0
PENDING_WINDOW = 7
DD_THRESHOLDS = [(-0.15, 0.75), (-0.25, 0.50), (-0.40, 0.25)]


def calc_alma(close_values, period, offset=0.85, sigma=6):
    """Berechne ALMA als numpy array."""
    n = len(close_values)
    m = offset * (period - 1)
    s = period / sigma
    weights = np.array([np.exp(-((i - m) ** 2) / (2 * s * s)) for i in range(period)])
    weights = weights / weights.sum()
    alma = np.full(n, np.nan)
    for i in range(period - 1, n):
        alma[i] = np.sum(close_values[i - period + 1:i + 1] * weights)
    return alma


def backtest_dual_alma_all(prepared, all_dates, date_idx_maps, alma_data,
                           c1, c2, volume, trade_start, trade_end):
    """
    Backtest Dual ALMA ueber alle 28 Paare.
    alma_data: dict pair -> (alma_slow, alma_fast) numpy arrays
    """
    capital = config.INITIAL_CAPITAL
    peak_equity = capital
    ts = pd.Timestamp(trade_start)
    te = pd.Timestamp(trade_end)
    trades = []
    eq = []
    open_t = {}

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

        # --- Offene Trades verwalten ---
        for pair in list(open_t.keys()):
            dim = date_idx_maps[pair]
            if date not in dim:
                continue
            idx = dim[date]
            df = prepared[pair]
            trade = open_t[pair]
            close = df['close'].iat[idx]
            cur_atr = df['atr'].iat[idx]
            if cur_atr != cur_atr:
                cur_atr = trade.atr_at_entry

            if trade.state == TradeState.OPEN:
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
                high = df['high'].iat[idx]
                low = df['low'].iat[idx]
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

        # --- Neue Trades ---
        for pair in prepared:
            if pair in open_t:
                continue
            dim = date_idx_maps[pair]
            if date not in dim:
                continue
            idx = dim[date]
            df = prepared[pair]
            if date.dayofweek == 4:
                continue

            a_slow, a_fast = alma_data[pair]
            warmup = max(len(a_slow), 70)

            if idx < 1 or idx >= len(a_slow):
                continue
            as_val = a_slow[idx]
            af_val = a_fast[idx]
            af_prev = a_fast[idx - 1]
            if as_val != as_val or af_val != af_val or af_prev != af_prev:
                continue

            close = df['close'].iat[idx]
            prev_close = df['close'].iat[idx - 1]
            atr = df['atr'].iat[idx]
            if atr != atr or atr <= 0:
                continue

            # Dual ALMA Signal
            signal = Signal.NEUTRAL
            if close > as_val and close > af_val and prev_close <= af_prev:
                signal = Signal.LONG
            elif close < as_val and close < af_val and prev_close >= af_prev:
                signal = Signal.SHORT

            if signal == Signal.NEUTRAL:
                continue

            # Bestaetigungen
            if c1.get_signal(df, idx) != signal:
                continue
            if c2.get_signal(df, idx) != signal:
                continue
            if not volume.has_volume(df, idx):
                continue

            # MaxDist
            if abs(close - as_val) / atr > MAX_DIST:
                continue

            current_risk = get_risk()
            sl = close - atr * SL_ATR if signal == Signal.LONG else close + atr * SL_ATR
            trade = Trade(pair=pair, entry_date=date, entry_price=close,
                          direction=signal, initial_sl=sl, atr_at_entry=atr)
            trade.risk_used = current_risk
            open_t[pair] = trade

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


def backtest_single_alma(prepared, all_dates, date_idx_maps, baseline_col,
                         c1, c2, volume, trade_start, trade_end):
    """
    Referenz: Single ALMA(70) mit Pending(7d) - unsere aktuelle Strategie ohne BE.
    """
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
            close = df['close'].iat[idx]
            high = df['high'].iat[idx]
            low = df['low'].iat[idx]
            cur_atr = df['atr'].iat[idx]
            if cur_atr != cur_atr:
                cur_atr = trade.atr_at_entry

            if trade.state == TradeState.OPEN:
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

            # Single ALMA cross signal
            bv = df[baseline_col].iat[idx]
            bv_prev = df[baseline_col].iat[idx - 1]
            close = df['close'].iat[idx]
            prev_close = df['close'].iat[idx - 1]
            if bv != bv or bv_prev != bv_prev:
                continue

            bs = Signal.NEUTRAL
            if prev_close <= bv_prev and close > bv:
                bs = Signal.LONG
            elif prev_close >= bv_prev and close < bv:
                bs = Signal.SHORT

            if bs != Signal.NEUTRAL:
                pending[pair] = (bs, PENDING_WINDOW)

            if pair not in pending:
                continue
            p_dir, p_days = pending[pair]
            if p_days <= 0:
                del pending[pair]
                continue

            close = df['close'].iat[idx]
            bv = df[baseline_col].iat[idx]
            if bv != bv:
                continue
            if p_dir == Signal.LONG and close <= bv:
                del pending[pair]
                continue
            if p_dir == Signal.SHORT and close >= bv:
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
            if abs(close - bv) / atr > MAX_DIST:
                pending[pair] = (p_dir, p_days - 1)
                continue

            current_risk = get_risk()
            sl = close - atr * SL_ATR if p_dir == Signal.LONG else close + atr * SL_ATR
            trade = Trade(pair=pair, entry_date=date, entry_price=close,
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

    c1 = CONFIRMATIONS['cci'](period=20)
    c2 = CONFIRMATIONS['stochastic'](k_period=14, d_period=3, smooth=5)
    volume = VOLUME_INDICATORS['wae']()

    # Prepare data
    prepared = {}
    date_idx_maps = {}
    for pair in ALL_PAIRS:
        if pair not in all_data:
            continue
        df = all_data[pair].copy()
        df['atr'] = calculate_atr(df, config.ATR_PERIOD)
        df = c1.calculate(df)
        df = c2.calculate(df)
        df = volume.calculate(df)
        # Single ALMA(70) fuer Referenz
        close_vals = df['close'].values
        df['alma_70'] = calc_alma(close_vals, 70)
        prepared[pair] = df
        date_idx_maps[pair] = {d: i for i, d in enumerate(df.index)}

    all_dates = sorted(set().union(*[set(df.index.tolist()) for df in prepared.values()]))

    # =====================================================
    # Dual ALMA Configs (Top aus AUDCAD + weitere)
    # =====================================================
    dual_configs = [
        (80, 15, 'Dual S80/F15'),
        (70, 15, 'Dual S70/F15'),
        (60, 15, 'Dual S60/F15'),
        (50, 15, 'Dual S50/F15'),
        (80, 20, 'Dual S80/F20'),
        (70, 20, 'Dual S70/F20'),
        (60, 20, 'Dual S60/F20'),
        (100, 15, 'Dual S100/F15'),
        (100, 20, 'Dual S100/F20'),
        (80, 10, 'Dual S80/F10'),
        (70, 10, 'Dual S70/F10'),
    ]

    results = []

    # --- Referenz: Single ALMA(70) mit Pending(7d) ---
    print('\nTesting Single ALMA(70) Referenz...')
    t, e, cap = backtest_single_alma(prepared, all_dates, date_idx_maps, 'alma_70',
                                      c1, c2, volume, '2010-01-01', '2025-12-31')
    m = calc_metrics(t, e, cap)
    wins = sum(1 for x in t if x.total_pnl_percent > 0)
    losses = sum(1 for x in t if x.total_pnl_percent < 0)
    pair_pnl = {}
    for x in t:
        pair_pnl[x.pair] = pair_pnl.get(x.pair, 0) + x.total_pnl_percent * 100
    pos_p = sum(1 for v in pair_pnl.values() if v > 0)
    ratio = m['cagr'] / abs(m['max_drawdown']) if m['max_drawdown'] != 0 else 0
    results.append({
        'label': 'REF: Single ALMA(70)', 'slow': 70, 'fast': 0,
        'cagr': m['cagr'], 'dd': m['max_drawdown'], 'pf': m['profit_factor'],
        'wins': wins, 'losses': losses, 'trades': m['total_trades'],
        'wr': m['win_rate'], 'pos_p': pos_p, 'ratio': ratio, 'cap': cap,
        'pair_pnl': pair_pnl,
    })
    print(f'  Single ALMA(70): CAGR={m["cagr"]:+.1f}% DD={m["max_drawdown"]:.1f}% C/D={ratio:.2f} '
          f'Trades={m["total_trades"]} W={wins} L={losses} +P={pos_p}/28')

    # --- Dual ALMA Configs ---
    for slow, fast, label in dual_configs:
        print(f'Testing {label}...', end=' ', flush=True)

        # ALMA berechnen fuer alle Paare
        alma_data = {}
        for pair in prepared:
            close_vals = prepared[pair]['close'].values
            alma_data[pair] = (calc_alma(close_vals, slow), calc_alma(close_vals, fast))

        t, e, cap = backtest_dual_alma_all(prepared, all_dates, date_idx_maps, alma_data,
                                            c1, c2, volume, '2010-01-01', '2025-12-31')

        m = calc_metrics(t, e, cap)
        wins = sum(1 for x in t if x.total_pnl_percent > 0)
        losses = sum(1 for x in t if x.total_pnl_percent < 0)
        pair_pnl = {}
        for x in t:
            pair_pnl[x.pair] = pair_pnl.get(x.pair, 0) + x.total_pnl_percent * 100
        pos_p = sum(1 for v in pair_pnl.values() if v > 0)
        ratio = m['cagr'] / abs(m['max_drawdown']) if m['max_drawdown'] != 0 else 0

        results.append({
            'label': label, 'slow': slow, 'fast': fast,
            'cagr': m['cagr'], 'dd': m['max_drawdown'], 'pf': m['profit_factor'],
            'wins': wins, 'losses': losses, 'trades': m['total_trades'],
            'wr': m['win_rate'], 'pos_p': pos_p, 'ratio': ratio, 'cap': cap,
            'pair_pnl': pair_pnl,
        })
        print(f'CAGR={m["cagr"]:+.1f}% DD={m["max_drawdown"]:.1f}% C/D={ratio:.2f} '
              f'Trades={m["total_trades"]} W={wins} L={losses} +P={pos_p}/28')

    # =====================================================
    # Ergebnis-Tabelle
    # =====================================================
    results_sorted = sorted(results, key=lambda x: x['ratio'], reverse=True)

    print()
    print('=' * 130)
    print('  VERGLEICH: Dual ALMA vs Single ALMA(70) - 28 Paare, ohne BE')
    print('=' * 130)
    print(f'  {"#":>3s} {"Config":<22s} {"CAGR":>8s} {"MaxDD":>8s} {"C/D":>7s} {"PF":>6s} '
          f'{"W":>5s} {"L":>5s} {"Trades":>6s} {"WR":>5s} '
          f'{"+P":>3s} {"Endkapital":>16s}')
    print(f'  {"---":>3s} {"-"*22} {"-"*8} {"-"*8} {"-"*7} {"-"*6} '
          f'{"-"*5} {"-"*5} {"-"*6} {"-"*5} '
          f'{"-"*3} {"-"*16}')

    for rank, r in enumerate(results_sorted, 1):
        marker = ' <-- REF' if 'REF' in r['label'] else ''
        print(f'  {rank:>3d} {r["label"]:<22s} {r["cagr"]:>+7.1f}% {r["dd"]:>7.1f}% {r["ratio"]:>6.2f} {r["pf"]:>5.2f} '
              f'{r["wins"]:>5d} {r["losses"]:>5d} {r["trades"]:>6d} {r["wr"]:>4.1f}% '
              f'{r["pos_p"]:>3d} {r["cap"]:>16,.0f}{marker}')

    # =====================================================
    # Pair-by-Pair Vergleich: Bester Dual vs Single ALMA(70)
    # =====================================================
    best_dual = [r for r in results_sorted if 'Dual' in r['label']][0]
    ref = [r for r in results if 'REF' in r['label']][0]

    print()
    print('=' * 130)
    print(f'  PAIR-BY-PAIR: {best_dual["label"]} vs Single ALMA(70)')
    print('=' * 130)
    print(f'  {"Pair":<10s} {"Dual PnL%":>10s} {"Single PnL%":>12s} {"Diff":>8s} {"Dual Besser?":>13s}')
    print(f'  {"-"*10} {"-"*10} {"-"*12} {"-"*8} {"-"*13}')

    dual_pnl = best_dual.get('pair_pnl', {})
    ref_pnl = ref.get('pair_pnl', {})
    dual_better = 0
    for pair in ALL_PAIRS:
        d = dual_pnl.get(pair, 0)
        s = ref_pnl.get(pair, 0)
        diff = d - s
        better = 'JA' if d > s else 'NEIN'
        if d > s:
            dual_better += 1
        print(f'  {pair:<10s} {d:>+9.1f}% {s:>+11.1f}% {diff:>+7.1f}% {better:>13s}')

    print(f'\n  Dual besser bei {dual_better}/28 Paaren')
    print()
