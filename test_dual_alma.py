"""
Test: Dual ALMA Strategie (AUDCAD only, ohne BE)
=================================================
ALMA_slow (Trend-Filter): Preis ueber ALMA_slow = nur LONG, darunter = nur SHORT
ALMA_fast (Signal): Cross + Close ueber/unter ALMA_fast = Entry Signal

LONG Bedingungen:
  1. Close > ALMA_slow (Trend ist aufwaerts)
  2. Close crosst ALMA_fast nach oben (Close > ALMA_fast UND vorheriger Close <= ALMA_fast)
  3. C1 (CCI) bestaetigt LONG
  4. C2 (Stochastic) bestaetigt LONG
  5. WAE zeigt Volumen

SHORT Bedingungen:
  1. Close < ALMA_slow (Trend ist abwaerts)
  2. Close crosst ALMA_fast nach unten (Close < ALMA_fast UND vorheriger Close >= ALMA_fast)
  3. C1 (CCI) bestaetigt SHORT
  4. C2 (Stochastic) bestaetigt SHORT
  5. WAE zeigt Volumen

Kein Pending Window, kein BE. Direkter Entry bei Cross + Bestaetigungen.
Testet verschiedene ALMA Perioden und SL/TP Levels.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np

from data.loader import load_all_pairs
from indicators.base import Signal, calculate_atr
from indicators.baselines import ALMA
from indicators.confirmations import CONFIRMATIONS
from indicators.volume import VOLUME_INDICATORS
from current_strategy_summary import Trade, TradeState, _close_trade, _close_remaining
from test_rsi_confirmation import calc_metrics
import config

BASE_RISK = 0.02
MAX_DIST = 3.0
DD_THRESHOLDS = [(-0.15, 0.75), (-0.25, 0.50), (-0.40, 0.25)]


def calc_alma(close_values, period, offset=0.85, sigma=6):
    """Berechne ALMA als numpy array (schneller als pandas rolling)."""
    n = len(close_values)
    m = offset * (period - 1)
    s = period / sigma
    weights = np.array([np.exp(-((i - m) ** 2) / (2 * s * s)) for i in range(period)])
    weights = weights / weights.sum()

    alma = np.full(n, np.nan)
    for i in range(period - 1, n):
        alma[i] = np.sum(close_values[i - period + 1:i + 1] * weights)
    return alma


def backtest_dual_alma(df, slow_period, fast_period, sl_atr, tp_atr,
                       c1, c2, volume, trade_start, trade_end):
    """
    Backtest mit Dual ALMA auf einem einzelnen Paar.
    """
    # ALMA berechnen
    close_vals = df['close'].values
    alma_slow = calc_alma(close_vals, slow_period)
    alma_fast = calc_alma(close_vals, fast_period)

    capital = config.INITIAL_CAPITAL
    peak_equity = capital
    ts = pd.Timestamp(trade_start)
    te = pd.Timestamp(trade_end)
    trades = []
    eq = []
    current_trade = None

    # Warmup: brauche genug Daten fuer beide ALMAs
    warmup = max(slow_period, fast_period, 70) + 5

    def get_risk():
        dd = (capital - peak_equity) / peak_equity if peak_equity > 0 else 0
        risk = BASE_RISK
        for dd_level, risk_scale in DD_THRESHOLDS:
            if dd < dd_level:
                risk = BASE_RISK * risk_scale
                break
        return risk

    for i in range(warmup, len(df)):
        date = df.index[i]
        if date < ts or date > te:
            continue

        high = df['high'].iat[i]
        low = df['low'].iat[i]
        close = df['close'].iat[i]
        prev_close = df['close'].iat[i - 1]
        atr = df['atr'].iat[i]
        if atr != atr or atr <= 0:
            continue

        a_slow = alma_slow[i]
        a_fast = alma_fast[i]
        a_fast_prev = alma_fast[i - 1]

        if a_slow != a_slow or a_fast != a_fast or a_fast_prev != a_fast_prev:
            continue

        # --- Offenen Trade verwalten ---
        if current_trade is not None:
            trade = current_trade
            cur_atr = atr if atr == atr else trade.atr_at_entry

            if trade.state == TradeState.OPEN:
                if trade.direction == Signal.LONG:
                    if low <= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, 'stop_loss', trade.risk_used)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        current_trade = None
                        continue
                    tp = trade.entry_price + trade.atr_at_entry * tp_atr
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
                        current_trade = None
                        continue
                    tp = trade.entry_price - trade.atr_at_entry * tp_atr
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
                        current_trade = None
                        continue
                    ns = close - cur_atr * 2.0
                    if ns > trade.current_sl:
                        trade.current_sl = ns
                else:
                    if high >= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        current_trade = None
                        continue
                    ns = close + cur_atr * 2.0
                    if ns < trade.current_sl:
                        trade.current_sl = ns

            if capital > peak_equity:
                peak_equity = capital

            # Kein neuer Trade wenn einer offen ist
            if current_trade is not None:
                eq.append({'date': date, 'equity': capital})
                continue

        if capital > peak_equity:
            peak_equity = capital

        # --- Freitags-Pause ---
        if date.dayofweek == 4:
            eq.append({'date': date, 'equity': capital})
            continue

        # --- Signal-Logik: Dual ALMA ---
        signal = Signal.NEUTRAL

        # LONG: Close > ALMA_slow UND Close crosst ALMA_fast nach oben
        if close > a_slow:
            # Cross: aktueller Close > ALMA_fast UND vorheriger Close <= vorheriger ALMA_fast
            if close > a_fast and prev_close <= a_fast_prev:
                signal = Signal.LONG

        # SHORT: Close < ALMA_slow UND Close crosst ALMA_fast nach unten
        if close < a_slow:
            if close < a_fast and prev_close >= a_fast_prev:
                signal = Signal.SHORT

        if signal == Signal.NEUTRAL:
            eq.append({'date': date, 'equity': capital})
            continue

        # --- Bestaetigungen ---
        if c1.get_signal(df, i) != signal:
            eq.append({'date': date, 'equity': capital})
            continue
        if c2.get_signal(df, i) != signal:
            eq.append({'date': date, 'equity': capital})
            continue
        if not volume.has_volume(df, i):
            eq.append({'date': date, 'equity': capital})
            continue

        # --- MaxDist Check ---
        if abs(close - a_slow) / atr > MAX_DIST:
            eq.append({'date': date, 'equity': capital})
            continue

        # --- Trade oeffnen ---
        current_risk = get_risk()
        sl = close - atr * sl_atr if signal == Signal.LONG else close + atr * sl_atr
        trade = Trade(pair='AUDCAD', entry_date=date, entry_price=close,
                      direction=signal, initial_sl=sl, atr_at_entry=atr)
        trade.risk_used = current_risk
        current_trade = trade

        eq.append({'date': date, 'equity': capital})

    # Offenen Trade schliessen
    if current_trade is not None:
        trade = current_trade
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
    print('Lade AUDCAD...')
    all_data = load_all_pairs('data')
    df = all_data['AUDCAD'].copy()
    df['atr'] = calculate_atr(df, config.ATR_PERIOD)

    c1 = CONFIRMATIONS['cci'](period=20)
    c2 = CONFIRMATIONS['stochastic'](k_period=14, d_period=3, smooth=5)
    volume = VOLUME_INDICATORS['wae']()
    df = c1.calculate(df)
    df = c2.calculate(df)
    df = volume.calculate(df)

    print(f'AUDCAD: {len(df)} Kerzen')

    # =====================================================
    # Parameter-Grid
    # =====================================================
    slow_periods = [30, 40, 50, 60, 70, 80, 100]
    fast_periods = [10, 15, 20, 25, 30]
    sl_tp_combos = [
        (1.0, 1.5),
        (1.0, 2.0),
        (1.5, 2.0),
        (1.5, 2.5),
        (1.5, 3.0),
        (2.0, 3.0),
        (2.0, 4.0),
    ]

    # Filter: fast muss kleiner als slow sein
    configs = []
    for slow in slow_periods:
        for fast in fast_periods:
            if fast >= slow:
                continue
            for sl, tp in sl_tp_combos:
                label = f'S{slow}/F{fast} SL{sl}/TP{tp}'
                configs.append((slow, fast, sl, tp, label))

    total = len(configs)
    print(f'\n{total} Konfigurationen zu testen')
    print('=' * 120)

    results = []

    for i, (slow, fast, sl, tp, label) in enumerate(configs):
        if (i + 1) % 30 == 0 or i == 0:
            print(f'  [{i+1}/{total}] {label}...', flush=True)

        t, e, cap = backtest_dual_alma(df, slow, fast, sl, tp,
                                       c1, c2, volume,
                                       '2010-01-01', '2025-12-31')

        if len(t) < 5:
            continue

        m = calc_metrics(t, e, cap)
        wins = sum(1 for x in t if x.total_pnl_percent > 0)
        losses = sum(1 for x in t if x.total_pnl_percent < 0)

        ratio = m['cagr'] / abs(m['max_drawdown']) if m['max_drawdown'] != 0 else 0

        results.append({
            'label': label, 'slow': slow, 'fast': fast, 'sl': sl, 'tp': tp,
            'cagr': m['cagr'], 'dd': m['max_drawdown'], 'pf': m['profit_factor'],
            'wins': wins, 'losses': losses,
            'trades': m['total_trades'], 'wr': m['win_rate'],
            'ratio': ratio, 'cap': cap,
        })

    # =====================================================
    # Ergebnis-Tabelle: Top 30
    # =====================================================
    results_sorted = sorted(results, key=lambda x: x['ratio'], reverse=True)

    print()
    print('=' * 120)
    print(f'  TOP 30 KONFIGURATIONEN - AUDCAD Dual ALMA (sortiert nach CAGR/DD)')
    print('=' * 120)
    print(f'  {"#":>3s} {"Config":<22s} {"CAGR":>8s} {"MaxDD":>8s} {"PF":>6s} '
          f'{"W":>4s} {"L":>4s} {"Trades":>6s} {"WR":>5s} '
          f'{"C/D":>7s} {"Endkapital":>14s}')
    print(f'  {"---":>3s} {"-"*22} {"-"*8} {"-"*8} {"-"*6} '
          f'{"-"*4} {"-"*4} {"-"*6} {"-"*5} '
          f'{"-"*7} {"-"*14}')

    for rank, r in enumerate(results_sorted[:30], 1):
        print(f'  {rank:>3d} {r["label"]:<22s} {r["cagr"]:>+7.1f}% {r["dd"]:>7.1f}% {r["pf"]:>5.2f} '
              f'{r["wins"]:>4d} {r["losses"]:>4d} {r["trades"]:>6d} {r["wr"]:>4.1f}% '
              f'{r["ratio"]:>6.2f} {r["cap"]:>14,.0f}')

    # =====================================================
    # Beste ALMA-Kombination pro SL/TP
    # =====================================================
    print()
    print('=' * 120)
    print('  BESTE ALMA-KOMBINATION PRO SL/TP')
    print('=' * 120)
    for sl, tp in sl_tp_combos:
        group = [r for r in results if r['sl'] == sl and r['tp'] == tp]
        if not group:
            continue
        best = max(group, key=lambda x: x['ratio'])
        print(f'  SL={sl:.1f} TP={tp:.1f}: {best["label"]:<22s} CAGR={best["cagr"]:+.1f}% DD={best["dd"]:.1f}% '
              f'C/D={best["ratio"]:.2f} PF={best["pf"]:.2f} W={best["wins"]} L={best["losses"]} Trades={best["trades"]}')

    # =====================================================
    # Bestes ALMA-Paar (ueber alle SL/TP)
    # =====================================================
    print()
    print('=' * 120)
    print('  BESTE ALMA-PAAR KOMBINATION (aggregiert)')
    print('=' * 120)
    alma_pairs = {}
    for r in results:
        key = (r['slow'], r['fast'])
        if key not in alma_pairs:
            alma_pairs[key] = []
        alma_pairs[key].append(r)

    alma_avg = []
    for (slow, fast), group in alma_pairs.items():
        avg_ratio = np.mean([r['ratio'] for r in group])
        avg_cagr = np.mean([r['cagr'] for r in group])
        avg_dd = np.mean([r['dd'] for r in group])
        best_r = max(group, key=lambda x: x['ratio'])
        alma_avg.append({
            'slow': slow, 'fast': fast,
            'avg_ratio': avg_ratio, 'avg_cagr': avg_cagr, 'avg_dd': avg_dd,
            'best_ratio': best_r['ratio'], 'best_label': best_r['label'],
            'n_configs': len(group),
        })

    alma_avg_sorted = sorted(alma_avg, key=lambda x: x['avg_ratio'], reverse=True)
    print(f'  {"ALMA Slow/Fast":<16s} {"Avg C/D":>8s} {"Avg CAGR":>9s} {"Avg DD":>8s} '
          f'{"Best C/D":>9s} {"Best Config":<22s}')
    print(f'  {"-"*16} {"-"*8} {"-"*9} {"-"*8} {"-"*9} {"-"*22}')
    for a in alma_avg_sorted[:15]:
        pair_label = f'S{a["slow"]}/F{a["fast"]}'
        print(f'  {pair_label:<16s} {a["avg_ratio"]:>7.2f} {a["avg_cagr"]:>+8.1f}% {a["avg_dd"]:>7.1f}% '
              f'{a["best_ratio"]:>8.2f} {a["best_label"]:<22s}')

    # =====================================================
    # Referenz: Aktuelle Single-ALMA Strategie auf AUDCAD
    # =====================================================
    print()
    print('  REFERENZ: Aktuelle Strategie (Single ALMA 70) auf AUDCAD:')
    print('    Ohne BE: CAGR ~+3-5%, je nach Zeitraum')
    print()
