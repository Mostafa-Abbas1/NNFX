"""
Test: Gestufter SL statt binaeres BE (1H-Resolution)
=====================================================
Statt SL direkt auf Entry zu schieben, wird SL in Stufen enger gezogen
wenn der Preis in Gewinnrichtung laeuft.

Beispiel: SL startet bei -1.5 ATR
  Preis erreicht +0.50 ATR -> SL auf -0.75 ATR (50% Risiko-Reduktion)
  Preis erreicht +1.00 ATR -> SL auf -0.25 ATR (83% Reduktion)
  Preis erreicht +1.50 ATR -> SL auf +0.50 ATR (Profit gesichert)
  Preis erreicht +2.00 ATR -> Close (TP)

Full Period 2010-2025, keine IS/OOS Trennung.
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

SL_ATR = 1.5
TP_ATR = 2.0
BASE_RISK = 0.02
MAX_DIST = 3.0
PENDING_WINDOW = 7
DD_THRESHOLDS = [(-0.15, 0.75), (-0.25, 0.50), (-0.40, 0.25)]


def load_1h_with_hours(folder='data/1HCSV'):
    """Lade 1H Daten mit Stunden-Info als numpy arrays."""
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


def apply_stepped_sl(trade, high, low, steps):
    """
    Pruefe ob SL gestuft enger gezogen werden soll.
    steps = Liste von (trigger_atr, new_sl_atr) Tupeln.
      trigger_atr: Preis muss X ATR in Gewinnrichtung sein
      new_sl_atr: neuer SL = Entry - new_sl_atr * ATR (LONG) bzw + (SHORT)
                  positiv = unter Entry (Verlust), negativ = ueber Entry (Profit)
    """
    atr = trade.atr_at_entry
    entry = trade.entry_price

    for trigger_atr, new_sl_atr in steps:
        if trade.direction == Signal.LONG:
            trigger_level = entry + trigger_atr * atr
            new_sl = entry - new_sl_atr * atr
            if high >= trigger_level and trade.current_sl < new_sl:
                trade.current_sl = new_sl
        else:
            trigger_level = entry - trigger_atr * atr
            new_sl = entry + new_sl_atr * atr
            if low <= trigger_level and trade.current_sl > new_sl:
                trade.current_sl = new_sl


def backtest(prepared, all_dates, date_idx_maps, baseline, c1, volume, c2,
             trade_start, trade_end, sl_steps, h1_all):
    """
    Backtest mit gestuftem SL.
    sl_steps: Liste von (trigger_atr, new_sl_atr) Tupeln.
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
            cur_atr = df['atr'].iat[idx]
            if cur_atr != cur_atr:
                cur_atr = trade.atr_at_entry

            h1 = h1_all.get(pair, {}).get(date) if h1_all else None

            if trade.state == TradeState.OPEN:
                if h1 is not None:
                    h_highs, h_lows, h_closes, h_hours = h1
                    n_candles = len(h_highs)
                    trade_closed = False
                    became_partial = False

                    for ci in range(n_candles):
                        hh = h_highs[ci]
                        hl = h_lows[ci]

                        if trade.direction == Signal.LONG:
                            # SL Check
                            if hl <= trade.current_sl:
                                _close_trade(trade, date, trade.current_sl, 'stop_loss', trade.risk_used)
                                capital += capital * trade.total_pnl_percent
                                trades.append(trade)
                                del open_t[pair]
                                trade_closed = True
                                break
                            # TP Check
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
                            # Gestufter SL
                            apply_stepped_sl(trade, hh, hl, sl_steps)
                        else:
                            # SL Check
                            if hh >= trade.current_sl:
                                _close_trade(trade, date, trade.current_sl, 'stop_loss', trade.risk_used)
                                capital += capital * trade.total_pnl_percent
                                trades.append(trade)
                                del open_t[pair]
                                trade_closed = True
                                break
                            # TP Check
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
                            # Gestufter SL
                            apply_stepped_sl(trade, hh, hl, sl_steps)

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
                    # Daily fallback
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
                            apply_stepped_sl(trade, high, low, sl_steps)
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
                        else:
                            apply_stepped_sl(trade, high, low, sl_steps)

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
    print(f'{len(h1_all)} Paare geladen')

    # =====================================================
    # Konfigurationen: Verschiedene Stufen-Schemata
    # =====================================================
    # Format: (trigger_atr, new_sl_atr)
    #   trigger_atr = Preis muss X ATR in Gewinnrichtung laufen
    #   new_sl_atr  = neuer SL-Abstand vom Entry (positiv = Verlust, negativ = Gewinn)
    #
    # SL startet bei -1.5 ATR (SL_ATR)

    configs = [
        # Referenz: Kein SL-Adjustment
        ([], 'Kein SL-Adj (Ref)'),

        # ===== 2-Stufen Schemata =====
        # Konservativ: nur 1 Stufe weit vor TP
        ([(0.50, 0.75)],
         '2S: 0.5->-0.75'),
        ([(0.75, 0.75)],
         '2S: 0.75->-0.75'),
        ([(1.00, 0.50)],
         '2S: 1.0->-0.50'),
        ([(1.00, 0.75)],
         '2S: 1.0->-0.75'),
        ([(1.00, 0.00)],
         '2S: 1.0->BE'),
        ([(1.50, 0.00)],
         '2S: 1.5->BE'),

        # ===== 3-Stufen Schemata =====
        # Empfohlenes Schema
        ([(0.50, 0.75), (1.00, 0.25)],
         '3S: 0.5/-0.75 1.0/-0.25'),
        ([(0.50, 0.75), (1.00, 0.00)],
         '3S: 0.5/-0.75 1.0/BE'),
        ([(0.50, 1.00), (1.00, 0.50)],
         '3S: 0.5/-1.0 1.0/-0.50'),
        ([(0.75, 0.75), (1.25, 0.25)],
         '3S: 0.75/-0.75 1.25/-0.25'),
        ([(0.75, 1.00), (1.25, 0.50)],
         '3S: 0.75/-1.0 1.25/-0.50'),
        ([(0.75, 0.75), (1.50, 0.00)],
         '3S: 0.75/-0.75 1.5/BE'),

        # ===== 4-Stufen Schemata (fein) =====
        ([(0.50, 0.75), (1.00, 0.25), (1.50, -0.50)],
         '4S: 0.5/1.0/1.5'),
        ([(0.50, 1.00), (1.00, 0.50), (1.50, 0.00)],
         '4S: konservativ'),
        ([(0.50, 0.75), (1.00, 0.00), (1.50, -0.50)],
         '4S: aggressiv'),
        ([(0.75, 1.00), (1.00, 0.50), (1.50, 0.00)],
         '4S: spaet-start'),

        # ===== Vergleich: Altes BE =====
        ([(0.10, 0.00)],
         'Alt: BE@0.10 (Ref)'),
        ([(0.05, 0.00)],
         'Alt: BE@0.05 (Ref)'),
    ]

    total = len(configs)
    print(f'\n{total} Konfigurationen zu testen')
    print('=' * 130)

    results = []

    for i, (steps, label) in enumerate(configs):
        print(f'  [{i+1}/{total}] {label}...', end=' ', flush=True)

        t, e, cap = backtest(prepared, all_dates, date_idx_maps,
                             baseline, c1, volume, c2,
                             '2010-01-01', '2025-12-31',
                             steps, h1_all)

        m = calc_metrics(t, e, cap)
        wins = sum(1 for x in t if x.total_pnl_percent > 0)
        losses = sum(1 for x in t if x.total_pnl_percent < 0)
        be_exits = sum(1 for x in t if x.total_pnl_percent == 0)

        pair_pnl = {}
        for x in t:
            pair_pnl[x.pair] = pair_pnl.get(x.pair, 0) + x.total_pnl_percent * 100
        pos_p = sum(1 for v in pair_pnl.values() if v > 0)

        ratio = m['cagr'] / abs(m['max_drawdown']) if m['max_drawdown'] != 0 else 0

        results.append({
            'label': label, 'steps': steps,
            'cagr': m['cagr'], 'dd': m['max_drawdown'], 'pf': m['profit_factor'],
            'wins': wins, 'losses': losses, 'be': be_exits,
            'trades': m['total_trades'], 'wr': m['win_rate'],
            'pos_p': pos_p, 'ratio': ratio, 'cap': cap,
        })
        print(f'CAGR={m["cagr"]:+.1f}% DD={m["dd"]:.1f}% C/D={ratio:.2f} W={wins} L={losses} BE={be_exits}' if 'dd' in dir(m) else
              f'CAGR={m["cagr"]:+.1f}% DD={m["max_drawdown"]:.1f}% C/D={ratio:.2f} W={wins} L={losses} BE={be_exits}')

    # =====================================================
    # Ergebnis-Tabelle
    # =====================================================
    results_sorted = sorted(results, key=lambda x: x['ratio'], reverse=True)

    print()
    print('=' * 130)
    print('  ERGEBNIS-TABELLE (sortiert nach CAGR/DD)')
    print('=' * 130)
    print(f'  {"#":>3s} {"Config":<28s} {"CAGR":>8s} {"MaxDD":>8s} {"PF":>6s} '
          f'{"W":>5s} {"L":>5s} {"BE":>5s} {"WR":>5s} '
          f'{"+P":>3s} {"C/D":>7s} {"Endkapital":>16s}')
    print(f'  {"---":>3s} {"-"*28} {"-"*8} {"-"*8} {"-"*6} '
          f'{"-"*5} {"-"*5} {"-"*5} {"-"*5} '
          f'{"-"*3} {"-"*7} {"-"*16}')

    for rank, r in enumerate(results_sorted, 1):
        marker = ' <-- BEST' if rank == 1 else ''
        print(f'  {rank:>3d} {r["label"]:<28s} {r["cagr"]:>+7.1f}% {r["dd"]:>7.1f}% {r["pf"]:>5.2f} '
              f'{r["wins"]:>5d} {r["losses"]:>5d} {r["be"]:>5d} {r["wr"]:>4.1f}% '
              f'{r["pos_p"]:>3d} {r["ratio"]:>6.2f} {r["cap"]:>16,.0f}{marker}')

    # =====================================================
    # Vergleich: Gestuft vs BE vs Kein SL-Adj
    # =====================================================
    print()
    print('=' * 130)
    print('  VERGLEICH: Gestufter SL vs BE vs Ohne')
    print('=' * 130)
    ref_no = [r for r in results if 'Ref)' in r['label'] and 'Kein' in r['label']]
    ref_be10 = [r for r in results if 'BE@0.10' in r['label']]
    ref_be05 = [r for r in results if 'BE@0.05' in r['label']]
    best_stepped = [r for r in results_sorted if 'S:' in r['label']]

    for label, group in [('Kein SL-Adj', ref_no), ('BE@0.10', ref_be10), ('BE@0.05', ref_be05)]:
        if group:
            r = group[0]
            print(f'  {label:<28s} CAGR={r["cagr"]:+.1f}% DD={r["dd"]:.1f}% C/D={r["ratio"]:.2f} '
                  f'PF={r["pf"]:.2f} W={r["wins"]} L={r["losses"]} BE={r["be"]}')

    if best_stepped:
        for i, r in enumerate(best_stepped[:3]):
            tag = f'Bester Gestuft #{i+1}'
            print(f'  {tag:<28s} CAGR={r["cagr"]:+.1f}% DD={r["dd"]:.1f}% C/D={r["ratio"]:.2f} '
                  f'PF={r["pf"]:.2f} W={r["wins"]} L={r["losses"]} BE={r["be"]} [{r["label"]}]')

    print()
