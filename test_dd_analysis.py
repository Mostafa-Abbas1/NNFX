"""
Drawdown Tiefenanalyse
=======================
Analysiert alle Drawdown-Phasen: Tiefe, Dauer, Recovery,
wann sie auftreten, und welche Paare die groessten DD verursachen.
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
BASE_RISK = 0.02
PENDING_WINDOW = 7
DD_THRESHOLDS = [(-0.15, 0.75), (-0.25, 0.50), (-0.40, 0.25)]
BE_TRIGGER = 0.10
BE_BUFFER = 0.05
BE_START = 6
BE_END = 24


def run_backtest_with_details(prepared, date_idx_maps, all_dates_global, h1_all):
    """Standard backtest returning equity curve + trade details."""
    capital = config.INITIAL_CAPITAL
    peak_equity = capital
    ts = pd.Timestamp('2010-01-01')
    te = pd.Timestamp('2025-12-31')
    trades = []
    eq = []
    open_t = {}
    pending = {}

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


def analyze_drawdowns(eq_list):
    """Detaillierte Drawdown-Analyse auf der Equity-Kurve."""
    dates = [e['date'] for e in eq_list]
    equities = [e['equity'] for e in eq_list]
    n = len(equities)

    # Calculate running peak and drawdown
    peaks = []
    dds = []
    peak = equities[0]
    for e in equities:
        if e > peak:
            peak = e
        peaks.append(peak)
        dd = (e - peak) / peak
        dds.append(dd)

    # Find all drawdown phases
    dd_phases = []
    in_dd = False
    dd_start = None
    dd_peak_eq = None

    for i in range(n):
        if dds[i] < -0.001:  # in drawdown
            if not in_dd:
                in_dd = True
                dd_start = i
                dd_peak_eq = peaks[i]
        else:
            if in_dd:
                # DD phase ended
                min_dd = min(dds[dd_start:i])
                min_dd_idx = dd_start + dds[dd_start:i].index(min_dd)
                dd_phases.append({
                    'start_date': dates[dd_start],
                    'bottom_date': dates[min_dd_idx],
                    'recovery_date': dates[i],
                    'start_equity': dd_peak_eq,
                    'bottom_equity': equities[min_dd_idx],
                    'depth': min_dd,
                    'duration_days': (dates[i] - dates[dd_start]).days,
                    'to_bottom_days': (dates[min_dd_idx] - dates[dd_start]).days,
                    'recovery_days': (dates[i] - dates[min_dd_idx]).days,
                })
                in_dd = False

    # If still in DD at end
    if in_dd:
        min_dd = min(dds[dd_start:])
        min_dd_idx = dd_start + dds[dd_start:].index(min_dd)
        dd_phases.append({
            'start_date': dates[dd_start],
            'bottom_date': dates[min_dd_idx],
            'recovery_date': None,
            'start_equity': dd_peak_eq,
            'bottom_equity': equities[min_dd_idx],
            'depth': min_dd,
            'duration_days': (dates[-1] - dates[dd_start]).days,
            'to_bottom_days': (dates[min_dd_idx] - dates[dd_start]).days,
            'recovery_days': None,
        })

    return dds, peaks, dd_phases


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
    trades, eq, cap = run_backtest_with_details(prepared, date_idx_maps, all_dates_global, h1_all)

    dds, peaks, dd_phases = analyze_drawdowns(eq)
    dates = [e['date'] for e in eq]
    equities = [e['equity'] for e in eq]

    # === 1. UEBERBLICK ===
    print(f'\n{"="*110}')
    print(f'  1. DRAWDOWN UEBERBLICK')
    print(f'{"="*110}')
    all_dds = [d for d in dds if d < -0.001]
    print(f'  Max Drawdown:     {min(dds)*100:.1f}%')
    print(f'  Avg Drawdown:     {np.mean(all_dds)*100:.1f}% (nur Tage im DD)')
    print(f'  Median Drawdown:  {np.median(all_dds)*100:.1f}%')
    print(f'  Tage im Drawdown: {len(all_dds)} von {len(dds)} ({len(all_dds)/len(dds)*100:.1f}%)')
    print(f'  Tage ohne DD:     {len(dds)-len(all_dds)} ({(len(dds)-len(all_dds))/len(dds)*100:.1f}%)')

    # DD distribution
    print(f'\n  Drawdown-Verteilung (% der Zeit):')
    brackets = [(0, -5), (-5, -10), (-10, -15), (-15, -20), (-20, -25), (-25, -30), (-30, -35), (-35, -40)]
    for lo, hi in brackets:
        count = sum(1 for d in dds if hi/100 <= d < lo/100)
        pct = count / len(dds) * 100
        bar = '#' * int(pct)
        print(f'    {hi:>4d}% bis {lo:>3d}%: {count:>5d} Tage ({pct:>5.1f}%) {bar}')

    # === 2. TOP 10 DRAWDOWN-PHASEN ===
    print(f'\n{"="*110}')
    print(f'  2. TOP 15 DRAWDOWN-PHASEN (nach Tiefe)')
    print(f'{"="*110}')
    sorted_phases = sorted(dd_phases, key=lambda x: x['depth'])

    print(f'  {"#":>3s} {"Tiefe":>7s} {"Start":>12s} {"Boden":>12s} {"Recovery":>12s} '
          f'{"Dauer":>8s} {"->Boden":>8s} {"Recov":>8s}')
    print(f'  {"---":>3s} {"-"*7} {"-"*12} {"-"*12} {"-"*12} {"-"*8} {"-"*8} {"-"*8}')

    for rank, p in enumerate(sorted_phases[:15], 1):
        rec_str = str(p['recovery_date'].date()) if p['recovery_date'] else 'OFFEN'
        rec_days = f'{p["recovery_days"]}d' if p['recovery_days'] is not None else '-'
        print(f'  {rank:>3d} {p["depth"]*100:>6.1f}% {str(p["start_date"].date()):>12s} '
              f'{str(p["bottom_date"].date()):>12s} {rec_str:>12s} '
              f'{p["duration_days"]:>7d}d {p["to_bottom_days"]:>7d}d {rec_days:>8s}')

    # === 3. JAEHRLICHE DD-STATISTIK ===
    print(f'\n{"="*110}')
    print(f'  3. JAEHRLICHE STATISTIK')
    print(f'{"="*110}')
    print(f'  {"Jahr":>6s} {"MaxDD":>8s} {"AvgDD":>8s} {"Tage DD":>9s} {"% im DD":>8s} '
          f'{"CAGR":>8s} {"Trades":>7s} {"Wins":>5s} {"WR":>6s}')
    print(f'  {"-"*6} {"-"*8} {"-"*8} {"-"*9} {"-"*8} {"-"*8} {"-"*7} {"-"*5} {"-"*6}')

    for year in range(2010, 2026):
        year_dds = [d for d, dt in zip(dds, dates) if dt.year == year and d < -0.001]
        year_all = [d for d, dt in zip(dds, dates) if dt.year == year]
        year_trades = [t for t in trades if t.entry_date.year == year]
        year_wins = sum(1 for t in year_trades if t.total_pnl_percent > 0.001)

        if not year_all:
            continue

        max_dd = min(year_all) * 100 if year_all else 0
        avg_dd = np.mean(year_dds) * 100 if year_dds else 0
        dd_days = len(year_dds)
        dd_pct = dd_days / len(year_all) * 100

        # Year CAGR from equity
        year_eqs = [(e, dt) for e, dt in zip(equities, dates) if dt.year == year]
        if len(year_eqs) >= 2:
            y_start = year_eqs[0][0]
            y_end = year_eqs[-1][0]
            y_return = (y_end / y_start - 1) * 100
        else:
            y_return = 0

        wr = year_wins / len(year_trades) * 100 if year_trades else 0
        print(f'  {year:>6d} {max_dd:>7.1f}% {avg_dd:>7.1f}% {dd_days:>9d} {dd_pct:>7.1f}% '
              f'{y_return:>+7.1f}% {len(year_trades):>7d} {year_wins:>5d} {wr:>5.1f}%')

    # === 4. TRADES WAEHREND DD-PHASEN ===
    print(f'\n{"="*110}')
    print(f'  4. TRADE-PERFORMANCE IN vs AUSSERHALB DRAWDOWN')
    print(f'{"="*110}')

    dd_map = {d: dd for d, dd in zip(dates, dds)}

    trades_in_dd = []
    trades_no_dd = []
    trades_deep_dd = []

    for t in trades:
        entry_dd = dd_map.get(t.entry_date, 0)
        if entry_dd < -0.15:
            trades_deep_dd.append(t)
        if entry_dd < -0.01:
            trades_in_dd.append(t)
        else:
            trades_no_dd.append(t)

    for label, tlist in [('Ausserhalb DD (<1%)', trades_no_dd),
                          ('Im DD (1-15%)', [t for t in trades_in_dd if dd_map.get(t.entry_date, 0) >= -0.15]),
                          ('Im tiefen DD (>15%)', trades_deep_dd),
                          ('Alle Trades', trades)]:
        if not tlist:
            continue
        wins = sum(1 for t in tlist if t.total_pnl_percent > 0.001)
        wr = wins / len(tlist) * 100
        avg_pnl = np.mean([t.total_pnl_percent for t in tlist]) * 100
        total_pnl = sum(t.total_pnl_percent for t in tlist) * 100
        gw = sum(t.total_pnl_percent for t in tlist if t.total_pnl_percent > 0)
        gl = abs(sum(t.total_pnl_percent for t in tlist if t.total_pnl_percent < 0))
        pf = gw / gl if gl > 0 else 0
        print(f'  {label:>25s}: {len(tlist):>5d} Trades, WR={wr:.1f}%, AvgPnL={avg_pnl:+.3f}%, PF={pf:.2f}, TotalPnL={total_pnl:+.1f}%')

    # === 5. WELCHE PAARE VERURSACHEN DIE GROESSTEN DD? ===
    print(f'\n{"="*110}')
    print(f'  5. PAAR-BEITRAG ZUM DRAWDOWN (Verluste waehrend Top-5 DD-Phasen)')
    print(f'{"="*110}')

    for rank, phase in enumerate(sorted_phases[:5], 1):
        print(f'\n  DD #{rank}: {phase["depth"]*100:.1f}% ({phase["start_date"].date()} -> {phase["bottom_date"].date()})')
        phase_trades = [t for t in trades
                       if t.entry_date >= phase['start_date'] and t.entry_date <= phase['bottom_date']]
        pair_pnl = defaultdict(float)
        pair_count = defaultdict(int)
        for t in phase_trades:
            pair_pnl[t.pair] += t.total_pnl_percent
            pair_count[t.pair] += 1

        sorted_pairs = sorted(pair_pnl.items(), key=lambda x: x[1])
        for pair, pnl in sorted_pairs[:8]:
            print(f'    {pair:>8s}: {pnl*100:>+7.2f}% ({pair_count[pair]} Trades)')

    # === 6. DD-DAUER ANALYSE ===
    print(f'\n{"="*110}')
    print(f'  6. DRAWDOWN-DAUER STATISTIK')
    print(f'{"="*110}')

    durations = [p['duration_days'] for p in dd_phases]
    to_bottoms = [p['to_bottom_days'] for p in dd_phases]
    recoveries = [p['recovery_days'] for p in dd_phases if p['recovery_days'] is not None]

    print(f'  Anzahl DD-Phasen:     {len(dd_phases)}')
    print(f'\n  Gesamtdauer (Start -> Recovery):')
    print(f'    Avg:    {np.mean(durations):.0f} Tage')
    print(f'    Median: {np.median(durations):.0f} Tage')
    print(f'    Max:    {max(durations)} Tage')
    print(f'\n  Zeit bis Boden:')
    print(f'    Avg:    {np.mean(to_bottoms):.0f} Tage')
    print(f'    Median: {np.median(to_bottoms):.0f} Tage')
    print(f'    Max:    {max(to_bottoms)} Tage')
    if recoveries:
        print(f'\n  Recovery-Zeit (Boden -> neues ATH):')
        print(f'    Avg:    {np.mean(recoveries):.0f} Tage')
        print(f'    Median: {np.median(recoveries):.0f} Tage')
        print(f'    Max:    {max(recoveries)} Tage')

    # === 7. MONATLICHE RETURN VERTEILUNG ===
    print(f'\n{"="*110}')
    print(f'  7. MONATLICHE RETURNS')
    print(f'{"="*110}')

    monthly = {}
    for i in range(1, len(equities)):
        ym = (dates[i].year, dates[i].month)
        if ym not in monthly:
            monthly[ym] = {'start': equities[i-1], 'end': equities[i]}
        else:
            monthly[ym]['end'] = equities[i]

    monthly_returns = []
    for ym, vals in sorted(monthly.items()):
        ret = (vals['end'] / vals['start'] - 1) * 100
        monthly_returns.append(ret)

    pos_months = sum(1 for r in monthly_returns if r > 0)
    neg_months = sum(1 for r in monthly_returns if r <= 0)
    print(f'  Positive Monate: {pos_months} ({pos_months/len(monthly_returns)*100:.1f}%)')
    print(f'  Negative Monate: {neg_months} ({neg_months/len(monthly_returns)*100:.1f}%)')
    print(f'  Avg monatl. Return:    {np.mean(monthly_returns):+.2f}%')
    print(f'  Median monatl. Return: {np.median(monthly_returns):+.2f}%')
    print(f'  Best Month:  {max(monthly_returns):+.1f}%')
    print(f'  Worst Month: {min(monthly_returns):+.1f}%')

    # Consecutive negative months
    max_neg_streak = 0
    cur_neg = 0
    for r in monthly_returns:
        if r <= 0:
            cur_neg += 1
            max_neg_streak = max(max_neg_streak, cur_neg)
        else:
            cur_neg = 0
    print(f'  Max aufeinanderfolgende neg. Monate: {max_neg_streak}')

    elapsed = (datetime.now() - t0).total_seconds()
    print(f'\n  Gesamtzeit: {elapsed:.0f}s')
