"""
Test: NNFX Strategie auf 4H Timeframe - GBPJPY
================================================
Ohne BE (da BE auf Sub-Daily Intra-Candle Problem hat)
Mit Spread (1.0 Pip Cross), Risk 1%
ALMA Perioden: 10, 20, 30, 42, 70 (42 = ~7 Tage, aehnlich Daily ALMA 70)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np

from indicators.base import Signal, calculate_atr
from indicators.baselines import BASELINES
from indicators.confirmations import CONFIRMATIONS
from indicators.volume import VOLUME_INDICATORS
from current_strategy_summary import Trade, TradeState, _close_trade, _close_remaining
from test_rsi_confirmation import calc_metrics
import config

PAIR = "GBPJPY"
SPREAD = 1.0 * 0.01  # 1.0 Pip, JPY pair

SL_ATR = 1.5
TP_ATR = 2.0
BASE_RISK = 0.01
MAX_DIST = 3.0
PENDING_DAYS = 7
DD_THRESHOLDS = [(-0.15, 0.75), (-0.25, 0.50), (-0.40, 0.25)]

# ALMA Perioden: verschiedene, inkl. 42 (~7 Tage auf 4H, analog zu ALMA 70 auf Daily)
ALMA_PERIODS = [10, 20, 30, 42, 70]


def load_4h():
    f = Path('data/1HCSV') / f'{PAIR}240.csv'
    df = pd.read_csv(f, sep='\t', header=None,
                     names=['datetime', 'open', 'high', 'low', 'close', 'volume'])
    df['datetime'] = pd.to_datetime(df['datetime'])
    df = df.sort_values('datetime').drop_duplicates(subset='datetime')
    df.set_index('datetime', inplace=True)
    return df


def backtest_4h_nobe(df, baseline, c1, c2, vol, trade_start, trade_end, min_bars):
    capital = config.INITIAL_CAPITAL
    peak = capital
    ts = pd.Timestamp(trade_start)
    te = pd.Timestamp(trade_end)
    trades = []
    eq = []
    open_trade = None
    pending = None
    last_eq_date = None
    idx_map = {t: i for i, t in enumerate(df.index)}

    def get_risk():
        dd = (capital - peak) / peak if peak > 0 else 0
        r = BASE_RISK
        for dl, rs in DD_THRESHOLDS:
            if dd < dl:
                r = BASE_RISK * rs; break
        return r

    for timestamp in df.index:
        if timestamp < ts or timestamp > te:
            continue
        idx = idx_map[timestamp]
        if idx < min_bars:
            continue

        dow = timestamp.dayofweek
        cdate = timestamp.date()
        cl = df['close'].iat[idx]
        hi = df['high'].iat[idx]
        lo = df['low'].iat[idx]
        atr = df['atr'].iat[idx]

        # Trade management
        if open_trade is not None:
            t = open_trade
            a = t.atr_at_entry

            if t.state == TradeState.OPEN:
                if t.direction == Signal.LONG:
                    if lo <= t.current_sl:
                        _close_trade(t, timestamp, t.current_sl, 'stop_loss', t.risk_used)
                        capital += capital * t.total_pnl_percent; trades.append(t); open_trade = None
                    else:
                        tp = t.entry_price + a * TP_ATR
                        if hi >= tp:
                            sl_d = abs(t.entry_price - t.initial_sl)
                            r = (tp - t.entry_price) / sl_d if sl_d > 0 else 0
                            t.partial_pnl_percent = t.risk_used * r
                            t.current_sl = t.entry_price; t.state = TradeState.PARTIAL
                            t.tp_date = timestamp; t.tp_price = tp
                            _close_remaining(t, timestamp, tp, 'take_profit', t.risk_used, 1.0)
                            capital += capital * t.total_pnl_percent; trades.append(t); open_trade = None
                else:
                    if hi >= t.current_sl:
                        _close_trade(t, timestamp, t.current_sl, 'stop_loss', t.risk_used)
                        capital += capital * t.total_pnl_percent; trades.append(t); open_trade = None
                    else:
                        tp = t.entry_price - a * TP_ATR
                        if lo <= tp:
                            sl_d = abs(t.entry_price - t.initial_sl)
                            r = (t.entry_price - tp) / sl_d if sl_d > 0 else 0
                            t.partial_pnl_percent = t.risk_used * r
                            t.current_sl = t.entry_price; t.state = TradeState.PARTIAL
                            t.tp_date = timestamp; t.tp_price = tp
                            _close_remaining(t, timestamp, tp, 'take_profit', t.risk_used, 1.0)
                            capital += capital * t.total_pnl_percent; trades.append(t); open_trade = None

            if open_trade is None and capital > peak:
                peak = capital

        # Friday pause
        if dow == 4:
            if cdate != last_eq_date:
                eq.append({'date': timestamp, 'equity': capital}); last_eq_date = cdate
            continue

        # Entry
        if open_trade is None:
            bs = baseline.get_signal(df, idx)
            if bs != Signal.NEUTRAL:
                pending = (bs, timestamp)
            if pending is not None:
                p_dir, st = pending
                if (timestamp - st).days > PENDING_DAYS:
                    pending = None
                else:
                    cp = df['close'].iat[idx]
                    bv = baseline.get_baseline_value(df, idx)
                    if bv == bv:
                        ok = True
                        if p_dir == Signal.LONG and cp <= bv: pending = None; ok = False
                        if p_dir == Signal.SHORT and cp >= bv: pending = None; ok = False
                        if ok and c1.get_signal(df, idx) == p_dir and \
                           c2.get_signal(df, idx) == p_dir and vol.has_volume(df, idx):
                            a = df['atr'].iat[idx]
                            if a == a and a > 0 and abs(cp - bv) / a <= MAX_DIST:
                                ep = cp + SPREAD if p_dir == Signal.LONG else cp - SPREAD
                                sl = ep - a * SL_ATR if p_dir == Signal.LONG else ep + a * SL_ATR
                                trade = Trade(pair=PAIR, entry_date=timestamp, entry_price=ep,
                                              direction=p_dir, initial_sl=sl, atr_at_entry=a)
                                trade.risk_used = get_risk()
                                open_trade = trade; pending = None

        if cdate != last_eq_date:
            eq.append({'date': timestamp, 'equity': capital}); last_eq_date = cdate

    if open_trade is not None:
        fp = df['close'].iloc[-1]; fd = df.index[-1]
        if open_trade.state == TradeState.OPEN:
            _close_trade(open_trade, fd, fp, 'end_of_data', open_trade.risk_used)
        else:
            _close_remaining(open_trade, fd, fp, 'end_of_data', open_trade.risk_used, 1.0)
        capital += capital * open_trade.total_pnl_percent; trades.append(open_trade)

    return trades, eq, capital


if __name__ == '__main__':
    print('=' * 100)
    print('  4H STRATEGIE TEST: GBPJPY - Verschiedene ALMA Perioden, OHNE BE')
    print('=' * 100)
    print(f'  Spread: 1.0 Pip | Risk: {BASE_RISK*100:.1f}%')
    print(f'  SL: {SL_ATR} ATR | TP: {TP_ATR} ATR | Pending: {PENDING_DAYS}d')

    print('\nLade 4H Daten...')
    df_raw = load_4h()
    print(f'  {len(df_raw)} Bars ({df_raw.index[0]} - {df_raw.index[-1]})')

    c1 = CONFIRMATIONS['cci'](period=20)
    c2 = CONFIRMATIONS['stochastic'](k_period=14, d_period=3, smooth=5)
    vol = VOLUME_INDICATORS['wae']()

    results = []

    for alma_p in ALMA_PERIODS:
        days_eq = alma_p * 4 / 24  # 4H bars to days
        print(f'\n{"-"*100}')
        print(f'  ALMA({alma_p}) = {alma_p} x 4H Kerzen = ~{days_eq:.0f} Tage')
        print(f'{"-"*100}')

        baseline = BASELINES['alma'](period=alma_p)
        df = df_raw.copy()
        df['atr'] = calculate_atr(df, config.ATR_PERIOD)
        df = baseline.calculate(df)
        df = c1.calculate(df)
        df = c2.calculate(df)
        df = vol.calculate(df)

        avg_atr = df.loc['2010-01-01':'2025-12-31', 'atr'].mean()
        spread_impact = SPREAD / (avg_atr * SL_ATR) * 100
        print(f'  Avg 4H ATR: {avg_atr:.3f} ({avg_atr/0.01:.1f} Pips) | Spread-Impact: {spread_impact:.1f}%')

        trades, eq, cap = backtest_4h_nobe(df, baseline, c1, c2, vol, '2010-01-01', '2025-12-31', min_bars=alma_p)
        m = calc_metrics(trades, eq, cap)
        total = len(trades)
        wins = sum(1 for t in trades if t.total_pnl_percent > 0)
        wr = wins / total * 100 if total > 0 else 0
        cd = m['cagr'] / abs(m['max_drawdown']) if m['max_drawdown'] != 0 else 0

        longs = [t for t in trades if t.direction == Signal.LONG]
        shorts = [t for t in trades if t.direction == Signal.SHORT]

        print(f'  Endkapital:  ${cap:,.0f}')
        print(f'  CAGR:        {m["cagr"]:+.1f}%')
        print(f'  MaxDD:       {m["max_drawdown"]:.1f}%')
        print(f'  C/D:         {cd:.2f}')
        print(f'  PF:          {m["profit_factor"]:.2f}')
        print(f'  Trades:      {total}')
        print(f'  WR:          {wr:.1f}%')
        if longs:
            print(f'  Long:        {len(longs)} ({sum(1 for t in longs if t.total_pnl_percent>0)/len(longs)*100:.1f}% Win)')
        if shorts:
            print(f'  Short:       {len(shorts)} ({sum(1 for t in shorts if t.total_pnl_percent>0)/len(shorts)*100:.1f}% Win)')

        reasons = {}
        for t in trades:
            r = t.exit_reason or 'unknown'
            reasons[r] = reasons.get(r, 0) + 1
        print(f'  Exits:       ', end='')
        for r, c in sorted(reasons.items(), key=lambda x: -x[1]):
            print(f'{r}={c}({c/total*100:.0f}%) ', end='')
        print()

        # Jaehrlich
        yearly = {}
        for t in trades:
            if t.exit_date:
                y = t.exit_date.year
                if y not in yearly: yearly[y] = []
                yearly[y].append(t)

        print(f'  Jaehrlich:')
        for y in sorted(yearly.keys()):
            yt = yearly[y]
            ypnl = sum(t.total_pnl_percent * 100 for t in yt)
            ywr = sum(1 for t in yt if t.total_pnl_percent > 0) / len(yt) * 100
            marker = '+' if ypnl > 0 else '-'
            print(f'    {y}: {len(yt):>3d} Trades, WR {ywr:.0f}%, PnL {ypnl:>+6.1f}% {marker}')

        results.append({
            'period': alma_p, 'days': days_eq,
            'cagr': m['cagr'], 'dd': m['max_drawdown'], 'cd': cd,
            'pf': m['profit_factor'], 'trades': total, 'wr': wr, 'cap': cap,
        })

    # Zusammenfassung
    print('\n' + '=' * 100)
    print('  ZUSAMMENFASSUNG: ALMA Perioden auf 4H GBPJPY (ohne BE)')
    print('=' * 100)
    print(f'  {"ALMA":>6s} {"~Tage":>6s} | {"CAGR":>8s} {"MaxDD":>8s} {"C/D":>6s} {"PF":>6s} | '
          f'{"Trades":>7s} {"WR":>6s} | {"Endkapital":>14s}')
    print(f'  {"-"*6} {"-"*6} + {"-"*8} {"-"*8} {"-"*6} {"-"*6} + '
          f'{"-"*7} {"-"*6} + {"-"*14}')

    for r in results:
        marker = ' ***' if r['pf'] > 1.0 else ''
        print(f'  {r["period"]:>6d} {r["days"]:>5.0f}d | '
              f'{r["cagr"]:>+7.1f}% {r["dd"]:>7.1f}% {r["cd"]:>6.2f} {r["pf"]:>6.2f} | '
              f'{r["trades"]:>7d} {r["wr"]:>5.1f}% | ${r["cap"]:>12,.0f}{marker}')

    # Vergleich mit Daily
    print(f'\n  Referenz Daily GBPJPY (ALMA 70, mit BE): Teil der 28-Paare Strategie')
    print(f'  Daily ALMA(70) = ~70 Handelstage = ~3.5 Monate')
    print(f'  4H ALMA(42) = ~7 Tage (kuerzerer Trend)')
    print(f'  4H ALMA(70) = ~12 Tage')

    print()
