"""
Test: 4H Top 15 Paare - Verschiedene ALMA Perioden, OHNE BE
============================================================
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

ALL_PAIRS = sorted([
    "NZDCHF", "USDCHF", "USDJPY", "GBPJPY", "AUDJPY",
    "CADJPY", "AUDUSD", "EURNZD", "CHFJPY", "NZDUSD",
    "GBPNZD", "GBPAUD", "EURUSD", "EURAUD", "EURJPY",
])

MAJORS = {"EURUSD", "GBPUSD", "AUDUSD", "NZDUSD", "USDCAD", "USDCHF", "USDJPY"}
JPY_PAIRS = {p for p in ALL_PAIRS if p.endswith("JPY")}

def get_spread(pair):
    pips = 0.5 if pair in MAJORS else 1.0
    pip_value = 0.01 if pair in JPY_PAIRS else 0.0001
    return pips * pip_value

SPREADS = {pair: get_spread(pair) for pair in ALL_PAIRS}

SL_ATR = 1.5
TP_ATR = 2.0
BASE_RISK = 0.01
MAX_DIST = 3.0
PENDING_DAYS = 7
DD_THRESHOLDS = [(-0.15, 0.75), (-0.25, 0.50), (-0.40, 0.25)]

ALMA_PERIODS = [10, 20, 30, 42, 50, 60, 70, 90, 120]


def load_4h_data(folder='data/4HCSV'):
    data = {}
    p = Path(folder)
    for pair in ALL_PAIRS:
        candidates = [p / f'{pair}240.csv', p / f'{pair}240 (1).csv']
        found = None
        for c in candidates:
            if c.exists(): found = c; break
        if found is None: continue
        df = pd.read_csv(found, sep='\t', header=None,
                         names=['datetime', 'open', 'high', 'low', 'close', 'volume'])
        df['datetime'] = pd.to_datetime(df['datetime'])
        df = df.sort_values('datetime').drop_duplicates(subset='datetime')
        df.set_index('datetime', inplace=True)
        data[pair] = df
    return data


def backtest_4h(prepared, baseline, c1, c2, volume, trade_start, trade_end, min_bars):
    capital = config.INITIAL_CAPITAL
    peak = capital
    ts = pd.Timestamp(trade_start); te = pd.Timestamp(trade_end)
    trades = []; eq = []; open_t = {}; pending = {}; last_eq_date = None

    def get_risk():
        dd = (capital - peak) / peak if peak > 0 else 0
        r = BASE_RISK
        for dl, rs in DD_THRESHOLDS:
            if dd < dl: r = BASE_RISK * rs; break
        return r

    all_timestamps = sorted(set().union(*[set(df.index.tolist()) for df in prepared.values()]))
    idx_maps = {}
    for pair, df in prepared.items():
        idx_maps[pair] = {ts_val: i for i, ts_val in enumerate(df.index)}

    for timestamp in all_timestamps:
        if timestamp < ts or timestamp > te: continue
        dow = timestamp.dayofweek; cdate = timestamp.date()

        for pair in list(open_t.keys()):
            if pair not in idx_maps or timestamp not in idx_maps[pair]: continue
            idx = idx_maps[pair][timestamp]
            df = prepared[pair]; trade = open_t[pair]
            high = df['high'].iat[idx]; low = df['low'].iat[idx]

            if trade.state == TradeState.OPEN:
                if trade.direction == Signal.LONG:
                    if low <= trade.current_sl:
                        _close_trade(trade, timestamp, trade.current_sl, 'stop_loss', trade.risk_used)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade); del open_t[pair]; continue
                    tp = trade.entry_price + trade.atr_at_entry * TP_ATR
                    if high >= tp:
                        sl_d = abs(trade.entry_price - trade.initial_sl)
                        r = (tp - trade.entry_price) / sl_d if sl_d > 0 else 0
                        trade.partial_pnl_percent = trade.risk_used * r
                        trade.current_sl = trade.entry_price; trade.state = TradeState.PARTIAL
                        trade.tp_date = timestamp; trade.tp_price = tp
                        _close_remaining(trade, timestamp, tp, 'take_profit', trade.risk_used, 1.0)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade); del open_t[pair]; continue
                else:
                    if high >= trade.current_sl:
                        _close_trade(trade, timestamp, trade.current_sl, 'stop_loss', trade.risk_used)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade); del open_t[pair]; continue
                    tp = trade.entry_price - trade.atr_at_entry * TP_ATR
                    if low <= tp:
                        sl_d = abs(trade.entry_price - trade.initial_sl)
                        r = (trade.entry_price - tp) / sl_d if sl_d > 0 else 0
                        trade.partial_pnl_percent = trade.risk_used * r
                        trade.current_sl = trade.entry_price; trade.state = TradeState.PARTIAL
                        trade.tp_date = timestamp; trade.tp_price = tp
                        _close_remaining(trade, timestamp, tp, 'take_profit', trade.risk_used, 1.0)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade); del open_t[pair]; continue

        if capital > peak: peak = capital

        if dow == 4:
            if cdate != last_eq_date: eq.append({'date': timestamp, 'equity': capital}); last_eq_date = cdate
            continue

        for pair in prepared:
            if pair in open_t: continue
            if pair not in idx_maps or timestamp not in idx_maps[pair]: continue
            idx = idx_maps[pair][timestamp]; df = prepared[pair]
            if idx < min_bars: continue

            bs = baseline.get_signal(df, idx)
            if bs != Signal.NEUTRAL: pending[pair] = (bs, timestamp)
            if pair not in pending: continue
            p_dir, st = pending[pair]
            if (timestamp - st).days > PENDING_DAYS: del pending[pair]; continue

            cp = df['close'].iat[idx]; bv = baseline.get_baseline_value(df, idx)
            if bv != bv: continue
            if p_dir == Signal.LONG and cp <= bv: del pending[pair]; continue
            if p_dir == Signal.SHORT and cp >= bv: del pending[pair]; continue
            if c1.get_signal(df, idx) != p_dir: continue
            if c2.get_signal(df, idx) != p_dir: continue
            if not volume.has_volume(df, idx): continue
            atr = df['atr'].iat[idx]
            if atr != atr or atr <= 0: continue
            if abs(cp - bv) / atr > MAX_DIST: continue

            spread = SPREADS[pair]
            ep = cp + spread if p_dir == Signal.LONG else cp - spread
            sl = ep - atr * SL_ATR if p_dir == Signal.LONG else ep + atr * SL_ATR
            trade = Trade(pair=pair, entry_date=timestamp, entry_price=ep,
                          direction=p_dir, initial_sl=sl, atr_at_entry=atr)
            trade.risk_used = get_risk()
            open_t[pair] = trade; del pending[pair]

        if cdate != last_eq_date: eq.append({'date': timestamp, 'equity': capital}); last_eq_date = cdate

    for pair, trade in open_t.items():
        df = prepared[pair]; fp = df['close'].iloc[-1]; fd = df.index[-1]
        if trade.state == TradeState.OPEN:
            _close_trade(trade, fd, fp, 'end_of_data', trade.risk_used)
        else:
            _close_remaining(trade, fd, fp, 'end_of_data', trade.risk_used, 1.0)
        capital += capital * trade.total_pnl_percent; trades.append(trade)

    return trades, eq, capital


if __name__ == '__main__':
    print('=' * 110)
    print('  4H TOP 15: ALMA-PERIODEN VERGLEICH (ohne BE)')
    print('=' * 110)

    print('\nLade 4H Daten...')
    h4_data = load_4h_data('data/4HCSV')
    print(f'{len(h4_data)} Paare geladen')

    c1 = CONFIRMATIONS['cci'](period=20)
    c2 = CONFIRMATIONS['stochastic'](k_period=14, d_period=3, smooth=5)
    vol = VOLUME_INDICATORS['wae']()

    results = []

    for alma_p in ALMA_PERIODS:
        days_eq = alma_p * 4 / 24
        print(f'\n  ALMA({alma_p}) = ~{days_eq:.0f} Tage ...', end=' ', flush=True)

        baseline = BASELINES['alma'](period=alma_p)
        prepared = {}
        for pair in h4_data:
            df = h4_data[pair].copy()
            df = df[(df.index >= '2010-01-01') & (df.index <= '2025-12-31')]
            if len(df) < 100: continue
            df['atr'] = calculate_atr(df, config.ATR_PERIOD)
            df = baseline.calculate(df)
            df = c1.calculate(df)
            df = c2.calculate(df)
            df = vol.calculate(df)
            prepared[pair] = df

        trades, eq, cap = backtest_4h(prepared, baseline, c1, c2, vol,
                                       '2010-01-01', '2025-12-31', min_bars=alma_p)
        m = calc_metrics(trades, eq, cap)
        total = len(trades)
        wins = sum(1 for t in trades if t.total_pnl_percent > 0)
        wr = wins / total * 100 if total > 0 else 0
        cd = m['cagr'] / abs(m['max_drawdown']) if m['max_drawdown'] != 0 else 0

        # Profitable pairs
        ps = {}
        for t in trades:
            if t.pair not in ps: ps[t.pair] = 0
            ps[t.pair] += t.total_pnl_percent
        pp = sum(1 for v in ps.values() if v > 0)

        # Yearly
        yearly = {}
        for t in trades:
            if t.exit_date:
                y = t.exit_date.year
                if y not in yearly: yearly[y] = 0
                yearly[y] += t.total_pnl_percent * 100
        pos_years = sum(1 for v in yearly.values() if v > 0)

        # Monthly
        monthly = {}
        for t in trades:
            if t.exit_date:
                key = (t.exit_date.year, t.exit_date.month)
                if key not in monthly: monthly[key] = 0
                monthly[key] += t.total_pnl_percent * 100
        mr = list(monthly.values())
        pos_months = sum(1 for v in mr if v > 0)
        avg_month = np.mean(mr) if mr else 0

        # Holding
        holding = [(t.exit_date - t.entry_date).total_seconds() / 3600 for t in trades if t.exit_date]
        avg_hold = np.mean(holding) if holding else 0

        # Streaks
        max_loss_streak = 0; cl = 0
        for t in trades:
            if t.total_pnl_percent <= 0: cl += 1; max_loss_streak = max(max_loss_streak, cl)
            else: cl = 0

        print(f'CAGR {m["cagr"]:+.1f}%, DD {m["max_drawdown"]:.1f}%, PF {m["profit_factor"]:.2f}, '
              f'Trades {total}, WR {wr:.1f}%, Prof {pp}/{len(ps)}')

        results.append({
            'period': alma_p, 'days': days_eq,
            'cagr': m['cagr'], 'dd': m['max_drawdown'], 'cd': cd,
            'pf': m['profit_factor'], 'trades': total, 'wr': wr,
            'cap': cap, 'pp': pp, 'tp': len(ps),
            'pos_years': pos_years, 'total_years': len(yearly),
            'pos_months': pos_months, 'total_months': len(mr),
            'avg_month': avg_month,
            'tpd': total / 16 / 252,
            'avg_hold': avg_hold,
            'max_loss_streak': max_loss_streak,
        })

    # Zusammenfassung
    print('\n' + '=' * 110)
    print('  ZUSAMMENFASSUNG: ALMA Perioden auf 4H Top 15 (ohne BE)')
    print('=' * 110)
    print(f'  {"ALMA":>5s} {"~Tage":>6s} | {"CAGR":>7s} {"MaxDD":>7s} {"C/D":>5s} {"PF":>5s} | '
          f'{"Trades":>6s} {"WR":>5s} {"T/Tag":>5s} | '
          f'{"Prof":>5s} {"J+":>4s} {"M+":>4s} {"AvgM":>6s} | '
          f'{"Hold":>5s} {"MaxL":>4s} | {"Endkapital":>12s}')
    print(f'  {"-"*5} {"-"*6} + {"-"*7} {"-"*7} {"-"*5} {"-"*5} + '
          f'{"-"*6} {"-"*5} {"-"*5} + '
          f'{"-"*5} {"-"*4} {"-"*4} {"-"*6} + '
          f'{"-"*5} {"-"*4} + {"-"*12}')

    for r in results:
        marker = ' <--' if r['pf'] == max(x['pf'] for x in results) else ''
        print(f'  {r["period"]:>5d} {r["days"]:>5.0f}d | '
              f'{r["cagr"]:>+6.1f}% {r["dd"]:>6.1f}% {r["cd"]:>5.2f} {r["pf"]:>5.2f} | '
              f'{r["trades"]:>6d} {r["wr"]:>4.1f}% {r["tpd"]:>5.1f} | '
              f'{r["pp"]:>2d}/{r["tp"]:<2d} '
              f'{r["pos_years"]:>2d}/{r["total_years"]:<2d} '
              f'{r["pos_months"]:>3d}/{r["total_months"]:<3d} '
              f'{r["avg_month"]:>+5.1f}% | '
              f'{r["avg_hold"]/24:>4.1f}d {r["max_loss_streak"]:>4d} | '
              f'${r["cap"]:>10,.0f}{marker}')

    print()
