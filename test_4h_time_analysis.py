"""
Test: 4H Top 15 - Trade Performance nach Einstiegs-Uhrzeit (UTC)
================================================================
Analysiert ob Trades zu bestimmten Uhrzeiten besser/schlechter performen.
4H Kerzen: 00:00, 04:00, 08:00, 12:00, 16:00, 20:00 UTC
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np
from collections import defaultdict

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
ALMA_PERIOD = 42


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


def backtest_4h_with_hours(prepared, baseline, c1, c2, volume, trade_start, trade_end, min_bars):
    """Same backtest but returns trades with entry_hour info."""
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
            trade.entry_hour = timestamp.hour  # Store entry hour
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
    print('=' * 100)
    print('  4H TOP 15: TRADE-PERFORMANCE NACH EINSTIEGS-UHRZEIT (UTC)')
    print('=' * 100)

    print('\nLade 4H Daten...')
    h4_data = load_4h_data('data/4HCSV')
    print(f'{len(h4_data)} Paare geladen')

    baseline = BASELINES['alma'](period=ALMA_PERIOD)
    c1 = CONFIRMATIONS['cci'](period=20)
    c2 = CONFIRMATIONS['stochastic'](k_period=14, d_period=3, smooth=5)
    vol = VOLUME_INDICATORS['wae']()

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

    trades, eq, cap = backtest_4h_with_hours(prepared, baseline, c1, c2, vol,
                                              '2010-01-01', '2025-12-31', min_bars=ALMA_PERIOD)

    # Check which hours exist in the data
    hours_in_data = sorted(set(t.entry_date.hour for t in trades))
    print(f'\n4H Kerzen-Stunden in den Daten: {hours_in_data}')
    print(f'Gesamt: {len(trades)} Trades\n')

    # Analysis by entry hour
    print('-' * 100)
    print(f'  {"Stunde":>6s} | {"Trades":>6s} {"Anteil":>6s} | {"Wins":>5s} {"WR":>6s} | '
          f'{"Avg PnL":>8s} {"Sum PnL":>8s} | {"PF":>5s} | {"TP":>4s} {"SL":>4s} {"Other":>5s} | Bewertung')
    print(f'  {"-"*6} + {"-"*6} {"-"*6} + {"-"*5} {"-"*6} + '
          f'{"-"*8} {"-"*8} + {"-"*5} + {"-"*4} {"-"*4} {"-"*5} + {"-"*10}')

    hour_stats = {}
    for hour in hours_in_data:
        ht = [t for t in trades if t.entry_date.hour == hour]
        wins = sum(1 for t in ht if t.total_pnl_percent > 0)
        losses = sum(1 for t in ht if t.total_pnl_percent <= 0)
        wr = wins / len(ht) * 100 if ht else 0
        avg_pnl = np.mean([t.total_pnl_percent * 100 for t in ht])
        sum_pnl = sum(t.total_pnl_percent * 100 for t in ht)

        gross_profit = sum(t.total_pnl_percent for t in ht if t.total_pnl_percent > 0)
        gross_loss = abs(sum(t.total_pnl_percent for t in ht if t.total_pnl_percent <= 0))
        pf = gross_profit / gross_loss if gross_loss > 0 else 999

        tp_count = sum(1 for t in ht if t.exit_reason == 'take_profit')
        sl_count = sum(1 for t in ht if t.exit_reason == 'stop_loss')
        other_count = len(ht) - tp_count - sl_count

        label = 'GUT' if pf > 1.05 else ('OK' if pf > 1.0 else 'SCHLECHT')

        print(f'  {hour:02d}:00 | {len(ht):>6d} {len(ht)/len(trades)*100:>5.1f}% | '
              f'{wins:>5d} {wr:>5.1f}% | '
              f'{avg_pnl:>+7.3f}% {sum_pnl:>+7.1f}% | '
              f'{pf:>5.2f} | '
              f'{tp_count:>4d} {sl_count:>4d} {other_count:>5d} | {label}')

        hour_stats[hour] = {
            'trades': len(ht), 'wr': wr, 'pf': pf, 'sum_pnl': sum_pnl,
            'avg_pnl': avg_pnl, 'wins': wins, 'losses': losses
        }

    # Session groupings
    print('\n' + '=' * 100)
    print('  ANALYSE NACH TRADING-SESSION')
    print('=' * 100)

    sessions = {
        'Asia (00-04 UTC)': [0, 4],
        'Europa (08-12 UTC)': [8, 12],
        'US (16-20 UTC)': [16, 20],
    }

    # Also try broader groupings
    session_groups = {
        'Nacht (00:00-04:00)': [0, 4],
        'Morgen (04:00-08:00)': [4, 8],
        'Mittag (08:00-12:00)': [8, 12],
        'Nachmittag (12:00-16:00)': [12, 16],
        'Abend (16:00-20:00)': [16, 20],
        'Spaet (20:00-00:00)': [20],
    }

    print(f'\n  {"Session":>25s} | {"Trades":>6s} {"Anteil":>6s} | {"WR":>6s} {"PF":>5s} | '
          f'{"Sum PnL":>8s} {"Avg PnL":>8s}')
    print(f'  {"-"*25} + {"-"*6} {"-"*6} + {"-"*6} {"-"*5} + {"-"*8} {"-"*8}')

    for name, hours in session_groups.items():
        st = [t for t in trades if t.entry_date.hour in hours]
        if not st: continue
        wins = sum(1 for t in st if t.total_pnl_percent > 0)
        wr = wins / len(st) * 100
        gp = sum(t.total_pnl_percent for t in st if t.total_pnl_percent > 0)
        gl = abs(sum(t.total_pnl_percent for t in st if t.total_pnl_percent <= 0))
        pf = gp / gl if gl > 0 else 999
        sum_pnl = sum(t.total_pnl_percent * 100 for t in st)
        avg_pnl = np.mean([t.total_pnl_percent * 100 for t in st])
        print(f'  {name:>25s} | {len(st):>6d} {len(st)/len(trades)*100:>5.1f}% | '
              f'{wr:>5.1f}% {pf:>5.2f} | {sum_pnl:>+7.1f}% {avg_pnl:>+7.3f}%')

    # Simulate: What if we skip certain hours?
    print('\n' + '=' * 100)
    print('  SIMULATION: STUNDEN AUSSCHLIESSEN')
    print('=' * 100)

    # Try excluding each hour
    print(f'\n  {"Ausgeschlossen":>20s} | {"Trades":>6s} | {"WR":>6s} {"PF":>5s} | {"Sum PnL":>8s}')
    print(f'  {"-"*20} + {"-"*6} + {"-"*6} {"-"*5} + {"-"*8}')

    # Baseline: all hours
    all_gp = sum(t.total_pnl_percent for t in trades if t.total_pnl_percent > 0)
    all_gl = abs(sum(t.total_pnl_percent for t in trades if t.total_pnl_percent <= 0))
    all_pf = all_gp / all_gl if all_gl > 0 else 999
    all_wr = sum(1 for t in trades if t.total_pnl_percent > 0) / len(trades) * 100
    all_sum = sum(t.total_pnl_percent * 100 for t in trades)
    print(f'  {"Keine (Baseline)":>20s} | {len(trades):>6d} | {all_wr:>5.1f}% {all_pf:>5.2f} | {all_sum:>+7.1f}%')

    for hour in hours_in_data:
        ft = [t for t in trades if t.entry_date.hour != hour]
        if not ft: continue
        wins = sum(1 for t in ft if t.total_pnl_percent > 0)
        wr = wins / len(ft) * 100
        gp = sum(t.total_pnl_percent for t in ft if t.total_pnl_percent > 0)
        gl = abs(sum(t.total_pnl_percent for t in ft if t.total_pnl_percent <= 0))
        pf = gp / gl if gl > 0 else 999
        sum_pnl = sum(t.total_pnl_percent * 100 for t in ft)
        print(f'  {"Ohne "+str(hour)+":00":>20s} | {len(ft):>6d} | {wr:>5.1f}% {pf:>5.2f} | {sum_pnl:>+7.1f}%')

    # Try excluding combinations
    print(f'\n  Kombinations-Ausschluss:')
    print(f'  {"Ausgeschlossen":>25s} | {"Trades":>6s} | {"WR":>6s} {"PF":>5s} | {"Sum PnL":>8s}')
    print(f'  {"-"*25} + {"-"*6} + {"-"*6} {"-"*5} + {"-"*8}')

    combos = [
        ('Nacht 00+04', [0, 4]),
        ('Nacht+Spaet 00+04+20', [0, 4, 20]),
        ('Nur Europa 08+12', [0, 4, 16, 20]),
        ('Nur US 16+20', [0, 4, 8, 12]),
        ('Europa+US 08-20', [0, 4]),
        ('Nur Nacht 00+04', [8, 12, 16, 20]),
    ]

    for name, exclude in combos:
        ft = [t for t in trades if t.entry_date.hour not in exclude]
        if not ft: continue
        wins = sum(1 for t in ft if t.total_pnl_percent > 0)
        wr = wins / len(ft) * 100
        gp = sum(t.total_pnl_percent for t in ft if t.total_pnl_percent > 0)
        gl = abs(sum(t.total_pnl_percent for t in ft if t.total_pnl_percent <= 0))
        pf = gp / gl if gl > 0 else 999
        sum_pnl = sum(t.total_pnl_percent * 100 for t in ft)
        print(f'  {name:>25s} | {len(ft):>6d} | {wr:>5.1f}% {pf:>5.2f} | {sum_pnl:>+7.1f}%')

    # Per-pair breakdown by hour
    print('\n' + '=' * 100)
    print('  PF PRO PAAR UND STUNDE')
    print('=' * 100)

    header = f'  {"Paar":>8s}'
    for h in hours_in_data:
        header += f' | {h:02d}:00'
    header += ' | Gesamt'
    print(header)
    print(f'  {"-"*8}' + ''.join(f' + {"-"*5}' for _ in hours_in_data) + f' + {"-"*6}')

    for pair in ALL_PAIRS:
        pt = [t for t in trades if t.pair == pair]
        if not pt: continue
        line = f'  {pair:>8s}'
        for h in hours_in_data:
            ht = [t for t in pt if t.entry_date.hour == h]
            if not ht:
                line += ' |   - '
            else:
                gp = sum(t.total_pnl_percent for t in ht if t.total_pnl_percent > 0)
                gl = abs(sum(t.total_pnl_percent for t in ht if t.total_pnl_percent <= 0))
                pf = gp / gl if gl > 0 else 999
                line += f' | {pf:>4.2f}'
        # Total
        gp = sum(t.total_pnl_percent for t in pt if t.total_pnl_percent > 0)
        gl = abs(sum(t.total_pnl_percent for t in pt if t.total_pnl_percent <= 0))
        pf = gp / gl if gl > 0 else 999
        line += f' | {pf:>5.2f}'
        print(line)

    print()
