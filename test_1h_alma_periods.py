"""
Test: Verschiedene ALMA Perioden auf 1H, OHNE BE, 27 Paare
===========================================================
ALMA Perioden: 10, 20, 30, 40, 50, 70 (Referenz)
Ohne BE, mit Spread (0.5/1.0 Pips), Risk 1%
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
    "AUDCAD", "AUDCHF", "AUDJPY", "AUDNZD", "AUDUSD",
    "CADCHF", "CADJPY", "CHFJPY",
    "EURAUD", "EURCAD", "EURCHF", "EURGBP", "EURJPY", "EURNZD", "EURUSD",
    "GBPAUD", "GBPCAD", "GBPCHF", "GBPJPY", "GBPNZD", "GBPUSD",
    "NZDCAD", "NZDCHF", "NZDJPY", "NZDUSD",
    "USDCAD", "USDCHF", "USDJPY",
])
# GBPJPY hat nur 4H Daten -> wird beim Laden uebersprungen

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

ALMA_PERIODS = [10, 20, 30, 40, 50, 70]


def load_1h_data(folder='data/1HCSV'):
    data = {}
    p = Path(folder)
    for pair in ALL_PAIRS:
        f60 = p / f'{pair}60.csv'
        if not f60.exists():
            continue
        df = pd.read_csv(f60, sep='\t', header=None,
                         names=['datetime', 'open', 'high', 'low', 'close', 'volume'])
        df['datetime'] = pd.to_datetime(df['datetime'])
        df = df.sort_values('datetime').drop_duplicates(subset='datetime')
        df.set_index('datetime', inplace=True)
        # Nur 60min Daten (GBPJPY hat 240min)
        if len(df) > 0:
            diffs = df.index.to_series().diff().dropna()
            median_diff = diffs.median().total_seconds() / 60
            if median_diff > 90:
                print(f'  {pair}: median diff={median_diff:.0f}min -> SKIP (nicht 1H)')
                continue
        data[pair] = df
    return data


def backtest_1h_nobe(prepared, baseline, c1, c2, volume, trade_start, trade_end, min_bars=70):
    capital = config.INITIAL_CAPITAL
    peak_equity = capital
    ts = pd.Timestamp(trade_start)
    te = pd.Timestamp(trade_end)
    trades = []
    eq = []
    open_t = {}
    pending = {}
    last_eq_date = None

    def get_risk():
        dd = (capital - peak_equity) / peak_equity if peak_equity > 0 else 0
        risk = BASE_RISK
        for dd_level, risk_scale in DD_THRESHOLDS:
            if dd < dd_level:
                risk = BASE_RISK * risk_scale
                break
        return risk

    all_timestamps = sorted(set().union(*[set(df.index.tolist()) for df in prepared.values()]))
    idx_maps = {}
    for pair, df in prepared.items():
        idx_maps[pair] = {ts_val: i for i, ts_val in enumerate(df.index)}

    for timestamp in all_timestamps:
        if timestamp < ts or timestamp > te:
            continue

        day_of_week = timestamp.dayofweek
        current_date = timestamp.date()

        for pair in list(open_t.keys()):
            if pair not in idx_maps or timestamp not in idx_maps[pair]:
                continue
            idx = idx_maps[pair][timestamp]
            df = prepared[pair]
            trade = open_t[pair]
            high = df['high'].iat[idx]
            low = df['low'].iat[idx]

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
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL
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
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL
                        trade.tp_date = timestamp; trade.tp_price = tp
                        _close_remaining(trade, timestamp, tp, 'take_profit', trade.risk_used, 1.0)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade); del open_t[pair]; continue

        if capital > peak_equity:
            peak_equity = capital

        if day_of_week == 4:
            if current_date != last_eq_date:
                eq.append({'date': timestamp, 'equity': capital}); last_eq_date = current_date
            continue

        for pair in prepared:
            if pair in open_t:
                continue
            if pair not in idx_maps or timestamp not in idx_maps[pair]:
                continue
            idx = idx_maps[pair][timestamp]
            df = prepared[pair]
            if idx < min_bars:
                continue

            bs = baseline.get_signal(df, idx)
            if bs != Signal.NEUTRAL:
                pending[pair] = (bs, timestamp)
            if pair not in pending:
                continue
            p_dir, signal_time = pending[pair]
            if (timestamp - signal_time).days > PENDING_DAYS:
                del pending[pair]; continue

            cp = df['close'].iat[idx]
            bv = baseline.get_baseline_value(df, idx)
            if bv != bv:
                continue
            if p_dir == Signal.LONG and cp <= bv:
                del pending[pair]; continue
            if p_dir == Signal.SHORT and cp >= bv:
                del pending[pair]; continue
            if c1.get_signal(df, idx) != p_dir:
                continue
            if c2.get_signal(df, idx) != p_dir:
                continue
            if not volume.has_volume(df, idx):
                continue
            atr = df['atr'].iat[idx]
            if atr != atr or atr <= 0:
                continue
            if abs(cp - bv) / atr > MAX_DIST:
                continue

            spread = SPREADS[pair]
            entry_price = cp + spread if p_dir == Signal.LONG else cp - spread
            sl = entry_price - atr * SL_ATR if p_dir == Signal.LONG else entry_price + atr * SL_ATR
            trade = Trade(pair=pair, entry_date=timestamp, entry_price=entry_price,
                          direction=p_dir, initial_sl=sl, atr_at_entry=atr)
            trade.risk_used = get_risk()
            open_t[pair] = trade
            del pending[pair]

        if current_date != last_eq_date:
            eq.append({'date': timestamp, 'equity': capital}); last_eq_date = current_date

    for pair, trade in open_t.items():
        df = prepared[pair]
        fp = df['close'].iloc[-1]; fd = df.index[-1]
        if trade.state == TradeState.OPEN:
            _close_trade(trade, fd, fp, 'end_of_data', trade.risk_used)
        else:
            _close_remaining(trade, fd, fp, 'end_of_data', trade.risk_used, 1.0)
        capital += capital * trade.total_pnl_percent
        trades.append(trade)

    return trades, eq, capital


if __name__ == '__main__':
    print('=' * 110)
    print('  1H ALMA-PERIODEN TEST: 27 Paare, OHNE BE, mit Spread')
    print('=' * 110)

    print('\nLade 1H Daten...')
    h1_data = load_1h_data('data/1HCSV')
    print(f'{len(h1_data)} Paare geladen')

    c1 = CONFIRMATIONS['cci'](period=20)
    c2 = CONFIRMATIONS['stochastic'](k_period=14, d_period=3, smooth=5)
    vol = VOLUME_INDICATORS['wae']()

    results = []

    for alma_period in ALMA_PERIODS:
        print(f'\n{"-"*110}')
        print(f'  ALMA({alma_period}) - {alma_period} 1H-Kerzen = ~{alma_period/24:.1f} Tage')
        print(f'{"-"*110}')

        baseline = BASELINES['alma'](period=alma_period)

        prepared = {}
        for pair in h1_data:
            df = h1_data[pair].copy()
            df = df[(df.index >= '2010-01-01') & (df.index <= '2025-12-31')]
            if len(df) < 100:
                continue
            df['atr'] = calculate_atr(df, config.ATR_PERIOD)
            df = baseline.calculate(df)
            df = c1.calculate(df)
            df = c2.calculate(df)
            df = vol.calculate(df)
            prepared[pair] = df

        print(f'  {len(prepared)} Paare, Backtest...', flush=True)
        trades, eq, final_cap = backtest_1h_nobe(
            prepared, baseline, c1, c2, vol, '2010-01-01', '2025-12-31', min_bars=alma_period)

        m = calc_metrics(trades, eq, final_cap)
        total = len(trades)
        wins = sum(1 for t in trades if t.total_pnl_percent > 0)
        wr = wins / total * 100 if total > 0 else 0
        cd = m['cagr'] / abs(m['max_drawdown']) if m['max_drawdown'] != 0 else 0

        # Pair breakdown
        pair_stats = {}
        for t in trades:
            if t.pair not in pair_stats:
                pair_stats[t.pair] = []
            pair_stats[t.pair].append(t)
        pos_pairs = 0
        for pair, pt in pair_stats.items():
            ppnl = sum(t.total_pnl_percent for t in pt)
            if ppnl > 0:
                pos_pairs += 1

        print(f'    Endkapital:  ${final_cap:,.0f}')
        print(f'    CAGR:        {m["cagr"]:+.1f}%')
        print(f'    MaxDD:       {m["max_drawdown"]:.1f}%')
        print(f'    C/D:         {cd:.2f}')
        print(f'    PF:          {m["profit_factor"]:.2f}')
        print(f'    Trades:      {total}')
        print(f'    WR:          {wr:.1f}%')
        print(f'    Prof. Paare: {pos_pairs}/{len(pair_stats)}')

        # Top 5 / Bottom 5 Paare
        pair_pnl = []
        for pair, pt in pair_stats.items():
            ppnl = sum(t.total_pnl_percent * 100 for t in pt)
            pair_pnl.append((pair, ppnl, len(pt)))
        pair_pnl.sort(key=lambda x: x[1], reverse=True)

        print(f'    Top 5:  ', end='')
        for p, pnl, cnt in pair_pnl[:5]:
            print(f'{p}({pnl:+.0f}%) ', end='')
        print()
        print(f'    Worst 5:', end='')
        for p, pnl, cnt in pair_pnl[-5:]:
            print(f' {p}({pnl:+.0f}%)', end='')
        print()

        results.append({
            'period': alma_period,
            'days': alma_period / 24,
            'cagr': m['cagr'],
            'dd': m['max_drawdown'],
            'cd': cd,
            'pf': m['profit_factor'],
            'trades': total,
            'wr': wr,
            'pos_pairs': pos_pairs,
            'total_pairs': len(pair_stats),
            'cap': final_cap,
        })

    # Zusammenfassung
    print('\n' + '=' * 110)
    print('  ZUSAMMENFASSUNG: ALMA Perioden auf 1H (ohne BE)')
    print('=' * 110)
    print(f'  {"ALMA":>6s} {"~Tage":>6s} | {"CAGR":>8s} {"MaxDD":>8s} {"C/D":>6s} {"PF":>6s} | '
          f'{"Trades":>7s} {"WR":>6s} | {"Prof":>5s} {"Endkap":>14s}')
    print(f'  {"-"*6} {"-"*6} + {"-"*8} {"-"*8} {"-"*6} {"-"*6} + '
          f'{"-"*7} {"-"*6} + {"-"*5} {"-"*14}')

    for r in results:
        marker = ' ***' if r['pf'] > 1.0 else ''
        print(f'  {r["period"]:>6d} {r["days"]:>5.1f}d | '
              f'{r["cagr"]:>+7.1f}% {r["dd"]:>7.1f}% {r["cd"]:>6.2f} {r["pf"]:>6.2f} | '
              f'{r["trades"]:>7d} {r["wr"]:>5.1f}% | '
              f'{r["pos_pairs"]:>2d}/{r["total_pairs"]:<2d} ${r["cap"]:>12,.0f}{marker}')

    print()
