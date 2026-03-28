"""
Test: 4H Top 15 - Mit Zeitfilter (Block 00, 04, 20 UTC) vs Ohne
================================================================
Vergleich: Baseline (alle Stunden) vs Moderat (nur 08, 12, 16 UTC)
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


def backtest_4h(prepared, baseline, c1, c2, volume, trade_start, trade_end, min_bars,
                blocked_hours=None):
    capital = config.INITIAL_CAPITAL
    peak = capital
    ts = pd.Timestamp(trade_start); te = pd.Timestamp(trade_end)
    trades = []; eq = []; open_t = {}; pending = {}; last_eq_date = None
    blocked = set(blocked_hours) if blocked_hours else set()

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

        # Trade management runs on ALL candles (no hour filter)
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

        # Entry: hour filter applies here
        if timestamp.hour not in blocked:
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


def print_full_results(label, trades, eq, cap):
    m = calc_metrics(trades, eq, cap)
    total = len(trades)
    wins = sum(1 for t in trades if t.total_pnl_percent > 0)
    wr = wins / total * 100 if total > 0 else 0
    cd = m['cagr'] / abs(m['max_drawdown']) if m['max_drawdown'] != 0 else 0

    print(f'\n  {label}')
    print(f'  {"="*len(label)}')
    print(f'  Endkapital:    ${cap:>12,.0f}')
    print(f'  CAGR:          {m["cagr"]:>+.1f}%')
    print(f'  MaxDD:         {m["max_drawdown"]:.1f}%')
    print(f'  C/D:           {cd:.2f}')
    print(f'  PF:            {m["profit_factor"]:.2f}')
    print(f'  Trades:        {total}')
    print(f'  WR:            {wr:.1f}%')
    print(f'  Trades/Tag:    {total/16/252:.1f}')

    # Profitable pairs
    ps = {}
    for t in trades:
        if t.pair not in ps: ps[t.pair] = 0
        ps[t.pair] += t.total_pnl_percent
    pp = sum(1 for v in ps.values() if v > 0)
    print(f'  Prof. Paare:   {pp}/{len(ps)}')

    # Exits
    reasons = {}
    for t in trades:
        r = t.exit_reason or 'unknown'
        reasons[r] = reasons.get(r, 0) + 1
    print(f'  Exits:         ', end='')
    for r, c in sorted(reasons.items(), key=lambda x: -x[1]):
        print(f'{r}={c}({c/total*100:.0f}%) ', end='')
    print()

    # Yearly
    yearly = {}
    for t in trades:
        if t.exit_date:
            y = t.exit_date.year
            if y not in yearly: yearly[y] = 0
            yearly[y] += t.total_pnl_percent * 100
    pos_years = sum(1 for v in yearly.values() if v > 0)
    print(f'  Pos. Jahre:    {pos_years}/{len(yearly)}')

    print(f'\n  Jaehrlich:')
    for y in sorted(yearly.keys()):
        marker = '+' if yearly[y] > 0 else '-'
        print(f'    {y}: {yearly[y]:>+7.1f}% {marker}')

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
    print(f'\n  Pos. Monate:   {pos_months}/{len(mr)} ({pos_months/len(mr)*100:.0f}%)')
    print(f'  Avg Monat:     {avg_month:+.2f}%')

    # Per pair PnL
    print(f'\n  PnL pro Paar:')
    for pair in sorted(ps.keys(), key=lambda x: -ps[x]):
        pt = [t for t in trades if t.pair == pair]
        pw = sum(1 for t in pt if t.total_pnl_percent > 0)
        pwr = pw / len(pt) * 100
        marker = '+' if ps[pair] > 0 else '-'
        print(f'    {pair}: {len(pt):>4d} Trades, WR {pwr:.0f}%, PnL {ps[pair]*100:>+7.1f}% {marker}')

    # Max loss streak
    max_loss_streak = 0; cl = 0
    for t in trades:
        if t.total_pnl_percent <= 0: cl += 1; max_loss_streak = max(max_loss_streak, cl)
        else: cl = 0
    print(f'\n  Max Loss Streak: {max_loss_streak}')

    # Holding time
    holding = [(t.exit_date - t.entry_date).total_seconds() / 3600 for t in trades if t.exit_date]
    avg_hold = np.mean(holding) if holding else 0
    print(f'  Avg Holding:     {avg_hold/24:.1f} Tage')

    return m, cd


if __name__ == '__main__':
    print('=' * 100)
    print('  4H TOP 15: ZEITFILTER VERGLEICH')
    print('  Baseline (alle Stunden) vs Moderat (Block 00, 04, 20 UTC)')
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

    # Test 1: Baseline (no filter)
    print('\n' + '-' * 100)
    t1, eq1, cap1 = backtest_4h(prepared, baseline, c1, c2, vol,
                                 '2010-01-01', '2025-12-31', min_bars=ALMA_PERIOD,
                                 blocked_hours=None)
    m1, cd1 = print_full_results('BASELINE: Alle Stunden (00-20 UTC)', t1, eq1, cap1)

    # Test 2: Moderat (block 00, 04, 20)
    print('\n' + '-' * 100)
    t2, eq2, cap2 = backtest_4h(prepared, baseline, c1, c2, vol,
                                 '2010-01-01', '2025-12-31', min_bars=ALMA_PERIOD,
                                 blocked_hours=[0, 4, 20])
    m2, cd2 = print_full_results('ZEITFILTER: Nur 08, 12, 16 UTC (Block 00, 04, 20)', t2, eq2, cap2)

    # Summary comparison
    print('\n' + '=' * 100)
    print('  DIREKTVERGLEICH')
    print('=' * 100)
    print(f'  {"Metrik":>20s} | {"Baseline":>12s} | {"Zeitfilter":>12s} | {"Diff":>10s}')
    print(f'  {"-"*20} + {"-"*12} + {"-"*12} + {"-"*10}')
    print(f'  {"CAGR":>20s} | {m1["cagr"]:>+11.1f}% | {m2["cagr"]:>+11.1f}% | {m2["cagr"]-m1["cagr"]:>+9.1f}%')
    print(f'  {"MaxDD":>20s} | {m1["max_drawdown"]:>11.1f}% | {m2["max_drawdown"]:>11.1f}% | {m2["max_drawdown"]-m1["max_drawdown"]:>+9.1f}%')
    print(f'  {"C/D":>20s} | {cd1:>12.2f} | {cd2:>12.2f} | {cd2-cd1:>+10.2f}')
    print(f'  {"PF":>20s} | {m1["profit_factor"]:>12.2f} | {m2["profit_factor"]:>12.2f} | {m2["profit_factor"]-m1["profit_factor"]:>+10.2f}')
    print(f'  {"Trades":>20s} | {len(t1):>12d} | {len(t2):>12d} | {len(t2)-len(t1):>+10d}')
    wr1 = sum(1 for t in t1 if t.total_pnl_percent > 0) / len(t1) * 100
    wr2 = sum(1 for t in t2 if t.total_pnl_percent > 0) / len(t2) * 100
    print(f'  {"WR":>20s} | {wr1:>11.1f}% | {wr2:>11.1f}% | {wr2-wr1:>+9.1f}%')
    print(f'  {"Endkapital":>20s} | ${cap1:>10,.0f} | ${cap2:>10,.0f} |')

    print()
