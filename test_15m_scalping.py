"""
Test: 15m Scalping - EURUSD + GBPJPY
=====================================
Strategie auf 15m Timeframe, nur 05:00-20:00 UTC.
ALMA muss angepasst werden: ALMA(42) auf 4H = ~7 Tage = ALMA(672) auf 15m
Wir testen mehrere ALMA-Perioden fuer 15m.

ATR auf 15m berechnet. SL/TP in ATR-Vielfachen.
Daten: 03/2022 - 03/2026 (~4 Jahre)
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

PAIRS = ["EURUSD", "GBPJPY"]
MAJORS = {"EURUSD", "GBPUSD", "AUDUSD", "NZDUSD", "USDCAD", "USDCHF", "USDJPY"}
JPY_PAIRS = {"GBPJPY"}

def get_spread(pair):
    pips = 0.5 if pair in MAJORS else 1.0
    pip_value = 0.01 if pair in JPY_PAIRS else 0.0001
    return pips * pip_value

SPREADS = {pair: get_spread(pair) for pair in PAIRS}

SL_ATR = 1.5
TP_ATR = 2.0
BASE_RISK = 0.01
MAX_DIST = 3.0
PENDING_BARS = 7 * 4 * 4  # 7 Tage * 4 Kerzen/Stunde * ~4 (handels-Stunden-Anteil) -> aber besser in Kalenderzeit
DD_THRESHOLDS = [(-0.15, 0.75), (-0.25, 0.50), (-0.40, 0.25)]

ENTRY_START_HOUR = 5
ENTRY_END_HOUR = 20  # Entries nur 05:00-19:59 UTC


def load_15m_data(folder='data/15mCSV'):
    data = {}
    p = Path(folder)
    for pair in PAIRS:
        f = p / f'{pair}15.csv'
        if not f.exists(): continue
        df = pd.read_csv(f, sep='\t', header=None,
                         names=['datetime', 'open', 'high', 'low', 'close', 'volume'])
        df['datetime'] = pd.to_datetime(df['datetime'])
        df = df.sort_values('datetime').drop_duplicates(subset='datetime')
        df.set_index('datetime', inplace=True)
        data[pair] = df
    return data


def backtest_15m(prepared, baseline, c1, c2, volume, trade_start, trade_end,
                 min_bars, alma_period):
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
        dow = timestamp.dayofweek
        cdate = timestamp.date()
        hour = timestamp.hour

        # Trade management: SL/TP checked on ALL bars (auch nachts)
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

        # Freitags-Pause
        if dow == 4:
            if cdate != last_eq_date: eq.append({'date': timestamp, 'equity': capital}); last_eq_date = cdate
            continue

        # Entry: nur 05:00-19:59 UTC
        if hour < ENTRY_START_HOUR or hour >= ENTRY_END_HOUR:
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
            # Pending in Kalenderzeit: 7 Tage
            if (timestamp - st).days > 7: del pending[pair]; continue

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


def print_results(label, trades, eq, cap, pairs_list):
    if not trades:
        print(f'\n  {label}: KEINE TRADES')
        return

    total = len(trades)
    wins = sum(1 for t in trades if t.total_pnl_percent > 0)
    wr = wins / total * 100 if total > 0 else 0

    m = calc_metrics(trades, eq, cap)
    cd = m['cagr'] / abs(m['max_drawdown']) if m['max_drawdown'] != 0 else 0

    # Holding time
    holding = [(t.exit_date - t.entry_date).total_seconds() / 3600 for t in trades if t.exit_date]
    avg_hold_h = np.mean(holding) if holding else 0

    # Trading days
    trade_dates = set(t.entry_date.date() for t in trades)
    n_days = len(trade_dates) if trade_dates else 1
    tpd = total / n_days

    # ATR info
    atrs = [t.atr_at_entry for t in trades]
    avg_atr = np.mean(atrs)

    # SL/TP in pips
    sl_pips = []
    for t in trades:
        pip_val = 0.01 if t.pair in JPY_PAIRS else 0.0001
        sl_pips.append(abs(t.entry_price - t.initial_sl) / pip_val)
    avg_sl_pips = np.mean(sl_pips)

    print(f'\n  {label}')
    print(f'  {"="*len(label)}')
    print(f'  Endkapital:    ${cap:>12,.0f}')
    print(f'  CAGR:          {m["cagr"]:>+.1f}%')
    print(f'  MaxDD:         {m["max_drawdown"]:.1f}%')
    print(f'  C/D:           {cd:.2f}')
    print(f'  PF:            {m["profit_factor"]:.2f}')
    print(f'  Trades:        {total}')
    print(f'  WR:            {wr:.1f}%')
    print(f'  Trades/Tag:    {tpd:.1f}')
    print(f'  Avg Holding:   {avg_hold_h:.1f}h ({avg_hold_h/24:.1f} Tage)')
    print(f'  Avg ATR:       {avg_atr:.5f}')
    print(f'  Avg SL:        {avg_sl_pips:.1f} Pips')

    # Exits
    reasons = {}
    for t in trades:
        r = t.exit_reason or 'unknown'
        reasons[r] = reasons.get(r, 0) + 1
    print(f'  Exits:         ', end='')
    for r, c in sorted(reasons.items(), key=lambda x: -x[1]):
        print(f'{r}={c}({c/total*100:.0f}%) ', end='')
    print()

    # Spread impact
    for pair in pairs_list:
        pt = [t for t in trades if t.pair == pair]
        if not pt: continue
        pip_val = 0.01 if pair in JPY_PAIRS else 0.0001
        avg_atr_pair = np.mean([t.atr_at_entry for t in pt])
        spread_pips = 0.5 if pair in MAJORS else 1.0
        spread_abs = spread_pips * pip_val
        impact = spread_abs / avg_atr_pair * 100
        print(f'  Spread-Impact {pair}: {spread_pips} Pips / ATR {avg_atr_pair:.5f} = {impact:.1f}%')

    # Per pair
    print(f'\n  Pro Paar:')
    for pair in pairs_list:
        pt = [t for t in trades if t.pair == pair]
        if not pt: continue
        pw = sum(1 for t in pt if t.total_pnl_percent > 0)
        pnl = sum(t.total_pnl_percent * 100 for t in pt)
        gp = sum(t.total_pnl_percent for t in pt if t.total_pnl_percent > 0)
        gl = abs(sum(t.total_pnl_percent for t in pt if t.total_pnl_percent <= 0))
        pf = gp / gl if gl > 0 else 999
        marker = '+' if pnl > 0 else '-'
        print(f'    {pair}: {len(pt):>4d} Trades, WR {pw/len(pt)*100:.0f}%, PF {pf:.2f}, PnL {pnl:>+7.1f}% {marker}')

    # Yearly
    yearly = {}
    for t in trades:
        if t.exit_date:
            y = t.exit_date.year
            if y not in yearly: yearly[y] = 0
            yearly[y] += t.total_pnl_percent * 100
    print(f'\n  Jaehrlich:')
    for y in sorted(yearly.keys()):
        marker = '+' if yearly[y] > 0 else '-'
        print(f'    {y}: {yearly[y]:>+7.1f}% {marker}')

    return m


if __name__ == '__main__':
    print('=' * 100)
    print('  15m SCALPING TEST: EURUSD + GBPJPY')
    print('  Entries nur 05:00-19:59 UTC, SL/TP Management 24h')
    print('  Daten: 03/2022 - 03/2026')
    print('=' * 100)

    print('\nLade 15m Daten...')
    data = load_15m_data('data/15mCSV')
    for pair, df in data.items():
        print(f'  {pair}: {len(df)} Bars, {df.index[0]} bis {df.index[-1]}')

    # ALMA Perioden fuer 15m
    # ALMA(42) auf 4H = 42 * 16 = 672 Bars auf 15m (~7 Tage)
    # Testen: kuerzere und laengere Perioden
    alma_periods = [
        (48, '~12h'),
        (96, '~1d'),
        (192, '~2d'),
        (384, '~4d'),
        (672, '~7d (=4H ALMA42)'),
        (960, '~10d'),
    ]

    c1 = CONFIRMATIONS['cci'](period=20)
    c2 = CONFIRMATIONS['stochastic'](k_period=14, d_period=3, smooth=5)
    vol = VOLUME_INDICATORS['wae']()

    results = []

    for alma_p, alma_label in alma_periods:
        print(f'\n{"="*100}')
        print(f'  ALMA({alma_p}) = {alma_label}')
        print(f'{"="*100}')

        baseline = BASELINES['alma'](period=alma_p)
        prepared = {}
        for pair in data:
            df = data[pair].copy()
            df['atr'] = calculate_atr(df, config.ATR_PERIOD)
            df = baseline.calculate(df)
            df = c1.calculate(df)
            df = c2.calculate(df)
            df = vol.calculate(df)
            prepared[pair] = df

        trades, eq, cap = backtest_15m(prepared, baseline, c1, c2, vol,
                                        '2022-07-01', '2025-12-31',
                                        min_bars=alma_p, alma_period=alma_p)

        m = print_results(f'ALMA({alma_p}) = {alma_label}', trades, eq, cap, PAIRS)
        if m:
            cd = m['cagr'] / abs(m['max_drawdown']) if m['max_drawdown'] != 0 else 0
            results.append((alma_p, alma_label, m, cd, len(trades), cap))

    # Summary table
    print('\n' + '=' * 100)
    print('  ZUSAMMENFASSUNG: 15m ALMA Perioden')
    print('=' * 100)
    print(f'  {"ALMA":>6s} {"~Zeit":>18s} | {"CAGR":>7s} {"MaxDD":>7s} {"C/D":>5s} {"PF":>5s} | '
          f'{"Trades":>6s} {"WR":>5s} | {"Endkapital":>12s}')
    print(f'  {"-"*6} {"-"*18} + {"-"*7} {"-"*7} {"-"*5} {"-"*5} + {"-"*6} {"-"*5} + {"-"*12}')

    for alma_p, label, m, cd, n_trades, cap in results:
        wr_val = m.get('win_rate', 0)
        if wr_val == 0 and n_trades > 0:
            # calc from trades not available here, use PF approximation
            wr_val = 0
        print(f'  {alma_p:>6d} {label:>18s} | {m["cagr"]:>+6.1f}% {m["max_drawdown"]:>6.1f}% {cd:>5.2f} {m["profit_factor"]:>5.2f} | '
              f'{n_trades:>6d}       | ${cap:>10,.0f}')

    print()
