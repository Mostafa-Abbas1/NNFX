"""
Test: 1H-Strategie Top 10 Paare - BE mit 2-Kerzen Delay
========================================================
BE ist fuer Entry-Kerze + naechste Kerze pausiert.
Spezialfall: Wenn waehrend Pause 0.10 ATR erreicht UND Preis zurueck
auf/unter BE-Level -> Close zum aktuellen Preis.
Nach Pause: normales BE mit Session-Filter (06-24 UTC).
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
    "GBPUSD", "USDJPY", "NZDUSD", "EURAUD", "EURJPY",
    "EURUSD", "GBPAUD", "AUDJPY", "USDCHF", "AUDUSD",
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
TRAIL_ATR = 2.0
BE_TRIGGER = 0.10
BE_BUFFER = 0.05
BE_START = 6
BE_END = 24
BASE_RISK = 0.01
MAX_DIST = 3.0
PENDING_DAYS = 7
DD_THRESHOLDS = [(-0.15, 0.75), (-0.25, 0.50), (-0.40, 0.25)]
BE_DELAY_BARS = 2  # Entry-Kerze + 1 weitere = 2 Kerzen Pause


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
        data[pair] = df
    return data


def backtest_1h(prepared, trade_start, trade_end):
    capital = config.INITIAL_CAPITAL
    peak_equity = capital
    ts = pd.Timestamp(trade_start)
    te = pd.Timestamp(trade_end)
    trades = []
    eq = []
    open_t = {}
    pending = {}
    # Track bars since entry and whether trigger was hit during pause
    trade_bars = {}       # pair -> number of bars seen (including entry bar)
    pause_triggered = {}  # pair -> True if 0.10 ATR was reached during pause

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

    total_bars = len(all_timestamps)
    last_progress = -1
    last_eq_date = None
    special_closes = 0  # Counter for special case closes

    for bar_num, timestamp in enumerate(all_timestamps):
        if timestamp < ts or timestamp > te:
            continue

        progress = bar_num * 10 // total_bars
        if progress > last_progress:
            last_progress = progress
            print(f'    {progress*10}%...', flush=True)

        hour = timestamp.hour
        day_of_week = timestamp.dayofweek
        current_date = timestamp.date()
        be_session_ok = BE_START <= hour < BE_END

        for pair in list(open_t.keys()):
            if pair not in idx_maps or timestamp not in idx_maps[pair]:
                continue
            idx = idx_maps[pair][timestamp]
            df = prepared[pair]
            trade = open_t[pair]
            close = df['close'].iat[idx]
            high = df['high'].iat[idx]
            low = df['low'].iat[idx]
            cur_atr = df['atr'].iat[idx]
            if cur_atr != cur_atr:
                cur_atr = trade.atr_at_entry

            if trade.state == TradeState.OPEN:
                # Increment bar counter
                trade_bars[pair] = trade_bars.get(pair, 0) + 1
                bars_since_entry = trade_bars[pair]
                in_pause = bars_since_entry <= BE_DELAY_BARS

                if trade.direction == Signal.LONG:
                    # SL check
                    if low <= trade.current_sl:
                        _close_trade(trade, timestamp, trade.current_sl, 'stop_loss', trade.risk_used)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        trade_bars.pop(pair, None)
                        pause_triggered.pop(pair, None)
                        continue
                    # TP check
                    tp = trade.entry_price + trade.atr_at_entry * TP_ATR
                    if high >= tp:
                        sl_d = abs(trade.entry_price - trade.initial_sl)
                        r = (tp - trade.entry_price) / sl_d if sl_d > 0 else 0
                        trade.partial_pnl_percent = trade.risk_used * r * 1.0
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL
                        trade.tp_date = timestamp
                        trade.tp_price = tp
                        _close_remaining(trade, timestamp, tp, 'take_profit', trade.risk_used, 1.0)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        trade_bars.pop(pair, None)
                        pause_triggered.pop(pair, None)
                        continue

                    # BE Logic with delay
                    be_trigger_price = trade.entry_price + BE_TRIGGER * trade.atr_at_entry
                    be_sl_target = trade.entry_price - BE_BUFFER * trade.atr_at_entry

                    if in_pause:
                        # During pause: track if trigger was hit
                        if high >= be_trigger_price:
                            pause_triggered[pair] = True
                        # Special case: trigger was hit AND price back at/below BE level
                        if pause_triggered.get(pair, False) and close <= be_sl_target:
                            _close_trade(trade, timestamp, close, 'be_delay_special', trade.risk_used)
                            capital += capital * trade.total_pnl_percent
                            trades.append(trade)
                            del open_t[pair]
                            trade_bars.pop(pair, None)
                            pause_triggered.pop(pair, None)
                            special_closes += 1
                            continue
                    else:
                        # After pause: normal BE with session filter
                        if be_session_ok:
                            if trade.current_sl < be_sl_target:
                                if high >= be_trigger_price:
                                    trade.current_sl = be_sl_target

                else:  # SHORT
                    # SL check
                    if high >= trade.current_sl:
                        _close_trade(trade, timestamp, trade.current_sl, 'stop_loss', trade.risk_used)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        trade_bars.pop(pair, None)
                        pause_triggered.pop(pair, None)
                        continue
                    # TP check
                    tp = trade.entry_price - trade.atr_at_entry * TP_ATR
                    if low <= tp:
                        sl_d = abs(trade.entry_price - trade.initial_sl)
                        r = (trade.entry_price - tp) / sl_d if sl_d > 0 else 0
                        trade.partial_pnl_percent = trade.risk_used * r * 1.0
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL
                        trade.tp_date = timestamp
                        trade.tp_price = tp
                        _close_remaining(trade, timestamp, tp, 'take_profit', trade.risk_used, 1.0)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        trade_bars.pop(pair, None)
                        pause_triggered.pop(pair, None)
                        continue

                    # BE Logic with delay
                    be_trigger_price = trade.entry_price - BE_TRIGGER * trade.atr_at_entry
                    be_sl_target = trade.entry_price + BE_BUFFER * trade.atr_at_entry

                    if in_pause:
                        if low <= be_trigger_price:
                            pause_triggered[pair] = True
                        if pause_triggered.get(pair, False) and close >= be_sl_target:
                            _close_trade(trade, timestamp, close, 'be_delay_special', trade.risk_used)
                            capital += capital * trade.total_pnl_percent
                            trades.append(trade)
                            del open_t[pair]
                            trade_bars.pop(pair, None)
                            pause_triggered.pop(pair, None)
                            special_closes += 1
                            continue
                    else:
                        if be_session_ok:
                            if trade.current_sl > be_sl_target:
                                if low <= be_trigger_price:
                                    trade.current_sl = be_sl_target

            elif trade.state == TradeState.PARTIAL:
                if trade.direction == Signal.LONG:
                    if low <= trade.current_sl:
                        _close_remaining(trade, timestamp, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        trade_bars.pop(pair, None)
                        pause_triggered.pop(pair, None)
                        continue
                    ns = close - cur_atr * TRAIL_ATR
                    if ns > trade.current_sl:
                        trade.current_sl = ns
                else:
                    if high >= trade.current_sl:
                        _close_remaining(trade, timestamp, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        trade_bars.pop(pair, None)
                        pause_triggered.pop(pair, None)
                        continue
                    ns = close + cur_atr * TRAIL_ATR
                    if ns < trade.current_sl:
                        trade.current_sl = ns

        if capital > peak_equity:
            peak_equity = capital

        if day_of_week == 4:
            if current_date != last_eq_date:
                eq.append({'date': timestamp, 'equity': capital})
                last_eq_date = current_date
            continue

        for pair in prepared:
            if pair in open_t:
                continue
            if pair not in idx_maps or timestamp not in idx_maps[pair]:
                continue
            idx = idx_maps[pair][timestamp]
            df = prepared[pair]
            if idx < 70:
                continue

            bs = baseline.get_signal(df, idx)
            if bs != Signal.NEUTRAL:
                pending[pair] = (bs, timestamp)
            if pair not in pending:
                continue
            p_dir, signal_time = pending[pair]
            if (timestamp - signal_time).days > PENDING_DAYS:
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

            current_risk = get_risk()
            sl = entry_price - atr * SL_ATR if p_dir == Signal.LONG else entry_price + atr * SL_ATR
            trade = Trade(pair=pair, entry_date=timestamp, entry_price=entry_price,
                          direction=p_dir, initial_sl=sl, atr_at_entry=atr)
            trade.risk_used = current_risk
            open_t[pair] = trade
            trade_bars[pair] = 0  # Will be incremented to 1 on first bar check
            pause_triggered[pair] = False
            del pending[pair]

        if current_date != last_eq_date:
            eq.append({'date': timestamp, 'equity': capital})
            last_eq_date = current_date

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

    return trades, eq, capital, special_closes


if __name__ == '__main__':
    print('=' * 110)
    print('  1H-STRATEGIE: TOP 10 PAARE - BE MIT 2-KERZEN DELAY')
    print('=' * 110)

    print(f'\n  Paare: {", ".join(ALL_PAIRS)}')
    print(f'  Spread: Majors 0.5 Pips, Crosses 1.0 Pips')
    print(f'  Risk: {BASE_RISK*100:.1f}% | SL: {SL_ATR} ATR | TP: {TP_ATR} ATR')
    print(f'  BE: Trigger={BE_TRIGGER} ATR, Buffer={BE_BUFFER} ATR, Session {BE_START}-{BE_END} UTC')
    print(f'  BE-Delay: {BE_DELAY_BARS} Kerzen Pause nach Entry')
    print(f'  Spezialfall: Trigger in Pause + Preis zurueck auf BE -> Close zum aktuellen Preis')

    print('\nLade Daten...')
    h1_data = load_1h_data('data/1HCSV')

    baseline = BASELINES['alma'](period=70)
    c1 = CONFIRMATIONS['cci'](period=20)
    c2 = CONFIRMATIONS['stochastic'](k_period=14, d_period=3, smooth=5)
    volume = VOLUME_INDICATORS['wae']()

    prepared = {}
    for pair in ALL_PAIRS:
        if pair not in h1_data:
            continue
        df = h1_data[pair].copy()
        df = df[(df.index >= '2010-01-01') & (df.index <= '2025-12-31')]
        if len(df) < 100:
            continue
        df['atr'] = calculate_atr(df, config.ATR_PERIOD)
        df = baseline.calculate(df)
        df = c1.calculate(df)
        df = c2.calculate(df)
        df = volume.calculate(df)
        prepared[pair] = df

    print(f'{len(prepared)} Paare vorbereitet')

    print('\nBacktest...')
    trades, eq, final_cap, special_closes = backtest_1h(prepared, '2010-01-01', '2025-12-31')

    # =====================================================
    # ERGEBNISSE
    # =====================================================
    m = calc_metrics(trades, eq, final_cap)
    total = len(trades)
    wins = sum(1 for t in trades if t.total_pnl_percent > 0)
    losses = sum(1 for t in trades if t.total_pnl_percent < 0)
    be_exits = sum(1 for t in trades if t.total_pnl_percent == 0)
    wr = wins / total * 100 if total > 0 else 0
    ratio = m['cagr'] / abs(m['max_drawdown']) if m['max_drawdown'] != 0 else 0

    longs = [t for t in trades if t.direction == Signal.LONG]
    shorts = [t for t in trades if t.direction == Signal.SHORT]

    print('\n' + '=' * 110)
    print('  ERGEBNISSE: TOP 10 - BE MIT 2-KERZEN DELAY')
    print('=' * 110)

    print(f'\n  PERFORMANCE:')
    print(f'    Startkapital:       ${config.INITIAL_CAPITAL:,.0f}')
    print(f'    Endkapital:         ${final_cap:,.0f}')
    print(f'    CAGR:               {m["cagr"]:+.1f}%')
    print(f'    Max Drawdown:       {m["max_drawdown"]:.1f}%')
    print(f'    C/D Ratio:          {ratio:.2f}')
    print(f'    Profit Factor:      {m["profit_factor"]:.2f}')

    print(f'\n  TRADES:')
    print(f'    Total:              {total}')
    print(f'    Gewinner:           {wins} ({wr:.1f}%)')
    print(f'    Verlierer:          {losses}')
    print(f'    Breakeven:          {be_exits}')
    print(f'    Spezialfall-Closes: {special_closes}')
    if longs:
        print(f'    Long:               {len(longs)} ({sum(1 for t in longs if t.total_pnl_percent > 0)/len(longs)*100:.1f}% Win)')
    if shorts:
        print(f'    Short:              {len(shorts)} ({sum(1 for t in shorts if t.total_pnl_percent > 0)/len(shorts)*100:.1f}% Win)')

    r_values = [t.r_multiple for t in trades]
    pnl_values = [t.total_pnl_percent * 100 for t in trades]
    win_pnl = [p for p in pnl_values if p > 0]
    loss_pnl = [p for p in pnl_values if p < 0]
    holding = [(t.exit_date - t.entry_date).total_seconds() / 3600 for t in trades if t.exit_date]

    print(f'\n  R-MULTIPLE & PnL:')
    print(f'    Avg R:              {np.mean(r_values):.3f}')
    if win_pnl:
        print(f'    Avg Win:            {np.mean(win_pnl):.3f}%')
    if loss_pnl:
        print(f'    Avg Loss:           {np.mean(loss_pnl):.3f}%')
    if holding:
        print(f'    Avg Holding:        {np.mean(holding):.1f}h ({np.mean(holding)/24:.1f}d)')
    print(f'    Trades/Jahr:        {total / 16:.0f}')

    # Exit Gruende
    print(f'\n  EXIT GRUENDE:')
    exit_reasons = {}
    for t in trades:
        r = t.exit_reason or 'unknown'
        exit_reasons[r] = exit_reasons.get(r, 0) + 1
    for reason, count in sorted(exit_reasons.items(), key=lambda x: -x[1]):
        print(f'    {reason:<20s} {count:>6d} ({count/total*100:.1f}%)')

    # Jaehrliche Performance
    print(f'\n  JAEHRLICHE PERFORMANCE:')
    print(f'    {"Jahr":<6s} {"Trades":>7s} {"Win%":>7s} {"PnL%":>10s} {"Kumuliert":>12s}')
    print(f'    {"-"*6} {"-"*7} {"-"*7} {"-"*10} {"-"*12}')

    yearly = {}
    for t in trades:
        if t.exit_date:
            y = t.exit_date.year
            if y not in yearly:
                yearly[y] = []
            yearly[y].append(t)

    cum_pnl = 0
    for y in sorted(yearly.keys()):
        yt = yearly[y]
        yw = sum(1 for t in yt if t.total_pnl_percent > 0)
        ywr = yw / len(yt) * 100
        ypnl = sum(t.total_pnl_percent * 100 for t in yt)
        cum_pnl += ypnl
        print(f'    {y:<6d} {len(yt):>7d} {ywr:>6.1f}% {ypnl:>+9.1f}% {cum_pnl:>+11.1f}%')

    # Paar-Performance
    print(f'\n  PAAR-RANKING:')
    print(f'  {"#":>3s} {"Paar":<10s} {"Typ":<6s} {"Trades":>7s} {"Win%":>7s} {"PF":>6s} '
          f'{"Total%":>10s} {"AvgR":>7s} {"Spread%SL":>10s}')
    print(f'  {"---":>3s} {"-"*10} {"-"*6} {"-"*7} {"-"*7} {"-"*6} '
          f'{"-"*10} {"-"*7} {"-"*10}')

    pair_stats = {}
    for t in trades:
        if t.pair not in pair_stats:
            pair_stats[t.pair] = []
        pair_stats[t.pair].append(t)

    pair_summary = []
    for pair in sorted(pair_stats.keys()):
        pt = pair_stats[pair]
        pw = sum(1 for t in pt if t.total_pnl_percent > 0)
        pwr = pw / len(pt) * 100
        ppnl = sum(t.total_pnl_percent * 100 for t in pt)
        pavgr = np.mean([t.r_multiple for t in pt])
        pwins = [t.total_pnl_percent * 100 for t in pt if t.total_pnl_percent > 0]
        plosses = [t.total_pnl_percent * 100 for t in pt if t.total_pnl_percent < 0]
        gross_w = sum(pwins) if pwins else 0
        gross_l = abs(sum(plosses)) if plosses else 0.001
        pf = gross_w / gross_l
        avg_atr = prepared[pair]['atr'].mean()
        spread_impact = SPREADS[pair] / (avg_atr * SL_ATR) * 100
        typ = 'MAJOR' if pair in MAJORS else 'CROSS'
        pair_summary.append((pair, typ, len(pt), pwr, pf, ppnl, pavgr, spread_impact))

    pair_summary.sort(key=lambda x: x[5], reverse=True)
    pos_pairs = sum(1 for r in pair_summary if r[5] > 0)

    for rank, (pair, typ, cnt, pwr, pf, ppnl, pavgr, simp) in enumerate(pair_summary, 1):
        marker = 'PROFIT' if ppnl > 0 else 'VERLUST'
        print(f'  {rank:>3d} {pair:<10s} {typ:<6s} {cnt:>7d} {pwr:>6.1f}% {pf:>5.2f} '
              f'{ppnl:>+9.1f}% {pavgr:>+6.3f} {simp:>9.1f}%  {marker}')

    print(f'\n  Profitabel: {pos_pairs}/{len(pair_summary)} Paare')

    # Vergleich
    print(f'\n' + '=' * 110)
    print(f'  VERGLEICH: BE-VARIANTEN')
    print(f'=' * 110)
    print(f'    {"Metrik":<16s} {"Top10 BE normal":<18s} {"Top10 OHNE BE":<18s} {"Top10 BE+Delay":<18s}')
    print(f'    {"-"*16} {"-"*18} {"-"*18} {"-"*18}')
    print(f'    {"CAGR":<16s} {"+205.1%":<18s} {"-28.4%":<18s} {m["cagr"]:>+.1f}%')
    print(f'    {"MaxDD":<16s} {"-45.4%":<18s} {"-99.9%":<18s} {m["max_drawdown"]:.1f}%')
    print(f'    {"C/D":<16s} {"4.52":<18s} {"0.28":<18s} {ratio:.2f}')
    print(f'    {"PF":<16s} {"1.22":<18s} {"0.98":<18s} {m["profit_factor"]:.2f}')
    print(f'    {"Trades":<16s} {"49658":<18s} {"49658":<18s} {total}')
    print(f'    {"WR":<16s} {"17.9%":<18s} {"14.6%":<18s} {wr:.1f}%')

    print()
