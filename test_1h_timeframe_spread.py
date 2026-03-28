"""
Test: Strategie auf 1H-Timeframe MIT SPREAD
=============================================
Wie test_1h_timeframe.py, aber:
- Spread: 0.5 Pips Majors, 1.0 Pips Crosses
- Risk: 1.0% (statt 2.0%)
- Spread wird auf Entry-Preis angewendet (LONG: +spread, SHORT: -spread)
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
    "EURUSD", "GBPUSD", "AUDUSD", "NZDUSD", "USDCAD", "USDCHF", "USDJPY",
    "EURGBP", "EURAUD", "EURNZD", "EURCAD", "EURCHF", "EURJPY",
    "GBPAUD", "GBPNZD", "GBPCAD", "GBPCHF",
    "AUDNZD", "AUDCAD", "AUDCHF", "AUDJPY",
    "NZDCAD", "NZDCHF", "NZDJPY",
    "CADCHF", "CADJPY", "CHFJPY",
])

MAJORS = {"EURUSD", "GBPUSD", "AUDUSD", "NZDUSD", "USDCAD", "USDCHF", "USDJPY"}
JPY_PAIRS = {p for p in ALL_PAIRS if p.endswith("JPY")}

# Spread in Preiseinheiten pro Paar
def get_spread(pair):
    pips = 0.5 if pair in MAJORS else 1.0
    pip_value = 0.01 if pair in JPY_PAIRS else 0.0001
    return pips * pip_value

SPREADS = {pair: get_spread(pair) for pair in ALL_PAIRS}

# Strategie-Parameter
SL_ATR = 1.5
TP_ATR = 2.0
TRAIL_ATR = 2.0
BE_TRIGGER = 0.10
BE_BUFFER = 0.05
BE_START = 6
BE_END = 24
BASE_RISK = 0.01  # 1% Risk
MAX_DIST = 3.0
PENDING_DAYS = 7
DD_THRESHOLDS = [(-0.15, 0.75), (-0.25, 0.50), (-0.40, 0.25)]


def load_1h_data(folder='data/1HCSV'):
    data = {}
    p = Path(folder)
    for pair in ALL_PAIRS:
        f60 = p / f'{pair}60.csv'
        if not f60.exists():
            print(f'  WARNUNG: {pair}60.csv nicht gefunden')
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

    for bar_num, timestamp in enumerate(all_timestamps):
        if timestamp < ts or timestamp > te:
            continue

        progress = bar_num * 10 // total_bars
        if progress > last_progress:
            last_progress = progress
            print(f'    {progress*10}% ({bar_num}/{total_bars})...', flush=True)

        hour = timestamp.hour
        day_of_week = timestamp.dayofweek
        current_date = timestamp.date()
        be_allowed = BE_START <= hour < BE_END

        # --- Offene Trades verwalten ---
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
                if trade.direction == Signal.LONG:
                    if low <= trade.current_sl:
                        _close_trade(trade, timestamp, trade.current_sl, 'stop_loss', trade.risk_used)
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
                        trade.tp_date = timestamp
                        trade.tp_price = tp
                        _close_remaining(trade, timestamp, tp, 'take_profit', trade.risk_used, 1.0)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue
                    if be_allowed:
                        be_sl_target = trade.entry_price - BE_BUFFER * trade.atr_at_entry
                        if trade.current_sl < be_sl_target:
                            be_trigger = trade.entry_price + BE_TRIGGER * trade.atr_at_entry
                            if high >= be_trigger:
                                trade.current_sl = be_sl_target
                else:
                    if high >= trade.current_sl:
                        _close_trade(trade, timestamp, trade.current_sl, 'stop_loss', trade.risk_used)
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
                        trade.tp_date = timestamp
                        trade.tp_price = tp
                        _close_remaining(trade, timestamp, tp, 'take_profit', trade.risk_used, 1.0)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue
                    if be_allowed:
                        be_sl_target = trade.entry_price + BE_BUFFER * trade.atr_at_entry
                        if trade.current_sl > be_sl_target:
                            be_trigger = trade.entry_price - BE_TRIGGER * trade.atr_at_entry
                            if low <= be_trigger:
                                trade.current_sl = be_sl_target

            elif trade.state == TradeState.PARTIAL:
                if trade.direction == Signal.LONG:
                    if low <= trade.current_sl:
                        _close_remaining(trade, timestamp, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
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
                        continue
                    ns = close + cur_atr * TRAIL_ATR
                    if ns < trade.current_sl:
                        trade.current_sl = ns

        if capital > peak_equity:
            peak_equity = capital

        # --- Neue Trades oeffnen ---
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

            # ENTRY MIT SPREAD
            spread = SPREADS[pair]
            if p_dir == Signal.LONG:
                entry_price = cp + spread  # Kaufe am Ask
            else:
                entry_price = cp - spread  # Verkaufe am Bid

            current_risk = get_risk()
            sl = entry_price - atr * SL_ATR if p_dir == Signal.LONG else entry_price + atr * SL_ATR
            trade = Trade(pair=pair, entry_date=timestamp, entry_price=entry_price,
                          direction=p_dir, initial_sl=sl, atr_at_entry=atr)
            trade.risk_used = current_risk
            open_t[pair] = trade
            del pending[pair]

        if current_date != last_eq_date:
            eq.append({'date': timestamp, 'equity': capital})
            last_eq_date = current_date

    # Offene Trades schliessen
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
    print('=' * 110)
    print('  STRATEGIE-TEST AUF 1H-TIMEFRAME MIT SPREAD')
    print('=' * 110)

    print('\n  Parameter:')
    print(f'    Baseline:      ALMA(70) auf 1H')
    print(f'    C1:            CCI(20) auf 1H')
    print(f'    C2:            Stochastic(14,3,5) auf 1H')
    print(f'    Volume:        WAE (default) auf 1H')
    print(f'    ATR:           Wilder RMA(14) auf 1H')
    print(f'    SL:            {SL_ATR} ATR, TP: {TP_ATR} ATR (Full Close)')
    print(f'    Risk:          {BASE_RISK*100:.1f}%')
    print(f'    Pending:       {PENDING_DAYS} Kalendertage')
    print(f'    MaxDist:       {MAX_DIST} ATR')
    print(f'    BE:            Trigger={BE_TRIGGER}, Buffer={BE_BUFFER}, Session={BE_START}-{BE_END} UTC')
    print(f'    DD-Throttle:   mild')
    print(f'    Spread:        Majors 0.5 Pips, Crosses 1.0 Pips')
    print(f'    Paare:         {len(ALL_PAIRS)} (ohne GBPJPY)')

    print('\n  Spreads pro Paar:')
    for pair in sorted(ALL_PAIRS):
        s = SPREADS[pair]
        pips = 0.5 if pair in MAJORS else 1.0
        typ = 'MAJOR' if pair in MAJORS else 'CROSS'
        print(f'    {pair:<10s} {typ:<6s} {pips:.1f} Pips = {s:.5f}')

    print('\nLade 1H Daten...')
    h1_data = load_1h_data('data/1HCSV')
    print(f'{len(h1_data)} Paare geladen')

    print('\nBerechne Indikatoren auf 1H...')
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

    # --- Spread-Impact Analyse ---
    print('\n  Spread-Impact (Spread als % vom SL):')
    for pair in sorted(prepared.keys()):
        avg_atr = prepared[pair]['atr'].mean()
        sl_dist = avg_atr * SL_ATR
        spread = SPREADS[pair]
        impact = spread / sl_dist * 100
        print(f'    {pair:<10s} ATR={avg_atr:.5f}  SL={sl_dist:.5f}  Spread={spread:.5f}  Impact={impact:.1f}%')

    print('\nStarte 1H-Backtest mit Spread...')
    trades, eq, final_cap = backtest_1h(prepared, '2010-01-01', '2025-12-31')

    # =====================================================
    # ERGEBNISSE
    # =====================================================
    print('\n' + '=' * 110)
    print('  ERGEBNISSE: 1H-TIMEFRAME MIT SPREAD (Risk=1%)')
    print('=' * 110)

    m = calc_metrics(trades, eq, final_cap)
    total = len(trades)
    wins = sum(1 for t in trades if t.total_pnl_percent > 0)
    losses = sum(1 for t in trades if t.total_pnl_percent < 0)
    be_exits = sum(1 for t in trades if t.total_pnl_percent == 0)
    wr = wins / total * 100 if total > 0 else 0

    longs = [t for t in trades if t.direction == Signal.LONG]
    shorts = [t for t in trades if t.direction == Signal.SHORT]
    long_wins = sum(1 for t in longs if t.total_pnl_percent > 0)
    short_wins = sum(1 for t in shorts if t.total_pnl_percent > 0)

    ratio = m['cagr'] / abs(m['max_drawdown']) if m['max_drawdown'] != 0 else 0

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
    if longs:
        print(f'    Long:               {len(longs)} ({long_wins/len(longs)*100:.1f}% Win)')
    if shorts:
        print(f'    Short:              {len(shorts)} ({short_wins/len(shorts)*100:.1f}% Win)')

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
    print(f'    Trades/Tag:         {total / 16 / 252:.1f}')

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

    # =====================================================
    # PAAR-RANKING (Haupttabelle)
    # =====================================================
    print(f'\n' + '=' * 110)
    print(f'  PAAR-RANKING NACH PROFITABILITAET')
    print(f'=' * 110)
    print(f'  {"#":>3s} {"Paar":<10s} {"Typ":<6s} {"Trades":>7s} {"Win%":>7s} {"PF":>6s} '
          f'{"Total%":>10s} {"AvgR":>7s} {"AvgWin%":>9s} {"AvgLoss%":>9s} '
          f'{"Spread%SL":>10s} {"Status":>8s}')
    print(f'  {"---":>3s} {"-"*10} {"-"*6} {"-"*7} {"-"*7} {"-"*6} '
          f'{"-"*10} {"-"*7} {"-"*9} {"-"*9} '
          f'{"-"*10} {"-"*8}')

    pair_stats = {}
    for t in trades:
        if t.pair not in pair_stats:
            pair_stats[t.pair] = []
        pair_stats[t.pair].append(t)

    pair_summary = []
    for pair in sorted(pair_stats.keys()):
        pt = pair_stats[pair]
        pw = sum(1 for t in pt if t.total_pnl_percent > 0)
        pl = sum(1 for t in pt if t.total_pnl_percent < 0)
        pwr = pw / len(pt) * 100
        ppnl = sum(t.total_pnl_percent * 100 for t in pt)
        pavgr = np.mean([t.r_multiple for t in pt])
        pwins = [t.total_pnl_percent * 100 for t in pt if t.total_pnl_percent > 0]
        plosses = [t.total_pnl_percent * 100 for t in pt if t.total_pnl_percent < 0]
        avgwin = np.mean(pwins) if pwins else 0
        avgloss = np.mean(plosses) if plosses else 0
        gross_w = sum(pwins) if pwins else 0
        gross_l = abs(sum(plosses)) if plosses else 0.001
        pf = gross_w / gross_l if gross_l > 0 else 999

        avg_atr = prepared[pair]['atr'].mean()
        sl_dist = avg_atr * SL_ATR
        spread_impact = SPREADS[pair] / sl_dist * 100

        typ = 'MAJOR' if pair in MAJORS else 'CROSS'
        pair_summary.append((pair, typ, len(pt), pwr, pf, ppnl, pavgr, avgwin, avgloss, spread_impact))

    pair_summary.sort(key=lambda x: x[5], reverse=True)
    pos_pairs = sum(1 for r in pair_summary if r[5] > 0)

    for rank, (pair, typ, cnt, pwr, pf, ppnl, pavgr, avgwin, avgloss, simp) in enumerate(pair_summary, 1):
        status = 'PROFIT' if ppnl > 0 else 'VERLUST'
        print(f'  {rank:>3d} {pair:<10s} {typ:<6s} {cnt:>7d} {pwr:>6.1f}% {pf:>5.2f} '
              f'{ppnl:>+9.1f}% {pavgr:>+6.3f} {avgwin:>+8.3f}% {avgloss:>+8.3f}% '
              f'{simp:>9.1f}% {status:>8s}')

    print(f'\n  Profitabel: {pos_pairs}/{len(pair_summary)} Paare')

    # =====================================================
    # VERGLEICH
    # =====================================================
    print(f'\n' + '=' * 110)
    print(f'  VERGLEICH')
    print(f'=' * 110)
    print(f'    {"Metrik":<20s} {"Daily(1H-Res)":<18s} {"1H ohne Spread":<18s} {"1H mit Spread":<18s}')
    print(f'    {"-"*20} {"-"*18} {"-"*18} {"-"*18}')
    print(f'    {"CAGR":<20s} {"+37.5%":<18s} {"+235168%":<18s} {m["cagr"]:>+.1f}%')
    print(f'    {"MaxDD":<20s} {"-26.8%":<18s} {"-58.6%":<18s} {m["max_drawdown"]:.1f}%')
    print(f'    {"C/D":<20s} {"1.40":<18s} {"4014":<18s} {ratio:.2f}')
    print(f'    {"PF":<20s} {"1.42":<18s} {"1.33":<18s} {m["profit_factor"]:.2f}')
    print(f'    {"Risk":<20s} {"2.0%":<18s} {"2.0%":<18s} {"1.0%"}')
    print(f'    {"Spread":<20s} {"Nein":<18s} {"Nein":<18s} {"0.5/1.0 Pips"}')
    print(f'    {"Trades":<20s} {"~6150":<18s} {"134806":<18s} {total}')
    print(f'    {"WR":<20s} {"~12%":<18s} {"16.6%":<18s} {wr:.1f}%')
    print(f'    {"Prof. Paare":<20s} {"24/28":<18s} {"27/27":<18s} {pos_pairs}/{len(pair_summary)}')

    print()
