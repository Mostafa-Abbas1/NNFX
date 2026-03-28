"""
Test: Strategie auf 1H-Timeframe
=================================
Gleiche Strategie-Parameter wie auf Daily, aber komplett auf 1H-Kerzen:
- ALMA(70) Baseline auf 1H
- CCI(20) C1 auf 1H
- Stochastic(14,3,5) C2 auf 1H
- WAE Volume auf 1H
- ATR(14) auf 1H
- SL=1.5 ATR, TP=2.0 ATR, Trail=2.0 ATR, Risk=2.0%
- Pending Window: 7 Kalendertage
- BE: 0.10 ATR Trigger, Session 06-24 UTC, Buffer 0.05 ATR
- DD-Throttle mild, Full Close, MaxDist 3.0 ATR
- Freitags-Pause

GBPJPY wird uebersprungen (nur 4H-Daten vorhanden).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np
from datetime import timedelta

from indicators.base import Signal, calculate_atr
from indicators.baselines import BASELINES
from indicators.confirmations import CONFIRMATIONS
from indicators.volume import VOLUME_INDICATORS
from current_strategy_summary import Trade, TradeState, _close_trade, _close_remaining
from test_rsi_confirmation import calc_metrics
import config

# Alle 28 Paare OHNE GBPJPY (4H-Daten)
ALL_PAIRS = sorted([
    "EURUSD", "GBPUSD", "AUDUSD", "NZDUSD", "USDCAD", "USDCHF", "USDJPY",
    "EURGBP", "EURAUD", "EURNZD", "EURCAD", "EURCHF", "EURJPY",
    "GBPAUD", "GBPNZD", "GBPCAD", "GBPCHF",
    # GBPJPY entfernt
    "AUDNZD", "AUDCAD", "AUDCHF", "AUDJPY",
    "NZDCAD", "NZDCHF", "NZDJPY",
    "CADCHF", "CADJPY", "CHFJPY",
])

# Strategie-Parameter (identisch zur Daily-Strategie)
SL_ATR = 1.5
TP_ATR = 2.0
TRAIL_ATR = 2.0
BE_TRIGGER = 0.10
BE_BUFFER = 0.05
BE_START = 6
BE_END = 24
BASE_RISK = 0.02
MAX_DIST = 3.0
PENDING_DAYS = 7  # 7 Kalendertage
DD_THRESHOLDS = [(-0.15, 0.75), (-0.25, 0.50), (-0.40, 0.25)]


def load_1h_data(folder='data/1HCSV'):
    """Lade 1H CSV Daten als DataFrames (wie Daily-Daten)."""
    data = {}
    p = Path(folder)
    for pair in ALL_PAIRS:
        f60 = p / f'{pair}60.csv'
        if not f60.exists():
            print(f'  WARNUNG: {pair}60.csv nicht gefunden, uebersprungen')
            continue
        df = pd.read_csv(f60, sep='\t', header=None,
                         names=['datetime', 'open', 'high', 'low', 'close', 'volume'])
        df['datetime'] = pd.to_datetime(df['datetime'])
        df = df.sort_values('datetime').drop_duplicates(subset='datetime')
        df.set_index('datetime', inplace=True)
        data[pair] = df
        print(f'  {pair}: {len(df)} 1H-Kerzen ({df.index[0].date()} bis {df.index[-1].date()})')
    return data


def backtest_1h(prepared, trade_start, trade_end):
    """
    Backtest auf 1H-Timeframe.
    Jeder Bar ist eine 1H-Kerze. Pending Window = 7 Kalendertage.
    BE Session-Filter direkt anwendbar (jede Kerze hat eine Stunde).
    """
    capital = config.INITIAL_CAPITAL
    peak_equity = capital
    ts = pd.Timestamp(trade_start)
    te = pd.Timestamp(trade_end)
    trades = []
    eq = []
    open_t = {}
    pending = {}  # {pair: (direction, signal_datetime)}

    def get_risk():
        dd = (capital - peak_equity) / peak_equity if peak_equity > 0 else 0
        risk = BASE_RISK
        for dd_level, risk_scale in DD_THRESHOLDS:
            if dd < dd_level:
                risk = BASE_RISK * risk_scale
                break
        return risk

    # Pro Paar: iteriere ueber alle 1H-Bars
    # Problem: wir brauchen eine gemeinsame Zeitachse fuer alle Paare
    # Loesung: Sammle alle einzigartigen Timestamps, sortiere, iteriere

    all_timestamps = sorted(set().union(*[set(df.index.tolist()) for df in prepared.values()]))

    # Vorberechnung: Index-Maps pro Paar
    idx_maps = {}
    for pair, df in prepared.items():
        idx_maps[pair] = {ts_val: i for i, ts_val in enumerate(df.index)}

    total_bars = len(all_timestamps)
    last_progress = -1
    last_eq_date = None  # Equity nur 1x pro Tag tracken

    for bar_num, timestamp in enumerate(all_timestamps):
        if timestamp < ts or timestamp > te:
            continue

        # Fortschritt alle 10%
        progress = bar_num * 10 // total_bars
        if progress > last_progress:
            last_progress = progress
            print(f'    {progress*10}% ({bar_num}/{total_bars})...', flush=True)

        hour = timestamp.hour
        day_of_week = timestamp.dayofweek  # 0=Mo, 4=Fr
        current_date = timestamp.date()

        # BE Session Check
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
                    # SL Check
                    if low <= trade.current_sl:
                        _close_trade(trade, timestamp, trade.current_sl, 'stop_loss', trade.risk_used)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue
                    # TP Check
                    tp = trade.entry_price + trade.atr_at_entry * TP_ATR
                    if high >= tp:
                        sl_d = abs(trade.entry_price - trade.initial_sl)
                        r = (tp - trade.entry_price) / sl_d if sl_d > 0 else 0
                        trade.partial_pnl_percent = trade.risk_used * r * 1.0
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL
                        trade.tp_date = timestamp
                        trade.tp_price = tp
                        # Full Close: sofort schliessen
                        _close_remaining(trade, timestamp, tp, 'take_profit', trade.risk_used, 1.0)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue
                    # BE Check
                    if be_allowed:
                        be_sl_target = trade.entry_price - BE_BUFFER * trade.atr_at_entry
                        if trade.current_sl < be_sl_target:
                            be_trigger = trade.entry_price + BE_TRIGGER * trade.atr_at_entry
                            if high >= be_trigger:
                                trade.current_sl = be_sl_target
                else:  # SHORT
                    # SL Check
                    if high >= trade.current_sl:
                        _close_trade(trade, timestamp, trade.current_sl, 'stop_loss', trade.risk_used)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue
                    # TP Check
                    tp = trade.entry_price - trade.atr_at_entry * TP_ATR
                    if low <= tp:
                        sl_d = abs(trade.entry_price - trade.initial_sl)
                        r = (trade.entry_price - tp) / sl_d if sl_d > 0 else 0
                        trade.partial_pnl_percent = trade.risk_used * r * 1.0
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL
                        trade.tp_date = timestamp
                        trade.tp_price = tp
                        # Full Close
                        _close_remaining(trade, timestamp, tp, 'take_profit', trade.risk_used, 1.0)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue
                    # BE Check
                    if be_allowed:
                        be_sl_target = trade.entry_price + BE_BUFFER * trade.atr_at_entry
                        if trade.current_sl > be_sl_target:
                            be_trigger = trade.entry_price - BE_TRIGGER * trade.atr_at_entry
                            if low <= be_trigger:
                                trade.current_sl = be_sl_target

            elif trade.state == TradeState.PARTIAL:
                # Trailing Stop (sollte bei Full Close nicht vorkommen,
                # aber fuer Konsistenz behalten)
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
        # Freitags-Pause: keine neuen Signale/Entries am Freitag
        if day_of_week == 4:
            # Equity tracken (1x pro Tag)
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

            # Mindestens 70 Bars fuer ALMA(70)
            if idx < 70:
                continue

            # Baseline Cross Signal
            bs = baseline.get_signal(df, idx)
            if bs != Signal.NEUTRAL:
                pending[pair] = (bs, timestamp)  # Speichere Signal-Zeitpunkt

            if pair not in pending:
                continue

            p_dir, signal_time = pending[pair]

            # Pending abgelaufen? (7 Kalendertage)
            days_elapsed = (timestamp - signal_time).days
            if days_elapsed > PENDING_DAYS:
                del pending[pair]
                continue

            # Preis muss auf richtiger Seite der Baseline sein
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

            # C1 Check
            if c1.get_signal(df, idx) != p_dir:
                continue

            # C2 Check
            if c2.get_signal(df, idx) != p_dir:
                continue

            # Volume Check
            if not volume.has_volume(df, idx):
                continue

            # ATR Check
            atr = df['atr'].iat[idx]
            if atr != atr or atr <= 0:
                continue

            # MaxDist Check
            if abs(cp - bv) / atr > MAX_DIST:
                continue

            # ENTRY!
            current_risk = get_risk()
            sl = cp - atr * SL_ATR if p_dir == Signal.LONG else cp + atr * SL_ATR
            trade = Trade(pair=pair, entry_date=timestamp, entry_price=cp,
                          direction=p_dir, initial_sl=sl, atr_at_entry=atr)
            trade.risk_used = current_risk
            open_t[pair] = trade
            del pending[pair]

        # Equity 1x pro Tag tracken
        if current_date != last_eq_date:
            eq.append({'date': timestamp, 'equity': capital})
            last_eq_date = current_date

    # Offene Trades am Ende schliessen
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
    print('=' * 100)
    print('  STRATEGIE-TEST AUF 1H-TIMEFRAME')
    print('  Gleiche Parameter wie Daily, alle Indikatoren auf 1H-Kerzen berechnet')
    print('=' * 100)

    print('\n  Parameter:')
    print(f'    Baseline:      ALMA(70) auf 1H')
    print(f'    C1:            CCI(20) auf 1H')
    print(f'    C2:            Stochastic(14,3,5) auf 1H')
    print(f'    Volume:        WAE (default) auf 1H')
    print(f'    ATR:           Wilder RMA(14) auf 1H')
    print(f'    SL:            {SL_ATR} ATR')
    print(f'    TP:            {TP_ATR} ATR (Full Close)')
    print(f'    Trail:         {TRAIL_ATR} ATR')
    print(f'    Risk:          {BASE_RISK*100:.1f}%')
    print(f'    Pending:       {PENDING_DAYS} Kalendertage')
    print(f'    MaxDist:       {MAX_DIST} ATR')
    print(f'    BE:            Trigger={BE_TRIGGER} ATR, Buffer={BE_BUFFER} ATR, Session={BE_START}-{BE_END} UTC')
    print(f'    DD-Throttle:   {DD_THRESHOLDS}')
    print(f'    Freitag:       Entry-Pause')
    print(f'    Paare:         {len(ALL_PAIRS)} (ohne GBPJPY)')
    print(f'    Zeitraum:      2010-2025')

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

        # Nur 2010-2025
        df = df[(df.index >= '2010-01-01') & (df.index <= '2025-12-31')]
        if len(df) < 100:
            print(f'  {pair}: zu wenig Daten ({len(df)} Bars), uebersprungen')
            continue

        df['atr'] = calculate_atr(df, config.ATR_PERIOD)
        df = baseline.calculate(df)
        df = c1.calculate(df)
        df = c2.calculate(df)
        df = volume.calculate(df)
        prepared[pair] = df
        print(f'  {pair}: {len(df)} Bars, ATR-Mittel={df["atr"].mean():.5f}')

    print(f'\n{len(prepared)} Paare vorbereitet')

    print('\nStarte 1H-Backtest...')
    trades, eq, final_cap = backtest_1h(prepared, '2010-01-01', '2025-12-31')

    # =====================================================
    # ERGEBNISSE
    # =====================================================
    print('\n' + '=' * 100)
    print('  ERGEBNISSE: 1H-TIMEFRAME STRATEGIE')
    print('=' * 100)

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
    print(f'    Long:               {len(longs)} ({long_wins/len(longs)*100:.1f}% Win)' if longs else '    Long: 0')
    print(f'    Short:              {len(shorts)} ({short_wins/len(shorts)*100:.1f}% Win)' if shorts else '    Short: 0')

    # Avg R
    r_values = [t.r_multiple for t in trades]
    pnl_values = [t.total_pnl_percent * 100 for t in trades]
    win_pnl = [p for p in pnl_values if p > 0]
    loss_pnl = [p for p in pnl_values if p < 0]
    holding = [(t.exit_date - t.entry_date).total_seconds() / 3600 for t in trades if t.exit_date]

    print(f'\n  R-MULTIPLE & PnL:')
    print(f'    Avg R:              {np.mean(r_values):.2f}')
    print(f'    Avg Win:            {np.mean(win_pnl):.2f}%' if win_pnl else '    Avg Win: -')
    print(f'    Avg Loss:           {np.mean(loss_pnl):.2f}%' if loss_pnl else '    Avg Loss: -')
    print(f'    Avg Holding:        {np.mean(holding):.1f} Stunden ({np.mean(holding)/24:.1f} Tage)' if holding else '')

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
    print(f'    {"Jahr":<6s} {"Trades":>7s} {"Win%":>7s} {"PnL%":>10s}')
    print(f'    {"-"*6} {"-"*7} {"-"*7} {"-"*10}')

    yearly = {}
    for t in trades:
        if t.exit_date:
            y = t.exit_date.year
            if y not in yearly:
                yearly[y] = []
            yearly[y].append(t)

    for y in sorted(yearly.keys()):
        yt = yearly[y]
        yw = sum(1 for t in yt if t.total_pnl_percent > 0)
        ywr = yw / len(yt) * 100
        ypnl = sum(t.total_pnl_percent * 100 for t in yt)
        print(f'    {y:<6d} {len(yt):>7d} {ywr:>6.1f}% {ypnl:>+9.1f}%')

    # Paar-Performance
    print(f'\n  PAAR-PERFORMANCE:')
    print(f'    {"Paar":<10s} {"Trades":>7s} {"Win%":>7s} {"Total PnL%":>12s} {"Avg R":>7s}')
    print(f'    {"-"*10} {"-"*7} {"-"*7} {"-"*12} {"-"*7}')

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
        pair_summary.append((pair, len(pt), pwr, ppnl, pavgr))

    pair_summary.sort(key=lambda x: x[3], reverse=True)
    pos_pairs = sum(1 for _, _, _, pnl, _ in pair_summary if pnl > 0)

    for pair, cnt, pwr, ppnl, pavgr in pair_summary:
        marker = '+' if ppnl > 0 else '-'
        print(f'    {pair:<10s} {cnt:>7d} {pwr:>6.1f}% {ppnl:>+11.1f}% {pavgr:>+6.2f} {marker}')

    print(f'\n    Profitabel: {pos_pairs}/{len(pair_summary)} Paare')

    # =====================================================
    # VERGLEICH MIT DAILY
    # =====================================================
    print('\n' + '=' * 100)
    print('  VERGLEICH: 1H-TIMEFRAME vs DAILY-TIMEFRAME')
    print('=' * 100)
    print(f'    {"Metrik":<20s} {"Daily (1H-Res.)":<20s} {"1H-Timeframe":<20s}')
    print(f'    {"-"*20} {"-"*20} {"-"*20}')
    print(f'    {"CAGR":<20s} {"+37.5%":<20s} {m["cagr"]:>+.1f}%')
    print(f'    {"MaxDD":<20s} {"-26.8%":<20s} {m["max_drawdown"]:.1f}%')
    print(f'    {"C/D":<20s} {"1.40":<20s} {ratio:.2f}')
    print(f'    {"PF":<20s} {"1.42":<20s} {m["profit_factor"]:.2f}')
    print(f'    {"Trades":<20s} {"~6150":<20s} {total}')
    print(f'    {"WR":<20s} {"~12%":<20s} {wr:.1f}%')
    print(f'    {"Prof. Paare":<20s} {"24/28":<20s} {pos_pairs}/{len(pair_summary)}')

    print('\n  Hinweis: ALMA(70) auf 1H = 70 Stunden Lookback (~4 Handelstage)')
    print('           ALMA(70) auf Daily = 70 Tage Lookback (~3.5 Monate)')
    print('           ATR(14) auf 1H = 14 Stunden vs ATR(14) Daily = 14 Tage')
    print()
