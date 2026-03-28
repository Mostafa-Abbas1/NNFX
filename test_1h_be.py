"""
Test: Daily-Only BE vs 1H-Intrabar BE Resolution fuer AUDCAD
============================================================
Vergleicht:
  A) Normale Strategie (Daily only) - BE wird via High/Low getriggert
  B) 1H-Resolution - BE wird via 1H-Candles in richtiger Reihenfolge geprueft
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np

from data.loader import load_all_pairs
from indicators.base import Signal, calculate_atr
from indicators.baselines import BASELINES
from indicators.confirmations import CONFIRMATIONS
from indicators.volume import VOLUME_INDICATORS
from current_strategy_summary import Trade, TradeState, _close_trade, _close_remaining
from test_rsi_confirmation import calc_metrics
import config

BE_ATR = 0.10
SL_ATR = 1.5
TP_ATR = 2.0
BASE_RISK = 0.02
MAX_DIST = 3.0
PENDING_WINDOW = 7
DD_THRESHOLDS = [(-0.15, 0.75), (-0.25, 0.50), (-0.40, 0.25)]


def load_1h_data(filepath):
    """Lade 1H CSV: tab-separated, columns = datetime, O, H, L, C, V"""
    df = pd.read_csv(filepath, sep='\t', header=None,
                     names=['datetime', 'open', 'high', 'low', 'close', 'volume'])
    df['datetime'] = pd.to_datetime(df['datetime'])
    df['date'] = df['datetime'].dt.date
    return df


def build_1h_by_date(df_1h):
    """Gruppiert 1H-Candles nach Datum fuer schnellen Lookup."""
    grouped = {}
    for date_val, group in df_1h.groupby('date'):
        date_ts = pd.Timestamp(date_val)
        grouped[date_ts] = group.sort_values('datetime').reset_index(drop=True)
    return grouped


def backtest_daily(prepared, all_dates, date_idx_map, baseline, c1, volume, c2,
                   trade_start, trade_end, use_1h=False, h1_by_date=None):
    """
    Backtest fuer ein einzelnes Paar (AUDCAD).
    use_1h=False: BE-Check via Daily High/Low (wie bisher)
    use_1h=True:  BE-Check via 1H-Candles (chronologische Reihenfolge)
    """
    pair = 'AUDCAD'
    df = prepared[pair]
    capital = config.INITIAL_CAPITAL
    peak_equity = capital
    ts = pd.Timestamp(trade_start)
    te = pd.Timestamp(trade_end)
    trades = []
    eq = []
    open_trade = None
    pending = None

    def get_risk():
        dd = (capital - peak_equity) / peak_equity if peak_equity > 0 else 0
        risk = BASE_RISK
        for dd_level, risk_scale in DD_THRESHOLDS:
            if dd < dd_level:
                risk = BASE_RISK * risk_scale
                break
        return risk

    for date in all_dates:
        if date < ts or date > te:
            continue
        if date not in date_idx_map:
            continue
        idx = date_idx_map[date]
        if idx < 70:
            continue

        high = df['high'].iat[idx]
        low = df['low'].iat[idx]
        close = df['close'].iat[idx]
        cur_atr = df['atr'].iat[idx]

        # ============================================================
        # OFFENEN TRADE VERWALTEN
        # ============================================================
        if open_trade is not None:
            trade = open_trade
            if cur_atr != cur_atr:
                cur_atr = trade.atr_at_entry

            if trade.state == TradeState.OPEN:
                if use_1h and h1_by_date is not None and date in h1_by_date:
                    # ========================================
                    # 1H RESOLUTION: Candle fuer Candle pruefen
                    # ========================================
                    h1_candles = h1_by_date[date]
                    trade_closed = False

                    for _, hc in h1_candles.iterrows():
                        hh = hc['high']
                        hl = hc['low']

                        if trade.direction == Signal.LONG:
                            # 1. SL Check
                            if hl <= trade.current_sl:
                                _close_trade(trade, date, trade.current_sl, 'stop_loss', trade.risk_used)
                                capital += capital * trade.total_pnl_percent
                                trades.append(trade)
                                open_trade = None
                                trade_closed = True
                                break

                            # 2. TP Check
                            tp = trade.entry_price + trade.atr_at_entry * TP_ATR
                            if hh >= tp:
                                sl_d = abs(trade.entry_price - trade.initial_sl)
                                r = (tp - trade.entry_price) / sl_d if sl_d > 0 else 0
                                trade.partial_pnl_percent = trade.risk_used * r * 1.0
                                trade.current_sl = trade.entry_price
                                trade.state = TradeState.PARTIAL
                                trade.tp_date = date
                                trade.tp_price = tp
                                break  # Rest des Tages als PARTIAL weiter

                            # 3. BE Check (intrabar via 1H)
                            if trade.current_sl < trade.entry_price:
                                be_level = trade.entry_price + BE_ATR * trade.atr_at_entry
                                if hh >= be_level:
                                    trade.current_sl = trade.entry_price

                        else:  # SHORT
                            # 1. SL Check
                            if hh >= trade.current_sl:
                                _close_trade(trade, date, trade.current_sl, 'stop_loss', trade.risk_used)
                                capital += capital * trade.total_pnl_percent
                                trades.append(trade)
                                open_trade = None
                                trade_closed = True
                                break

                            # 2. TP Check
                            tp = trade.entry_price - trade.atr_at_entry * TP_ATR
                            if hl <= tp:
                                sl_d = abs(trade.entry_price - trade.initial_sl)
                                r = (trade.entry_price - tp) / sl_d if sl_d > 0 else 0
                                trade.partial_pnl_percent = trade.risk_used * r * 1.0
                                trade.current_sl = trade.entry_price
                                trade.state = TradeState.PARTIAL
                                trade.tp_date = date
                                trade.tp_price = tp
                                break

                            # 3. BE Check (intrabar via 1H)
                            if trade.current_sl > trade.entry_price:
                                be_level = trade.entry_price - BE_ATR * trade.atr_at_entry
                                if hl <= be_level:
                                    trade.current_sl = trade.entry_price

                    # Falls PARTIAL geworden, Rest-1H-Candles als trailing pruefen
                    if not trade_closed and trade.state == TradeState.PARTIAL:
                        # Finde ab welcher Candle wir PARTIAL wurden
                        partial_started = False
                        for _, hc in h1_candles.iterrows():
                            hh = hc['high']
                            hl = hc['low']
                            hc_close = hc['close']

                            if not partial_started:
                                tp = (trade.entry_price + trade.atr_at_entry * TP_ATR
                                      if trade.direction == Signal.LONG
                                      else trade.entry_price - trade.atr_at_entry * TP_ATR)
                                if trade.direction == Signal.LONG and hh >= tp:
                                    partial_started = True
                                elif trade.direction == Signal.SHORT and hl <= tp:
                                    partial_started = True
                                continue

                            # Trailing SL pruefen
                            if trade.direction == Signal.LONG:
                                if hl <= trade.current_sl:
                                    _close_remaining(trade, date, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
                                    capital += capital * trade.total_pnl_percent
                                    trades.append(trade)
                                    open_trade = None
                                    trade_closed = True
                                    break
                                ns = hc_close - cur_atr * 2.0
                                if ns > trade.current_sl:
                                    trade.current_sl = ns
                            else:
                                if hh >= trade.current_sl:
                                    _close_remaining(trade, date, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
                                    capital += capital * trade.total_pnl_percent
                                    trades.append(trade)
                                    open_trade = None
                                    trade_closed = True
                                    break
                                ns = hc_close + cur_atr * 2.0
                                if ns < trade.current_sl:
                                    trade.current_sl = ns

                else:
                    # ========================================
                    # DAILY RESOLUTION (wie bisher)
                    # ========================================
                    if trade.direction == Signal.LONG:
                        if low <= trade.current_sl:
                            _close_trade(trade, date, trade.current_sl, 'stop_loss', trade.risk_used)
                            capital += capital * trade.total_pnl_percent
                            trades.append(trade)
                            open_trade = None
                        else:
                            tp = trade.entry_price + trade.atr_at_entry * TP_ATR
                            if high >= tp:
                                sl_d = abs(trade.entry_price - trade.initial_sl)
                                r = (tp - trade.entry_price) / sl_d if sl_d > 0 else 0
                                trade.partial_pnl_percent = trade.risk_used * r * 1.0
                                trade.current_sl = trade.entry_price
                                trade.state = TradeState.PARTIAL
                                trade.tp_date = date
                                trade.tp_price = tp
                            elif trade.current_sl < trade.entry_price:
                                be_level = trade.entry_price + BE_ATR * trade.atr_at_entry
                                if high >= be_level:
                                    trade.current_sl = trade.entry_price
                    else:  # SHORT
                        if high >= trade.current_sl:
                            _close_trade(trade, date, trade.current_sl, 'stop_loss', trade.risk_used)
                            capital += capital * trade.total_pnl_percent
                            trades.append(trade)
                            open_trade = None
                        else:
                            tp = trade.entry_price - trade.atr_at_entry * TP_ATR
                            if low <= tp:
                                sl_d = abs(trade.entry_price - trade.initial_sl)
                                r = (trade.entry_price - tp) / sl_d if sl_d > 0 else 0
                                trade.partial_pnl_percent = trade.risk_used * r * 1.0
                                trade.current_sl = trade.entry_price
                                trade.state = TradeState.PARTIAL
                                trade.tp_date = date
                                trade.tp_price = tp
                            elif trade.current_sl > trade.entry_price:
                                be_level = trade.entry_price - BE_ATR * trade.atr_at_entry
                                if low <= be_level:
                                    trade.current_sl = trade.entry_price

            elif open_trade is not None and trade.state == TradeState.PARTIAL:
                if use_1h and h1_by_date is not None and date in h1_by_date:
                    # 1H trailing
                    h1_candles = h1_by_date[date]
                    trade_closed = False
                    for _, hc in h1_candles.iterrows():
                        hh = hc['high']
                        hl = hc['low']
                        hc_close = hc['close']
                        if trade.direction == Signal.LONG:
                            if hl <= trade.current_sl:
                                _close_remaining(trade, date, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
                                capital += capital * trade.total_pnl_percent
                                trades.append(trade)
                                open_trade = None
                                trade_closed = True
                                break
                            ns = hc_close - cur_atr * 2.0
                            if ns > trade.current_sl:
                                trade.current_sl = ns
                        else:
                            if hh >= trade.current_sl:
                                _close_remaining(trade, date, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
                                capital += capital * trade.total_pnl_percent
                                trades.append(trade)
                                open_trade = None
                                trade_closed = True
                                break
                            ns = hc_close + cur_atr * 2.0
                            if ns < trade.current_sl:
                                trade.current_sl = ns
                else:
                    # Daily trailing (wie bisher)
                    if trade.direction == Signal.LONG:
                        if low <= trade.current_sl:
                            _close_remaining(trade, date, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
                            capital += capital * trade.total_pnl_percent
                            trades.append(trade)
                            open_trade = None
                        else:
                            ns = close - cur_atr * 2.0
                            if ns > trade.current_sl:
                                trade.current_sl = ns
                    else:
                        if high >= trade.current_sl:
                            _close_remaining(trade, date, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
                            capital += capital * trade.total_pnl_percent
                            trades.append(trade)
                            open_trade = None
                        else:
                            ns = close + cur_atr * 2.0
                            if ns < trade.current_sl:
                                trade.current_sl = ns

        if capital > peak_equity:
            peak_equity = capital

        # ============================================================
        # ENTRY LOGIK (identisch fuer beide Modi)
        # ============================================================
        if open_trade is not None:
            # Pending updaten
            if pending is not None:
                p_dir, p_days = pending
                pending = (p_dir, p_days - 1)
                if p_days - 1 <= 0:
                    pending = None
            continue

        if date.dayofweek == 4:
            # Pending updaten
            if pending is not None:
                p_dir, p_days = pending
                pending = (p_dir, p_days - 1)
                if p_days - 1 <= 0:
                    pending = None
            continue

        bs = baseline.get_signal(df, idx)
        if bs != Signal.NEUTRAL:
            pending = (bs, PENDING_WINDOW)

        if pending is None:
            continue
        p_dir, p_days = pending
        if p_days <= 0:
            pending = None
            continue

        cp = df['close'].iat[idx]
        bv = baseline.get_baseline_value(df, idx)
        if bv != bv:
            continue
        if p_dir == Signal.LONG and cp <= bv:
            pending = None
            continue
        if p_dir == Signal.SHORT and cp >= bv:
            pending = None
            continue
        if c1.get_signal(df, idx) != p_dir:
            pending = (p_dir, p_days - 1)
            continue
        if c2.get_signal(df, idx) != p_dir:
            pending = (p_dir, p_days - 1)
            continue
        if not volume.has_volume(df, idx):
            pending = (p_dir, p_days - 1)
            continue

        atr = df['atr'].iat[idx]
        if atr != atr or atr <= 0:
            continue
        if abs(cp - bv) / atr > MAX_DIST:
            pending = (p_dir, p_days - 1)
            continue

        current_risk = get_risk()
        sl = cp - atr * SL_ATR if p_dir == Signal.LONG else cp + atr * SL_ATR
        trade = Trade(pair=pair, entry_date=date, entry_price=cp,
                      direction=p_dir, initial_sl=sl, atr_at_entry=atr)
        trade.risk_used = current_risk
        open_trade = trade
        pending = None

        eq.append({'date': date, 'equity': capital})

    # Close remaining
    if open_trade is not None:
        trade = open_trade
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
    print('Lade Daten...')
    all_data = load_all_pairs('data')

    baseline = BASELINES['alma'](period=70)
    c1 = CONFIRMATIONS['cci'](period=20)
    c2 = CONFIRMATIONS['stochastic'](k_period=14, d_period=3, smooth=5)
    volume = VOLUME_INDICATORS['wae']()

    pair = 'AUDCAD'
    df = all_data[pair].copy()
    df['atr'] = calculate_atr(df, config.ATR_PERIOD)
    df = baseline.calculate(df)
    df = c1.calculate(df)
    df = c2.calculate(df)
    df = volume.calculate(df)
    prepared = {pair: df}
    date_idx_map = {d: i for i, d in enumerate(df.index)}
    all_dates = sorted(df.index.tolist())

    # 1H Daten laden
    print('Lade 1H Daten...')
    h1_path = Path('data/1HCSV/AUDCAD60.csv')
    df_1h = load_1h_data(h1_path)
    h1_by_date = build_1h_by_date(df_1h)
    print(f'  1H: {len(df_1h)} Candles, {len(h1_by_date)} Tage')

    print()
    print('=' * 100)
    print('  AUDCAD: Daily-Only BE vs 1H-Resolution BE')
    print('=' * 100)

    for mode_name, use_1h in [('DAILY-ONLY (bisherige Methode)', False),
                               ('1H-RESOLUTION (chronologisch)', True)]:
        print(f'\n  --- {mode_name} ---')

        is_t, is_eq, is_cap = backtest_daily(
            prepared, all_dates, date_idx_map, baseline, c1, volume, c2,
            '2010-01-01', '2018-12-31', use_1h=use_1h, h1_by_date=h1_by_date)
        oos_t, oos_eq, oos_cap = backtest_daily(
            prepared, all_dates, date_idx_map, baseline, c1, volume, c2,
            '2019-01-01', '2025-12-31', use_1h=use_1h, h1_by_date=h1_by_date)
        full_t, full_eq, full_cap = backtest_daily(
            prepared, all_dates, date_idx_map, baseline, c1, volume, c2,
            '2010-01-01', '2025-12-31', use_1h=use_1h, h1_by_date=h1_by_date)

        is_m = calc_metrics(is_t, is_eq, is_cap)
        oos_m = calc_metrics(oos_t, oos_eq, oos_cap)
        full_m = calc_metrics(full_t, full_eq, full_cap)

        wins = sum(1 for t in full_t if t.total_pnl_percent > 0)
        losses = sum(1 for t in full_t if t.total_pnl_percent < 0)
        be_exits = sum(1 for t in full_t if t.total_pnl_percent == 0)

        # Zaehle Exit-Typen
        sl_exits = sum(1 for t in full_t if t.exit_reason == 'stop_loss')
        tp_exits = sum(1 for t in full_t if t.exit_reason == 'trailing_stop')
        eod = sum(1 for t in full_t if t.exit_reason == 'end_of_data')

        print(f'    IS:   CAGR={is_m["cagr"]:>+8.1f}%  DD={is_m["max_drawdown"]:>7.1f}%  PF={is_m["profit_factor"]:.2f}  Trades={is_m["total_trades"]}')
        print(f'    OOS:  CAGR={oos_m["cagr"]:>+8.1f}%  DD={oos_m["max_drawdown"]:>7.1f}%  PF={oos_m["profit_factor"]:.2f}  Trades={oos_m["total_trades"]}')
        print(f'    FULL: CAGR={full_m["cagr"]:>+8.1f}%  DD={full_m["max_drawdown"]:>7.1f}%  PF={full_m["profit_factor"]:.2f}  Trades={full_m["total_trades"]}')
        print(f'    W={wins} L={losses} BE={be_exits}  WR={full_m["win_rate"]:.1f}%')
        print(f'    Exits: SL={sl_exits} Trail={tp_exits} EOD={eod}')
        print(f'    Endkapital: {full_cap:,.0f}')

        # Jahr fuer Jahr
        print(f'\n    Jahr-fuer-Jahr:')
        for year in range(2010, 2026):
            year_trades = [t for t in full_t if t.entry_date.year == year]
            if not year_trades:
                continue
            yr_wins = sum(1 for t in year_trades if t.total_pnl_percent > 0)
            yr_losses = sum(1 for t in year_trades if t.total_pnl_percent < 0)
            yr_be = sum(1 for t in year_trades if t.total_pnl_percent == 0)
            yr_pnl = sum(t.total_pnl_percent for t in year_trades) * 100
            yr_sl = sum(1 for t in year_trades if t.exit_reason == 'stop_loss')
            marker = ' ***' if year >= 2019 else ''
            print(f'      {year}: {yr_pnl:>+7.1f}%  W={yr_wins} L={yr_losses} BE={yr_be} SL={yr_sl}  ({len(year_trades)} Trades){marker}')

    # ============================================================
    # TRADE-BY-TRADE VERGLEICH
    # ============================================================
    print('\n' + '=' * 100)
    print('  TRADE-BY-TRADE VERGLEICH (wo Ergebnisse sich unterscheiden)')
    print('=' * 100)

    # Nochmal beide laufen lassen fuer Full
    daily_t, _, _ = backtest_daily(
        prepared, all_dates, date_idx_map, baseline, c1, volume, c2,
        '2010-01-01', '2025-12-31', use_1h=False)
    h1_t, _, _ = backtest_daily(
        prepared, all_dates, date_idx_map, baseline, c1, volume, c2,
        '2010-01-01', '2025-12-31', use_1h=True, h1_by_date=h1_by_date)

    # Vergleich: gleiche Entry-Dates matchen
    daily_by_date = {t.entry_date: t for t in daily_t}
    h1_by_date_trades = {t.entry_date: t for t in h1_t}

    all_entry_dates = sorted(set(list(daily_by_date.keys()) + list(h1_by_date_trades.keys())))

    diffs = 0
    better_1h = 0
    worse_1h = 0
    same = 0

    for ed in all_entry_dates:
        td = daily_by_date.get(ed)
        th = h1_by_date_trades.get(ed)

        if td is None or th is None:
            # Trade existiert nur in einer Version
            if td is None and th is not None:
                print(f'  NUR 1H:    {ed.strftime("%Y-%m-%d")} {th.direction.name:5s} PnL={th.total_pnl_percent*100:>+6.2f}% exit={th.exit_reason}')
                diffs += 1
            elif th is None and td is not None:
                print(f'  NUR DAILY: {ed.strftime("%Y-%m-%d")} {td.direction.name:5s} PnL={td.total_pnl_percent*100:>+6.2f}% exit={td.exit_reason}')
                diffs += 1
            continue

        # Beide existieren - PnL vergleichen
        d_pnl = td.total_pnl_percent * 100
        h_pnl = th.total_pnl_percent * 100
        diff = h_pnl - d_pnl

        if abs(diff) > 0.01:  # Nur signifikante Unterschiede
            diffs += 1
            if diff > 0:
                better_1h += 1
            else:
                worse_1h += 1
            if diffs <= 50:  # Max 50 zeigen
                print(f'  {ed.strftime("%Y-%m-%d")} {td.direction.name:5s} '
                      f'Daily={d_pnl:>+6.2f}% ({td.exit_reason:15s}) '
                      f'1H={h_pnl:>+6.2f}% ({th.exit_reason:15s}) '
                      f'Diff={diff:>+6.2f}%')
        else:
            same += 1

    print(f'\n  Zusammenfassung:')
    print(f'    Identisch: {same}')
    print(f'    Unterschiedlich: {diffs}')
    print(f'    1H besser: {better_1h}')
    print(f'    1H schlechter: {worse_1h}')

    print()
