"""
DIAGNOSE: Warum ist der Unterschied Daily vs 1H so gross?
=========================================================
Vergleicht Daily vs 1H OHNE BE, um zu sehen ob das Grundproblem
beim BE liegt oder tiefer.
Dann analysiert WO genau die Trades auseinanderlaufen.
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
from test_1h_be_trigger import load_all_1h, backtest
import config

ALL_PAIRS = sorted([
    "EURUSD", "GBPUSD", "AUDUSD", "NZDUSD", "USDCAD", "USDCHF", "USDJPY",
    "EURGBP", "EURAUD", "EURNZD", "EURCAD", "EURCHF", "EURJPY",
    "GBPAUD", "GBPNZD", "GBPCAD", "GBPCHF", "GBPJPY",
    "AUDNZD", "AUDCAD", "AUDCHF", "AUDJPY",
    "NZDCAD", "NZDCHF", "NZDJPY",
    "CADCHF", "CADJPY", "CHFJPY",
])

SL_ATR = 1.5
TP_ATR = 2.0
BASE_RISK = 0.02
MAX_DIST = 3.0
PENDING_WINDOW = 7
DD_THRESHOLDS = [(-0.15, 0.75), (-0.25, 0.50), (-0.40, 0.25)]


def backtest_daily_only(prepared, all_dates, date_idx_maps, baseline, c1, volume, c2,
                         trade_start, trade_end, be_atr):
    """Daily-only Backtest (Original-Methode) mit konfigurierbarem BE."""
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

    for date in all_dates:
        if date < ts or date > te:
            continue

        for pair in list(open_t.keys()):
            dim = date_idx_maps[pair]
            if date not in dim:
                continue
            idx = dim[date]
            df = prepared[pair]
            trade = open_t[pair]
            high = df['high'].iat[idx]
            low = df['low'].iat[idx]
            close = df['close'].iat[idx]
            cur_atr = df['atr'].iat[idx]
            if cur_atr != cur_atr:
                cur_atr = trade.atr_at_entry

            if trade.state == TradeState.OPEN:
                if trade.direction == Signal.LONG:
                    if low <= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, 'stop_loss', trade.risk_used)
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
                        trade.tp_date = date
                        trade.tp_price = tp
                    elif be_atr > 0 and trade.current_sl < trade.entry_price:
                        be_level = trade.entry_price + be_atr * trade.atr_at_entry
                        if high >= be_level:
                            trade.current_sl = trade.entry_price
                else:
                    if high >= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, 'stop_loss', trade.risk_used)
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
                        trade.tp_date = date
                        trade.tp_price = tp
                    elif be_atr > 0 and trade.current_sl > trade.entry_price:
                        be_level = trade.entry_price - be_atr * trade.atr_at_entry
                        if low <= be_level:
                            trade.current_sl = trade.entry_price

            elif trade.state == TradeState.PARTIAL:
                if trade.direction == Signal.LONG:
                    if low <= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue
                    ns = close - cur_atr * 2.0
                    if ns > trade.current_sl:
                        trade.current_sl = ns
                else:
                    if high >= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue
                    ns = close + cur_atr * 2.0
                    if ns < trade.current_sl:
                        trade.current_sl = ns

        if capital > peak_equity:
            peak_equity = capital

        for pair in prepared:
            if pair in open_t:
                continue
            dim = date_idx_maps[pair]
            if date not in dim:
                continue
            idx = dim[date]
            if idx < 70:
                continue
            df = prepared[pair]
            if date.dayofweek == 4:
                continue
            bs = baseline.get_signal(df, idx)
            if bs != Signal.NEUTRAL:
                pending[pair] = (bs, PENDING_WINDOW)
            if pair not in pending:
                continue
            p_dir, p_days = pending[pair]
            if p_days <= 0:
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
                pending[pair] = (p_dir, p_days - 1)
                continue
            if c2.get_signal(df, idx) != p_dir:
                pending[pair] = (p_dir, p_days - 1)
                continue
            if not volume.has_volume(df, idx):
                pending[pair] = (p_dir, p_days - 1)
                continue
            atr = df['atr'].iat[idx]
            if atr != atr or atr <= 0:
                continue
            if abs(cp - bv) / atr > MAX_DIST:
                pending[pair] = (p_dir, p_days - 1)
                continue
            current_risk = get_risk()
            sl = cp - atr * SL_ATR if p_dir == Signal.LONG else cp + atr * SL_ATR
            trade = Trade(pair=pair, entry_date=date, entry_price=cp,
                          direction=p_dir, initial_sl=sl, atr_at_entry=atr)
            trade.risk_used = current_risk
            open_t[pair] = trade
            del pending[pair]

        expired = []
        for pair in pending:
            if pair in open_t:
                expired.append(pair)
                continue
            p_dir, p_days = pending[pair]
            pending[pair] = (p_dir, p_days - 1)
            if p_days - 1 <= 0:
                expired.append(pair)
        for pair in expired:
            del pending[pair]

        eq.append({'date': date, 'equity': capital})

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
    print('Lade Daten...')
    all_data = load_all_pairs('data')

    baseline = BASELINES['alma'](period=70)
    c1 = CONFIRMATIONS['cci'](period=20)
    c2 = CONFIRMATIONS['stochastic'](k_period=14, d_period=3, smooth=5)
    volume = VOLUME_INDICATORS['wae']()

    prepared = {}
    date_idx_maps = {}
    for pair in ALL_PAIRS:
        if pair not in all_data:
            continue
        df = all_data[pair].copy()
        df['atr'] = calculate_atr(df, config.ATR_PERIOD)
        df = baseline.calculate(df)
        df = c1.calculate(df)
        df = c2.calculate(df)
        df = volume.calculate(df)
        prepared[pair] = df
        date_idx_maps[pair] = {d: i for i, d in enumerate(df.index)}

    all_dates = sorted(set().union(*[set(df.index.tolist()) for df in prepared.values()]))

    print('Lade 1H Daten...')
    h1_all = load_all_1h('data/1HCSV')

    # ============================================================
    # TEIL 1: OHNE BE - Daily vs 1H (sollte aehnlich sein)
    # ============================================================
    print()
    print('=' * 120)
    print('  TEIL 1: OHNE BE - Daily vs 1H (Basis-Vergleich)')
    print('=' * 120)

    for mode, label in [('daily', 'DAILY'), ('1h', '1H')]:
        if mode == 'daily':
            full_t, full_eq, full_cap = backtest_daily_only(
                prepared, all_dates, date_idx_maps, baseline, c1, volume, c2,
                '2010-01-01', '2025-12-31', be_atr=0.0)
            oos_t, oos_eq, oos_cap = backtest_daily_only(
                prepared, all_dates, date_idx_maps, baseline, c1, volume, c2,
                '2019-01-01', '2025-12-31', be_atr=0.0)
        else:
            full_t, full_eq, full_cap = backtest(
                prepared, all_dates, date_idx_maps, baseline, c1, volume, c2,
                '2010-01-01', '2025-12-31', be_atr=0.0, h1_all=h1_all)
            oos_t, oos_eq, oos_cap = backtest(
                prepared, all_dates, date_idx_maps, baseline, c1, volume, c2,
                '2019-01-01', '2025-12-31', be_atr=0.0, h1_all=h1_all)

        full_m = calc_metrics(full_t, full_eq, full_cap)
        oos_m = calc_metrics(oos_t, oos_eq, oos_cap)
        wins = sum(1 for t in full_t if t.total_pnl_percent > 0)
        losses = sum(1 for t in full_t if t.total_pnl_percent < 0)
        print(f'  {label:6s} OHNE BE: FULL CAGR={full_m["cagr"]:+.1f}% DD={full_m["max_drawdown"]:.1f}% PF={full_m["profit_factor"]:.2f} '
              f'OOS CAGR={oos_m["cagr"]:+.1f}% DD={oos_m["max_drawdown"]:.1f}% '
              f'W={wins} L={losses} Trades={full_m["total_trades"]} Cap={full_cap:,.0f}')

    # ============================================================
    # TEIL 2: MIT BE=0.10 - Daily vs 1H
    # ============================================================
    print()
    print('=' * 120)
    print('  TEIL 2: MIT BE=0.10 - Daily vs 1H')
    print('=' * 120)

    for mode, label in [('daily', 'DAILY'), ('1h', '1H')]:
        if mode == 'daily':
            full_t, full_eq, full_cap = backtest_daily_only(
                prepared, all_dates, date_idx_maps, baseline, c1, volume, c2,
                '2010-01-01', '2025-12-31', be_atr=0.10)
            oos_t, oos_eq, oos_cap = backtest_daily_only(
                prepared, all_dates, date_idx_maps, baseline, c1, volume, c2,
                '2019-01-01', '2025-12-31', be_atr=0.10)
        else:
            full_t, full_eq, full_cap = backtest(
                prepared, all_dates, date_idx_maps, baseline, c1, volume, c2,
                '2010-01-01', '2025-12-31', be_atr=0.10, h1_all=h1_all)
            oos_t, oos_eq, oos_cap = backtest(
                prepared, all_dates, date_idx_maps, baseline, c1, volume, c2,
                '2019-01-01', '2025-12-31', be_atr=0.10, h1_all=h1_all)

        full_m = calc_metrics(full_t, full_eq, full_cap)
        oos_m = calc_metrics(oos_t, oos_eq, oos_cap)
        wins = sum(1 for t in full_t if t.total_pnl_percent > 0)
        losses = sum(1 for t in full_t if t.total_pnl_percent < 0)
        be_exits = sum(1 for t in full_t if t.total_pnl_percent == 0)
        print(f'  {label:6s} BE=0.10: FULL CAGR={full_m["cagr"]:+.1f}% DD={full_m["max_drawdown"]:.1f}% PF={full_m["profit_factor"]:.2f} '
              f'OOS CAGR={oos_m["cagr"]:+.1f}% DD={oos_m["max_drawdown"]:.1f}% '
              f'W={wins} L={losses} BE={be_exits} Trades={full_m["total_trades"]} Cap={full_cap:,.0f}')

    # ============================================================
    # TEIL 3: Trade-by-Trade Analyse - wo divergieren Daily/1H bei BE=0.10?
    # ============================================================
    print()
    print('=' * 120)
    print('  TEIL 3: Trade-Divergenz Analyse (BE=0.10)')
    print('=' * 120)

    daily_t, _, _ = backtest_daily_only(
        prepared, all_dates, date_idx_maps, baseline, c1, volume, c2,
        '2010-01-01', '2025-12-31', be_atr=0.10)
    h1_t, _, _ = backtest(
        prepared, all_dates, date_idx_maps, baseline, c1, volume, c2,
        '2010-01-01', '2025-12-31', be_atr=0.10, h1_all=h1_all)

    # Match by entry_date + pair
    daily_by_key = {}
    for t in daily_t:
        key = (t.pair, t.entry_date)
        daily_by_key[key] = t
    h1_by_key = {}
    for t in h1_t:
        key = (t.pair, t.entry_date)
        h1_by_key[key] = t

    # Kategorisiere Unterschiede
    categories = {
        'daily_win_1h_be': [],     # Daily: Gewinn, 1H: BE-Exit (0%)
        'daily_win_1h_loss': [],   # Daily: Gewinn, 1H: Verlust
        'daily_loss_1h_be': [],    # Daily: Verlust, 1H: BE-Exit (besser)
        'daily_loss_1h_win': [],   # Daily: Verlust, 1H: Gewinn
        'daily_be_1h_loss': [],    # Daily: BE, 1H: Verlust
        'daily_be_1h_win': [],     # Daily: BE, 1H: Gewinn
        'same': 0,
        'only_daily': 0,
        'only_1h': 0,
    }

    all_keys = set(list(daily_by_key.keys()) + list(h1_by_key.keys()))
    for key in all_keys:
        td = daily_by_key.get(key)
        th = h1_by_key.get(key)

        if td is None:
            categories['only_1h'] += 1
            continue
        if th is None:
            categories['only_daily'] += 1
            continue

        d_pnl = td.total_pnl_percent
        h_pnl = th.total_pnl_percent

        if abs(d_pnl - h_pnl) < 0.0001:
            categories['same'] += 1
            continue

        if d_pnl > 0 and h_pnl == 0:
            categories['daily_win_1h_be'].append((key, td, th))
        elif d_pnl > 0 and h_pnl < 0:
            categories['daily_win_1h_loss'].append((key, td, th))
        elif d_pnl < 0 and h_pnl == 0:
            categories['daily_loss_1h_be'].append((key, td, th))
        elif d_pnl < 0 and h_pnl > 0:
            categories['daily_loss_1h_win'].append((key, td, th))
        elif d_pnl == 0 and h_pnl < 0:
            categories['daily_be_1h_loss'].append((key, td, th))
        elif d_pnl == 0 and h_pnl > 0:
            categories['daily_be_1h_win'].append((key, td, th))
        else:
            # Beide positiv oder beide negativ aber unterschiedlich
            if d_pnl > h_pnl:
                categories['daily_win_1h_be'].append((key, td, th))  # daily besser
            else:
                categories['daily_loss_1h_be'].append((key, td, th))  # 1h besser

    print(f'  Identische Trades:           {categories["same"]}')
    print(f'  Nur in Daily:                {categories["only_daily"]}')
    print(f'  Nur in 1H:                   {categories["only_1h"]}')
    print()
    print(f'  Daily GEWINN -> 1H BE-Exit:  {len(categories["daily_win_1h_be"])} (Daily ueberschaetzt)')
    print(f'  Daily GEWINN -> 1H VERLUST:  {len(categories["daily_win_1h_loss"])} (Daily STARK ueberschaetzt)')
    print(f'  Daily VERLUST -> 1H BE-Exit: {len(categories["daily_loss_1h_be"])} (1H besser)')
    print(f'  Daily VERLUST -> 1H GEWINN:  {len(categories["daily_loss_1h_win"])} (1H besser)')
    print(f'  Daily BE -> 1H VERLUST:      {len(categories["daily_be_1h_loss"])} (1H schlechter)')
    print(f'  Daily BE -> 1H GEWINN:       {len(categories["daily_be_1h_win"])} (1H besser)')

    # Zeige die wichtigste Kategorie: Daily Gewinne die in 1H zu BE werden
    cat = categories['daily_win_1h_be']
    if cat:
        # Analysiere: an welchem Tag nach Entry passiert der BE-Exit?
        print(f'\n  Analyse der {len(cat)} "Daily Gewinn -> 1H BE" Trades:')
        days_to_be = []
        for key, td, th in cat:
            if th.exit_date and th.entry_date:
                days = (th.exit_date - th.entry_date).days
                days_to_be.append(days)

        if days_to_be:
            print(f'    BE-Exit nach Entry:')
            print(f'      Tag 0 (selber Tag):  {sum(1 for d in days_to_be if d == 0)}')
            print(f'      Tag 1:               {sum(1 for d in days_to_be if d == 1)}')
            print(f'      Tag 2:               {sum(1 for d in days_to_be if d == 2)}')
            print(f'      Tag 3-5:             {sum(1 for d in days_to_be if 3 <= d <= 5)}')
            print(f'      Tag 6-10:            {sum(1 for d in days_to_be if 6 <= d <= 10)}')
            print(f'      Tag 11+:             {sum(1 for d in days_to_be if d > 10)}')
            print(f'      Durchschnitt:        {np.mean(days_to_be):.1f} Tage')
            print(f'      Median:              {np.median(days_to_be):.1f} Tage')

    # ============================================================
    # TEIL 4: Pruefen ob 1H Candle-Zeiten zum Daily passen
    # ============================================================
    print()
    print('=' * 120)
    print('  TEIL 4: Daten-Alignment Check')
    print('=' * 120)

    # Vergleiche Daily OHLC mit aggregierten 1H OHLC fuer ein paar Tage
    pair = 'EURUSD'
    df_daily = prepared[pair]
    h1_pair = h1_all.get(pair, {})

    print(f'  {pair} - Vergleich Daily OHLC vs aggregiertes 1H OHLC:')
    print(f'  {"Datum":<12s} {"D-Open":>8s} {"D-High":>8s} {"D-Low":>8s} {"D-Close":>8s}  '
          f'{"1H-Open":>8s} {"1H-High":>8s} {"1H-Low":>8s} {"1H-Close":>8s}  '
          f'{"H-diff":>7s} {"L-diff":>7s} {"#1H":>4s}')

    check_dates = [d for d in df_daily.index if d.year == 2024 and d.month == 1][:10]
    for date in check_dates:
        idx = date_idx_maps[pair].get(date)
        if idx is None:
            continue
        d_open = df_daily['open'].iat[idx]
        d_high = df_daily['high'].iat[idx]
        d_low = df_daily['low'].iat[idx]
        d_close = df_daily['close'].iat[idx]

        h1 = h1_pair.get(date)
        if h1 is None:
            print(f'  {date.strftime("%Y-%m-%d"):<12s} {d_open:.5f} {d_high:.5f} {d_low:.5f} {d_close:.5f}  KEINE 1H DATEN')
            continue

        h_highs, h_lows, h_closes = h1
        h1_high = h_highs.max()
        h1_low = h_lows.min()
        h1_open = h_highs[0]  # Approximation
        h1_close = h_closes[-1]
        h_diff = abs(d_high - h1_high)
        l_diff = abs(d_low - h1_low)
        n_candles = len(h_highs)

        print(f'  {date.strftime("%Y-%m-%d"):<12s} {d_open:.5f} {d_high:.5f} {d_low:.5f} {d_close:.5f}  '
              f'{h1_open:.5f} {h1_high:.5f} {h1_low:.5f} {h1_close:.5f}  '
              f'{h_diff:.5f} {l_diff:.5f} {n_candles:>4d}')

    print()
