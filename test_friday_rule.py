"""
Test: Freitags-Regel Varianten
- ALT: Freitag komplett eingefroren (kein Cross, keine Confirmation, kein Entry)
- NEU: Freitag setzt Pending + prueft Confirmations, aber kein Entry am Freitag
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
BE_ATR = 0.10
BASE_RISK = 0.02
MAX_DIST = 3.0
PENDING_WINDOW = 7
DD_THRESHOLDS = [(-0.15, 0.75), (-0.25, 0.50), (-0.40, 0.25)]


def backtest(prepared, all_dates, date_idx_maps, baseline, c1, volume, c2,
             trade_start, trade_end, friday_mode='freeze'):
    """
    friday_mode:
      'freeze' = ALT: Freitag komplett eingefroren
      'no_entry' = NEU: Freitag setzt Pending/Confirmations, aber kein Entry
      'none' = Kein Freitags-Filter (alles erlaubt)
    """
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

        # Trade management (same for all modes)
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
                    elif trade.current_sl < trade.entry_price:
                        be_level = trade.entry_price + BE_ATR * trade.atr_at_entry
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
                    elif trade.current_sl > trade.entry_price:
                        be_level = trade.entry_price - BE_ATR * trade.atr_at_entry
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

        is_friday = date.dayofweek == 4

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

            # Friday handling
            if friday_mode == 'freeze' and is_friday:
                continue  # Skip everything on Friday

            # Cross detection (runs on Friday in 'no_entry' and 'none' modes)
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

            c1_sig = c1.get_signal(df, idx)
            if c1_sig != p_dir:
                pending[pair] = (p_dir, p_days - 1)
                continue
            c2_sig = c2.get_signal(df, idx)
            if c2_sig != p_dir:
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

            # No entry on Friday in 'no_entry' mode
            if friday_mode == 'no_entry' and is_friday:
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


def run_test(prepared, all_dates, date_idx_maps, baseline, c1, volume, c2, friday_mode, label):
    # IS
    is_t, is_eq, is_cap = backtest(prepared, all_dates, date_idx_maps,
                                    baseline, c1, volume, c2,
                                    '2010-01-01', '2018-12-31', friday_mode)
    # OOS
    oos_t, oos_eq, oos_cap = backtest(prepared, all_dates, date_idx_maps,
                                       baseline, c1, volume, c2,
                                       '2019-01-01', '2025-12-31', friday_mode)
    # Full
    full_t, full_eq, full_cap = backtest(prepared, all_dates, date_idx_maps,
                                          baseline, c1, volume, c2,
                                          '2010-01-01', '2025-12-31', friday_mode)

    is_m = calc_metrics(is_t, is_eq, is_cap)
    oos_m = calc_metrics(oos_t, oos_eq, oos_cap)
    full_m = calc_metrics(full_t, full_eq, full_cap)

    # Per-pair stats
    pair_pnl = {}
    for t in full_t:
        if t.pair not in pair_pnl:
            pair_pnl[t.pair] = 0
        pair_pnl[t.pair] += t.total_pnl_percent * 100
    pos_pairs = sum(1 for v in pair_pnl.values() if v > 0)
    neg_pairs = sum(1 for v in pair_pnl.values() if v <= 0)

    # Friday entries
    fri_entries = sum(1 for t in full_t if t.entry_date and t.entry_date.dayofweek == 4)

    return {
        'label': label,
        'is': is_m, 'oos': oos_m, 'full': full_m,
        'is_cap': is_cap, 'oos_cap': oos_cap, 'full_cap': full_cap,
        'pos_pairs': pos_pairs, 'neg_pairs': neg_pairs,
        'fri_entries': fri_entries,
        'pair_pnl': pair_pnl,
    }


if __name__ == '__main__':
    print('=' * 110)
    print('  TEST: FREITAGS-REGEL VARIANTEN (28 Paare, BE@0.10ATR)')
    print('=' * 110)

    print('\n  Lade Daten...')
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
    print(f'  {len(prepared)} Paare geladen\n')

    modes = [
        ('freeze', 'Freitag FREEZE (aktuell)'),
        ('no_entry', 'Freitag NO-ENTRY (Pending OK)'),
        ('none', 'Kein Freitags-Filter'),
    ]

    results = []
    for mode, label in modes:
        print(f'  Testing: {label}...')
        r = run_test(prepared, all_dates, date_idx_maps, baseline, c1, volume, c2, mode, label)
        results.append(r)

    # Print comparison
    print('\n')
    print('=' * 110)
    print('  VERGLEICH')
    print('=' * 110)

    print(f"\n  {'Metrik':<28s}", end='')
    for r in results:
        print(f"  {r['label']:>28s}", end='')
    print()
    print(f"  {'-'*28}", end='')
    for _ in results:
        print(f"  {'-'*28}", end='')
    print()

    rows = [
        ('CAGR Gesamt', lambda r: f"{r['full']['cagr']:>+27.1f}%"),
        ('CAGR IS', lambda r: f"{r['is']['cagr']:>+27.1f}%"),
        ('CAGR OOS', lambda r: f"{r['oos']['cagr']:>+27.1f}%"),
        ('Max DD Gesamt', lambda r: f"{r['full']['max_drawdown']:>27.1f}%"),
        ('Max DD IS', lambda r: f"{r['is']['max_drawdown']:>27.1f}%"),
        ('Max DD OOS', lambda r: f"{r['oos']['max_drawdown']:>27.1f}%"),
        ('CAGR/DD Gesamt', lambda r: f"{r['full']['cagr']/abs(r['full']['max_drawdown']) if r['full']['max_drawdown'] != 0 else 0:>28.2f}"),
        ('CAGR/DD OOS', lambda r: f"{r['oos']['cagr']/abs(r['oos']['max_drawdown']) if r['oos']['max_drawdown'] != 0 else 0:>28.2f}"),
        ('Profit Factor Gesamt', lambda r: f"{r['full']['profit_factor']:>28.2f}"),
        ('Profit Factor OOS', lambda r: f"{r['oos']['profit_factor']:>28.2f}"),
        ('Win Rate Gesamt', lambda r: f"{r['full']['win_rate']:>27.1f}%"),
        ('Win Rate OOS', lambda r: f"{r['oos']['win_rate']:>27.1f}%"),
        ('Trades Gesamt', lambda r: f"{r['full']['total_trades']:>28d}"),
        ('Trades IS', lambda r: f"{r['is']['total_trades']:>28d}"),
        ('Trades OOS', lambda r: f"{r['oos']['total_trades']:>28d}"),
        ('Freitag-Entries', lambda r: f"{r['fri_entries']:>28d}"),
        ('Positive Paare', lambda r: f"{r['pos_pairs']:>28d}"),
        ('Negative Paare', lambda r: f"{r['neg_pairs']:>28d}"),
        ('Endkapital', lambda r: f"{r['full_cap']:>27,.0f}$"),
    ]

    for label, fn in rows:
        print(f"  {label:<28s}", end='')
        for r in results:
            print(f"  {fn(r)}", end='')
        print()

    # Per-pair comparison for negative pairs
    print('\n')
    print('=' * 110)
    print('  PER-PAIR PnL VERGLEICH (sortiert nach Differenz)')
    print('=' * 110)

    all_pair_list = sorted(ALL_PAIRS)
    diffs = []
    for pair in all_pair_list:
        freeze_pnl = results[0]['pair_pnl'].get(pair, 0)
        noentry_pnl = results[1]['pair_pnl'].get(pair, 0)
        diffs.append((pair, freeze_pnl, noentry_pnl, noentry_pnl - freeze_pnl))

    diffs.sort(key=lambda x: x[3])

    print(f"\n  {'Pair':<8s}  {'FREEZE':>10s}  {'NO-ENTRY':>10s}  {'Diff':>10s}")
    print(f"  {'-'*8}  {'-'*10}  {'-'*10}  {'-'*10}")
    for pair, freeze, noentry, diff in diffs:
        marker = ' <<' if diff < -5 else (' >>' if diff > 5 else '')
        print(f"  {pair:<8s}  {freeze:>+9.1f}%  {noentry:>+9.1f}%  {diff:>+9.1f}%{marker}")

    total_f = sum(d[1] for d in diffs)
    total_n = sum(d[2] for d in diffs)
    total_d = sum(d[3] for d in diffs)
    print(f"  {'-'*8}  {'-'*10}  {'-'*10}  {'-'*10}")
    print(f"  {'TOTAL':<8s}  {total_f:>+9.1f}%  {total_n:>+9.1f}%  {total_d:>+9.1f}%")

    # Fazit
    print('\n')
    print('=' * 110)
    print('  FAZIT')
    print('=' * 110)
    freeze = results[0]
    noentry = results[1]
    cagr_diff = noentry['full']['cagr'] - freeze['full']['cagr']
    oos_diff = noentry['oos']['cagr'] - freeze['oos']['cagr']
    dd_diff = noentry['full']['max_drawdown'] - freeze['full']['max_drawdown']

    print(f"\n  Freitag NO-ENTRY vs FREEZE:")
    print(f"    CAGR Gesamt:  {cagr_diff:>+.1f}%")
    print(f"    CAGR OOS:     {oos_diff:>+.1f}%")
    print(f"    Max DD:       {dd_diff:>+.1f}%")

    if noentry['full']['cagr'] > freeze['full']['cagr'] and noentry['full']['max_drawdown'] >= freeze['full']['max_drawdown']:
        print('\n  -> NO-ENTRY ist BESSER: Hoehere Returns bei gleichem/besserem DD')
    elif noentry['full']['cagr'] > freeze['full']['cagr']:
        print('\n  -> NO-ENTRY hat hoeheren CAGR aber auch tieferen DD - Trade-off')
    else:
        print('\n  -> FREEZE bleibt besser')
    print()
