"""
Test: Flexible SL-Anpassung
Wenn Preis X ATR in Profit geht -> SL auf Entry +/- Y ATR
X = Trigger-Level (wie weit muss Preis in Profit gehen)
Y = SL-Verschiebung (negativ=noch Verlust, 0=BE, positiv=Gewinn gesichert)

Aktuell: X=0.10, Y=0.00 (Breakeven)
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
BASE_RISK = 0.02
MAX_DIST = 3.0
PENDING_WINDOW = 7
DD_THRESHOLDS = [(-0.15, 0.75), (-0.25, 0.50), (-0.40, 0.25)]


def backtest(prepared, all_dates, date_idx_maps, baseline, c1, volume, c2,
             trade_start, trade_end, trigger_x, sl_y):
    """
    trigger_x: Preis muss X ATR in Profit gehen um SL-Anpassung auszuloesen
    sl_y: SL wird auf Entry + Y*ATR gesetzt (LONG) bzw Entry - Y*ATR (SHORT)
          Y=0 -> Breakeven, Y<0 -> noch im Verlust, Y>0 -> Gewinn gesichert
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
                    elif trigger_x > 0 and not getattr(trade, '_sl_adjusted', False):
                        trigger_level = trade.entry_price + trigger_x * trade.atr_at_entry
                        if high >= trigger_level:
                            new_sl = trade.entry_price + sl_y * trade.atr_at_entry
                            trade.current_sl = new_sl
                            trade._sl_adjusted = True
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
                    elif trigger_x > 0 and not getattr(trade, '_sl_adjusted', False):
                        trigger_level = trade.entry_price - trigger_x * trade.atr_at_entry
                        if low <= trigger_level:
                            new_sl = trade.entry_price - sl_y * trade.atr_at_entry
                            trade.current_sl = new_sl
                            trade._sl_adjusted = True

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
            current_risk = get_risk()
            sl = cp - atr * SL_ATR if p_dir == Signal.LONG else cp + atr * SL_ATR
            trade = Trade(pair=pair, entry_date=date, entry_price=cp,
                          direction=p_dir, initial_sl=sl, atr_at_entry=atr)
            trade.risk_used = current_risk
            trade._sl_adjusted = False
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
    print('=' * 120)
    print('  TEST: FLEXIBLE SL-ANPASSUNG (X ATR Trigger -> SL auf Entry + Y ATR)')
    print('  28 Paare | 2010-2025 | IS: 2010-2018, OOS: 2019-2025')
    print('=' * 120)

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

    # Grid: X (trigger) and Y (SL adjustment)
    x_values = [0.10, 0.25, 0.50, 0.75, 1.00]
    y_values = [-0.50, -0.25, 0.00, 0.10, 0.25, 0.50]

    # Also test no BE (baseline)
    results = []

    # Baseline: no SL adjustment
    print('  Testing: Kein BE (Baseline)...')
    is_t, is_eq, is_cap = backtest(prepared, all_dates, date_idx_maps,
                                    baseline, c1, volume, c2, '2010-01-01', '2018-12-31', 0, 0)
    oos_t, oos_eq, oos_cap = backtest(prepared, all_dates, date_idx_maps,
                                       baseline, c1, volume, c2, '2019-01-01', '2025-12-31', 0, 0)
    full_t, full_eq, full_cap = backtest(prepared, all_dates, date_idx_maps,
                                          baseline, c1, volume, c2, '2010-01-01', '2025-12-31', 0, 0)
    is_m = calc_metrics(is_t, is_eq, is_cap)
    oos_m = calc_metrics(oos_t, oos_eq, oos_cap)
    full_m = calc_metrics(full_t, full_eq, full_cap)
    results.append({
        'x': 0, 'y': 0, 'label': 'Kein BE',
        'is': is_m, 'oos': oos_m, 'full': full_m,
        'full_cap': full_cap,
    })

    # Grid test
    total_combos = len(x_values) * len(y_values)
    done = 0
    for x in x_values:
        for y in y_values:
            # Y must be < X (SL can't be ahead of trigger)
            if y >= x:
                continue
            done += 1
            label = f'X={x:.2f} Y={y:+.2f}'
            print(f'  Testing {done}: {label}...')

            is_t, is_eq, is_cap = backtest(prepared, all_dates, date_idx_maps,
                                            baseline, c1, volume, c2, '2010-01-01', '2018-12-31', x, y)
            oos_t, oos_eq, oos_cap = backtest(prepared, all_dates, date_idx_maps,
                                               baseline, c1, volume, c2, '2019-01-01', '2025-12-31', x, y)
            full_t, full_eq, full_cap = backtest(prepared, all_dates, date_idx_maps,
                                                  baseline, c1, volume, c2, '2010-01-01', '2025-12-31', x, y)
            is_m = calc_metrics(is_t, is_eq, is_cap)
            oos_m = calc_metrics(oos_t, oos_eq, oos_cap)
            full_m = calc_metrics(full_t, full_eq, full_cap)
            results.append({
                'x': x, 'y': y, 'label': label,
                'is': is_m, 'oos': oos_m, 'full': full_m,
                'full_cap': full_cap,
            })

    # Print results sorted by OOS CAGR
    print('\n\n')
    print('=' * 120)
    print('  ERGEBNISSE (sortiert nach OOS CAGR)')
    print('=' * 120)

    results.sort(key=lambda r: r['oos']['cagr'], reverse=True)

    print(f"\n  {'#':>3} {'Trigger X':>10} {'SL Y':>8} | {'CAGR IS':>9} {'CAGR OOS':>10} {'CAGR Ges':>10} | {'DD IS':>7} {'DD OOS':>8} {'DD Ges':>8} | {'PF Ges':>7} {'WR Ges':>7} {'Trades':>7} | {'CAGR/DD':>8}")
    print(f"  {'':>3} {'':>10} {'':>8} | {'':>9} {'':>10} {'':>10} | {'':>7} {'':>8} {'':>8} | {'':>7} {'':>7} {'':>7} | {'OOS':>8}")
    print(f"  {'-'*3} {'-'*10} {'-'*8} | {'-'*9} {'-'*10} {'-'*10} | {'-'*7} {'-'*8} {'-'*8} | {'-'*7} {'-'*7} {'-'*7} | {'-'*8}")

    # Mark current (X=0.10, Y=0.00) and baseline
    for i, r in enumerate(results):
        marker = ''
        if r['x'] == 0 and r['y'] == 0:
            marker = ' <- BASELINE'
        elif r['x'] == 0.10 and r['y'] == 0.00:
            marker = ' <- AKTUELL'

        oos_cagr_dd = r['oos']['cagr'] / abs(r['oos']['max_drawdown']) if r['oos']['max_drawdown'] != 0 else 0

        x_str = f"{r['x']:.2f}" if r['x'] > 0 else '-'
        y_str = f"{r['y']:+.2f}" if r['x'] > 0 else '-'

        print(f"  {i+1:>3} {x_str:>10} {y_str:>8} | "
              f"{r['is']['cagr']:>+8.1f}% {r['oos']['cagr']:>+9.1f}% {r['full']['cagr']:>+9.1f}% | "
              f"{r['is']['max_drawdown']:>6.1f}% {r['oos']['max_drawdown']:>7.1f}% {r['full']['max_drawdown']:>7.1f}% | "
              f"{r['full']['profit_factor']:>7.2f} {r['full']['win_rate']:>6.1f}% {r['full']['total_trades']:>7d} | "
              f"{oos_cagr_dd:>8.2f}{marker}")

    # Top 5 detail
    print('\n\n')
    print('=' * 120)
    print('  TOP 5 vs AKTUELL vs BASELINE')
    print('=' * 120)

    # Find current and baseline
    current = next((r for r in results if r['x'] == 0.10 and r['y'] == 0.00), None)
    baseline_r = next((r for r in results if r['x'] == 0 and r['y'] == 0), None)

    highlights = results[:5]
    if current and current not in highlights:
        highlights.append(current)
    if baseline_r and baseline_r not in highlights:
        highlights.append(baseline_r)

    for r in highlights:
        marker = ''
        if r['x'] == 0 and r['y'] == 0:
            marker = ' (BASELINE - kein BE)'
        elif r['x'] == 0.10 and r['y'] == 0.00:
            marker = ' (AKTUELL)'

        x_str = f"X={r['x']:.2f}" if r['x'] > 0 else 'Kein BE'
        y_str = f", Y={r['y']:+.2f}" if r['x'] > 0 else ''

        print(f"\n  {x_str}{y_str}{marker}:")
        print(f"    IS:     CAGR={r['is']['cagr']:>+7.1f}%  DD={r['is']['max_drawdown']:>6.1f}%  PF={r['is']['profit_factor']:>5.2f}  Trades={r['is']['total_trades']}")
        print(f"    OOS:    CAGR={r['oos']['cagr']:>+7.1f}%  DD={r['oos']['max_drawdown']:>6.1f}%  PF={r['oos']['profit_factor']:>5.2f}  Trades={r['oos']['total_trades']}")
        print(f"    Gesamt: CAGR={r['full']['cagr']:>+7.1f}%  DD={r['full']['max_drawdown']:>6.1f}%  PF={r['full']['profit_factor']:>5.2f}  Trades={r['full']['total_trades']}")
        oos_ratio = r['oos']['cagr'] / abs(r['oos']['max_drawdown']) if r['oos']['max_drawdown'] != 0 else 0
        print(f"    OOS CAGR/DD: {oos_ratio:.2f}")

    print()
