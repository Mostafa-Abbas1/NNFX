"""
TOP 20 - ALTERNATIVE BASELINES TEST
=====================================
Aktuell: ALMA(60) + CCI(20) + Stochastic(14,3,5) + WAE
SL=1.5, TP=2.0, Risk=2.0%, Full Close, MaxDist=3.0, Pending(7d)
DD-Throttle mild

Teste alle verfuegbaren Baselines mit verschiedenen Perioden.
Jede Baseline bekommt eigene DataFrame-Kopie (Column-Name-Bug vermeiden).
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

IS_START = '2010-01-01'
IS_END = '2018-12-31'
OOS_START = '2019-01-01'
OOS_END = '2025-12-31'

TOP_20 = sorted([
    "GBPJPY", "AUDNZD", "USDCHF", "EURAUD", "NZDCAD", "NZDJPY", "AUDJPY",
    "AUDUSD", "GBPCAD", "NZDUSD", "CADJPY", "AUDCAD", "USDCAD", "EURNZD",
    "EURCAD", "GBPNZD", "EURGBP", "CADCHF", "GBPCHF", "EURUSD",
])

SL_ATR = 1.5
TP_ATR = 2.0
BASE_RISK = 0.02
MAX_DIST = 3.0
PENDING_WINDOW = 7

# DD-Throttle mild
DD_THRESHOLDS = [(-0.15, 0.75), (-0.25, 0.50), (-0.40, 0.25)]


def backtest(prepared, all_dates, date_idx_maps, baseline, c1, volume, c2,
             trade_start, trade_end):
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


def main():
    print("=" * 130)
    print("  ALTERNATIVE BASELINES TEST")
    print("  Baseline + CCI(20) + Stochastic(14,3,5) + WAE | SL=1.5, TP=2.0, Pending(7d)")
    print("  Top 20 Paare | DD-Throttle mild | Full Close | MaxDist=3.0")
    print("=" * 130)

    print("\n  Lade Daten...")
    all_pairs = load_all_pairs('data')

    c1 = CONFIRMATIONS['cci'](period=20)
    c2 = CONFIRMATIONS['stochastic'](k_period=14, d_period=3, smooth=5)
    volume = VOLUME_INDICATORS['wae']()

    # Pre-compute base data (ATR + C1 + C2 + Volume, no baseline yet)
    base_prepared = {}
    for pair in TOP_20:
        if pair not in all_pairs:
            continue
        df = all_pairs[pair].copy()
        df['atr'] = calculate_atr(df, config.ATR_PERIOD)
        df = c1.calculate(df)
        df = c2.calculate(df)
        df = volume.calculate(df)
        base_prepared[pair] = df

    all_dates = sorted(set().union(*[set(df.index.tolist()) for df in base_prepared.values()]))
    print(f"  {len(base_prepared)} Paare geladen\n")

    # =========================================================================
    # Define baseline configurations to test
    # =========================================================================
    baseline_configs = [
        # ALMA variants
        ('ALMA(50)', 'alma', {'period': 50}),
        ('ALMA(60)', 'alma', {'period': 60}),
        ('ALMA(70)', 'alma', {'period': 70}),
        ('ALMA(80)', 'alma', {'period': 80}),
        ('ALMA(100)', 'alma', {'period': 100}),

        # Kijun-Sen variants
        ('Kijun(20)', 'kijun_sen', {'period': 20}),
        ('Kijun(26)', 'kijun_sen', {'period': 26}),
        ('Kijun(30)', 'kijun_sen', {'period': 30}),
        ('Kijun(40)', 'kijun_sen', {'period': 40}),
        ('Kijun(52)', 'kijun_sen', {'period': 52}),

        # McGinley Dynamic variants
        ('McGinley(14)', 'mcginley', {'period': 14}),
        ('McGinley(20)', 'mcginley', {'period': 20}),
        ('McGinley(30)', 'mcginley', {'period': 30}),
        ('McGinley(50)', 'mcginley', {'period': 50}),

        # EMA variants
        ('EMA(50)', 'ema', {'period': 50}),
        ('EMA(60)', 'ema', {'period': 60}),
        ('EMA(80)', 'ema', {'period': 80}),
        ('EMA(100)', 'ema', {'period': 100}),

        # SMA variants
        ('SMA(50)', 'sma', {'period': 50}),
        ('SMA(60)', 'sma', {'period': 60}),
        ('SMA(80)', 'sma', {'period': 80}),

        # KAMA variants
        ('KAMA(10)', 'kama', {'period': 10}),
        ('KAMA(14)', 'kama', {'period': 14}),
        ('KAMA(20)', 'kama', {'period': 20}),
        ('KAMA(30)', 'kama', {'period': 30}),

        # HMA variants
        ('HMA(20)', 'hma', {'period': 20}),
        ('HMA(30)', 'hma', {'period': 30}),
        ('HMA(40)', 'hma', {'period': 40}),
        ('HMA(50)', 'hma', {'period': 50}),
        ('HMA(60)', 'hma', {'period': 60}),
    ]

    print(f"  Teste {len(baseline_configs)} Baseline-Konfigurationen...\n")

    results = []
    for label, bl_key, bl_params in baseline_configs:
        baseline = BASELINES[bl_key](**bl_params)

        # Each baseline gets its own DataFrame copy
        prepared = {}
        date_idx_maps = {}
        for pair, df_base in base_prepared.items():
            df = df_base.copy()
            df = baseline.calculate(df)
            prepared[pair] = df
            date_idx_maps[pair] = {d: i for i, d in enumerate(df.index)}

        is_t, is_eq, is_cap = backtest(prepared, all_dates, date_idx_maps,
                                        baseline, c1, volume, c2,
                                        IS_START, IS_END)
        oos_t, oos_eq, oos_cap = backtest(prepared, all_dates, date_idx_maps,
                                            baseline, c1, volume, c2,
                                            OOS_START, OOS_END)
        is_m = calc_metrics(is_t, is_eq, is_cap)
        oos_m = calc_metrics(oos_t, oos_eq, oos_cap)

        results.append({
            'label': label, 'bl_key': bl_key,
            'is_tr': is_m['total_trades'], 'is_wr': is_m['win_rate'],
            'is_pf': is_m['profit_factor'], 'is_cagr': is_m['cagr'],
            'is_dd': is_m['max_drawdown'],
            'oos_tr': oos_m['total_trades'], 'oos_wr': oos_m['win_rate'],
            'oos_pf': oos_m['profit_factor'], 'oos_cagr': oos_m['cagr'],
            'oos_dd': oos_m['max_drawdown'],
        })

        is_ref = label == 'ALMA(60)'
        marker = ' <<< AKTUELL' if is_ref else ''
        print(f"  {label:<18} IS: Tr={is_m['total_trades']:>5}, WR={is_m['win_rate']:>5.1f}%, "
              f"PF={is_m['profit_factor']:>5.2f}, CAGR={is_m['cagr']:>6.1f}%, DD={is_m['max_drawdown']:>5.1f}%  |  "
              f"OOS: Tr={oos_m['total_trades']:>5}, WR={oos_m['win_rate']:>5.1f}%, "
              f"PF={oos_m['profit_factor']:>5.2f}, CAGR={oos_m['cagr']:>6.1f}%, DD={oos_m['max_drawdown']:>5.1f}%{marker}")

    # =========================================================================
    # Results sorted by OOS CAGR
    # =========================================================================
    print(f"\n\n  {'='*130}")
    print(f"  ALLE ERGEBNISSE (sortiert nach OOS CAGR)")
    print(f"  {'='*130}\n")

    results.sort(key=lambda x: x['oos_cagr'], reverse=True)

    print(f"  {'#':>2} {'Baseline':<18} | {'IS Tr':>5} {'IS WR':>6} {'IS PF':>6} {'IS CAGR':>8} {'IS DD':>7} | "
          f"{'OOS Tr':>6} {'OOS WR':>7} {'OOS PF':>7} {'OOS CAGR':>9} {'OOS DD':>7}")
    print(f"  -- {'-'*18} | {'-'*5} {'-'*6} {'-'*6} {'-'*8} {'-'*7} | "
          f"{'-'*6} {'-'*7} {'-'*7} {'-'*9} {'-'*7}")

    for i, r in enumerate(results, 1):
        marker = ' <<< AKTUELL' if r['label'] == 'ALMA(60)' else ''
        if i == 1 and r['label'] != 'ALMA(60)':
            marker = ' <<< BEST'
        print(f"  {i:>2} {r['label']:<18} | "
              f"{r['is_tr']:>5} {r['is_wr']:>5.1f}% {r['is_pf']:>6.2f} {r['is_cagr']:>7.1f}% {r['is_dd']:>6.1f}% | "
              f"{r['oos_tr']:>6} {r['oos_wr']:>6.1f}% {r['oos_pf']:>7.2f} {r['oos_cagr']:>8.1f}% {r['oos_dd']:>6.1f}%{marker}")

    # =========================================================================
    # Best per baseline type
    # =========================================================================
    print(f"\n\n  {'='*100}")
    print(f"  BESTER PRO BASELINE-TYP")
    print(f"  {'='*100}\n")

    ref = [r for r in results if r['label'] == 'ALMA(60)'][0]
    bl_types = ['alma', 'kijun_sen', 'mcginley', 'ema', 'sma', 'kama', 'hma']
    bl_names = ['ALMA', 'Kijun-Sen', 'McGinley', 'EMA', 'SMA', 'KAMA', 'HMA']

    for bl_key, bl_name in zip(bl_types, bl_names):
        subset = [r for r in results if r['bl_key'] == bl_key]
        best = max(subset, key=lambda x: x['oos_cagr'])
        cagr_d = best['oos_cagr'] - ref['oos_cagr']
        print(f"  {bl_name:<15} Bester: {best['label']:<18} "
              f"IS: CAGR={best['is_cagr']:>6.1f}%, DD={best['is_dd']:>5.1f}%  |  "
              f"OOS: CAGR={best['oos_cagr']:>5.1f}%, DD={best['oos_dd']:>5.1f}%  ({cagr_d:>+5.1f}% vs ALMA60)")

    # =========================================================================
    # CAGR/DD Ratio
    # =========================================================================
    print(f"\n\n  {'='*100}")
    print(f"  TOP 10 RISIKO-ADJUSTIERT (OOS CAGR / |OOS DD|)")
    print(f"  {'='*100}\n")

    for r in results:
        r['ratio'] = r['oos_cagr'] / abs(r['oos_dd']) if r['oos_dd'] != 0 else 0

    results_ra = sorted(results, key=lambda x: x['ratio'], reverse=True)

    print(f"  {'#':>2} {'Baseline':<18} | {'OOS CAGR':>9} {'OOS DD':>7} {'Ratio':>7} | {'IS CAGR':>8} {'IS DD':>7}")
    print(f"  -- {'-'*18} | {'-'*9} {'-'*7} {'-'*7} | {'-'*8} {'-'*7}")

    for i, r in enumerate(results_ra[:15], 1):
        marker = ' <<< AKTUELL' if r['label'] == 'ALMA(60)' else ''
        print(f"  {i:>2} {r['label']:<18} | "
              f"{r['oos_cagr']:>8.1f}% {r['oos_dd']:>6.1f}% {r['ratio']:>6.3f} | "
              f"{r['is_cagr']:>7.1f}% {r['is_dd']:>6.1f}%{marker}")


if __name__ == "__main__":
    main()
