"""
TOP 20 - STOCHASTIC C2 PARAMETER OPTIMIERUNG
===============================================
Basis: ALMA(60) + CCI(20) + Stochastic(C2) + WAE
SL=1.5, TP=2.0, Risk=2.0%, Full Close, MaxDist=3.0, Top 20 Paare

Teste verschiedene Stochastic-Parameter fuer C2:
- K Period: 5, 8, 10, 14, 21, 30
- D Period: 3, 5, 7
- Smooth: 3, 5
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np
from datetime import datetime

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
RISK_PCT = 0.02
MAX_DIST = 3.0


def backtest(prepared, all_dates, date_idx_maps, baseline, c1, volume, c2,
             trade_start, trade_end):
    capital = config.INITIAL_CAPITAL
    ts = pd.Timestamp(trade_start)
    te = pd.Timestamp(trade_end)
    trades = []
    eq = []
    open_t = {}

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
                        _close_trade(trade, date, trade.current_sl, 'stop_loss', RISK_PCT)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue
                    tp = trade.entry_price + trade.atr_at_entry * TP_ATR
                    if high >= tp:
                        sl_d = abs(trade.entry_price - trade.initial_sl)
                        r = (tp - trade.entry_price) / sl_d if sl_d > 0 else 0
                        trade.partial_pnl_percent = RISK_PCT * r * 1.0
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL
                else:
                    if high >= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, 'stop_loss', RISK_PCT)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue
                    tp = trade.entry_price - trade.atr_at_entry * TP_ATR
                    if low <= tp:
                        sl_d = abs(trade.entry_price - trade.initial_sl)
                        r = (trade.entry_price - tp) / sl_d if sl_d > 0 else 0
                        trade.partial_pnl_percent = RISK_PCT * r * 1.0
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL

            elif trade.state == TradeState.PARTIAL:
                if trade.direction == Signal.LONG:
                    if low <= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, 'trailing_stop', RISK_PCT, 1.0)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue
                    ns = close - cur_atr * 2.0
                    if ns > trade.current_sl:
                        trade.current_sl = ns
                else:
                    if high >= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, 'trailing_stop', RISK_PCT, 1.0)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue
                    ns = close + cur_atr * 2.0
                    if ns < trade.current_sl:
                        trade.current_sl = ns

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
            if bs == Signal.NEUTRAL:
                continue
            c1_sig = c1.get_signal(df, idx)
            if c1_sig != bs:
                continue
            c2_sig = c2.get_signal(df, idx)
            if c2_sig != bs:
                continue
            if not volume.has_volume(df, idx):
                continue
            cp = df['close'].iat[idx]
            atr = df['atr'].iat[idx]
            if atr != atr or atr <= 0:
                continue
            bv = baseline.get_baseline_value(df, idx)
            if bv != bv:
                continue
            if abs(cp - bv) / atr > MAX_DIST:
                continue
            sl = cp - atr * SL_ATR if bs == Signal.LONG else cp + atr * SL_ATR
            open_t[pair] = Trade(pair=pair, entry_date=date, entry_price=cp,
                                  direction=bs, initial_sl=sl, atr_at_entry=atr)

        eq.append({'date': date, 'equity': capital})

    for pair, trade in open_t.items():
        df = prepared[pair]
        fp = df['close'].iloc[-1]
        fd = df.index[-1]
        if trade.state == TradeState.OPEN:
            _close_trade(trade, fd, fp, 'end_of_data', RISK_PCT)
        else:
            _close_remaining(trade, fd, fp, 'end_of_data', RISK_PCT, 1.0)
        capital += capital * trade.total_pnl_percent
        trades.append(trade)

    return trades, eq, capital


def main():
    print("=" * 130)
    print("  STOCHASTIC C2 PARAMETER OPTIMIERUNG")
    print("  ALMA(60) + CCI(20) + Stochastic(K,D,Smooth) + WAE | SL=1.5, TP=2.0, Risk=2.0%")
    print("  Top 20 Paare | Full Close | MaxDist=3.0")
    print("=" * 130)

    print("\n  Lade Daten...")
    all_pairs = load_all_pairs('data')

    baseline = BASELINES['alma'](period=60)
    c1 = CONFIRMATIONS['cci'](period=20)
    volume = VOLUME_INDICATORS['wae']()

    # Generate all Stochastic parameter combinations
    k_periods = [5, 8, 10, 14, 21, 30]
    d_periods = [3, 5, 7]
    smooths = [3, 5]

    combos = []
    for k in k_periods:
        for d in d_periods:
            for s in smooths:
                combos.append((k, d, s))

    print(f"  {len(combos)} Stochastic-Kombinationen zu testen\n")

    # Prepare base data (without stochastic - computed per combo)
    base_prepared = {}
    date_idx_maps = {}
    for pair in TOP_20:
        if pair not in all_pairs:
            continue
        df = all_pairs[pair].copy()
        df['atr'] = calculate_atr(df, config.ATR_PERIOD)
        df = baseline.calculate(df)
        df = c1.calculate(df)
        df = volume.calculate(df)
        base_prepared[pair] = df
        date_idx_maps[pair] = {d: i for i, d in enumerate(df.index)}

    all_dates = sorted(set().union(*[set(df.index.tolist()) for df in base_prepared.values()]))
    print(f"  {len(base_prepared)} Paare geladen")

    # =========================================================================
    # TEST: Alle Stochastic Kombinationen (jede auf eigenem DataFrame)
    # =========================================================================
    print(f"\n  Teste {len(combos)} Kombinationen...\n")

    results = []
    for k, d, s in combos:
        c2 = CONFIRMATIONS['stochastic'](k_period=k, d_period=d, smooth=s)
        label = f"Stoch({k},{d},{s})"

        # Eigene Kopie fuer jede Stochastic-Variante
        prepared = {}
        for pair, df_base in base_prepared.items():
            df = df_base.copy()
            df = c2.calculate(df)
            prepared[pair] = df

        is_t, is_eq, is_cap = backtest(prepared, all_dates, date_idx_maps,
                                        baseline, c1, volume, c2,
                                        IS_START, IS_END)
        oos_t, oos_eq, oos_cap = backtest(prepared, all_dates, date_idx_maps,
                                           baseline, c1, volume, c2,
                                           OOS_START, OOS_END)
        is_m = calc_metrics(is_t, is_eq, is_cap)
        oos_m = calc_metrics(oos_t, oos_eq, oos_cap)

        results.append({
            'label': label, 'k': k, 'd': d, 's': s,
            'is_tr': is_m['total_trades'], 'is_wr': is_m['win_rate'],
            'is_pf': is_m['profit_factor'], 'is_cagr': is_m['cagr'],
            'is_dd': is_m['max_drawdown'],
            'oos_tr': oos_m['total_trades'], 'oos_wr': oos_m['win_rate'],
            'oos_pf': oos_m['profit_factor'], 'oos_cagr': oos_m['cagr'],
            'oos_dd': oos_m['max_drawdown'],
        })

    # Sort by OOS CAGR
    results.sort(key=lambda x: x['oos_cagr'], reverse=True)

    print(f"  Alle {len(results)} Ergebnisse (sortiert nach OOS CAGR):\n")
    print(f"  {'#':>2} {'Config':<20} | {'IS Tr':>5} {'IS WR':>6} {'IS PF':>6} {'IS CAGR':>8} {'IS DD':>7} | "
          f"{'OOS Tr':>6} {'OOS WR':>7} {'OOS PF':>7} {'OOS CAGR':>9} {'OOS DD':>7}")
    print(f"  -- {'-'*20} | {'-'*5} {'-'*6} {'-'*6} {'-'*8} {'-'*7} | "
          f"{'-'*6} {'-'*7} {'-'*7} {'-'*9} {'-'*7}")

    for i, r in enumerate(results, 1):
        is_ref = (r['k'] == 14 and r['d'] == 3 and r['s'] == 3)
        marker = ' <<< AKTUELL' if is_ref else ''
        if i == 1 and not is_ref:
            marker = ' <<< BEST'
        print(f"  {i:>2} {r['label']:<20} | "
              f"{r['is_tr']:>5} {r['is_wr']:>5.1f}% {r['is_pf']:>6.2f} {r['is_cagr']:>7.1f}% {r['is_dd']:>6.1f}% | "
              f"{r['oos_tr']:>6} {r['oos_wr']:>6.1f}% {r['oos_pf']:>7.2f} {r['oos_cagr']:>8.1f}% {r['oos_dd']:>6.1f}%{marker}")

    # Find reference
    ref = [r for r in results if r['k'] == 14 and r['d'] == 3 and r['s'] == 3][0]
    best = results[0]

    print(f"\n\n  {'='*100}")
    print(f"  VERGLEICH")
    print(f"  {'='*100}")
    print(f"\n  Aktuell: {ref['label']}")
    print(f"    IS:  CAGR={ref['is_cagr']:.1f}%, DD={ref['is_dd']:.1f}%, WR={ref['is_wr']:.1f}%, PF={ref['is_pf']:.2f}, Tr={ref['is_tr']}")
    print(f"    OOS: CAGR={ref['oos_cagr']:.1f}%, DD={ref['oos_dd']:.1f}%, WR={ref['oos_wr']:.1f}%, PF={ref['oos_pf']:.2f}, Tr={ref['oos_tr']}")

    print(f"\n  Bester: {best['label']}")
    print(f"    IS:  CAGR={best['is_cagr']:.1f}%, DD={best['is_dd']:.1f}%, WR={best['is_wr']:.1f}%, PF={best['is_pf']:.2f}, Tr={best['is_tr']}")
    print(f"    OOS: CAGR={best['oos_cagr']:.1f}%, DD={best['oos_dd']:.1f}%, WR={best['oos_wr']:.1f}%, PF={best['oos_pf']:.2f}, Tr={best['oos_tr']}")

    diff = best['oos_cagr'] - ref['oos_cagr']
    print(f"\n  OOS CAGR Differenz: {diff:+.1f}%")

    # Analyse: welche K-Perioden performen am besten?
    print(f"\n\n  === ANALYSE: Durchschnitt nach K-Periode ===\n")
    for k in k_periods:
        subset = [r for r in results if r['k'] == k]
        avg_oos = np.mean([r['oos_cagr'] for r in subset])
        avg_is = np.mean([r['is_cagr'] for r in subset])
        best_sub = max(subset, key=lambda x: x['oos_cagr'])
        print(f"  K={k:>2}: Avg IS={avg_is:>5.1f}%, Avg OOS={avg_oos:>5.1f}%, Best={best_sub['label']} OOS={best_sub['oos_cagr']:.1f}%")


if __name__ == "__main__":
    main()
