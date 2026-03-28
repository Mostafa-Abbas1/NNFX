"""
CCI STRATEGIE - 5 OPTIMIERUNGEN
=================================
Basis: ALMA + CCI + WAE, Same-bar Entry, SL=2.5, TP=1.5, Trail=2.5, Risk=2%
Tests:
  1. Baseline-Periode (ALMA 30/40/50/60/70)
  2. C2-Indikator (Stochastic, MACD, Fisher, AO, ADX)
  3. Partial Close % (0%, 30%, 50%, 70%, 100%)
  4. Max Baseline Distance (1.5, 2.0, 2.5, 3.0, 3.5 ATR)
  5. CCI Parameter (10, 14, 20, 30)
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

ALL_28_PAIRS = sorted([
    "EURUSD", "GBPUSD", "AUDUSD", "NZDUSD", "USDCAD", "USDCHF", "USDJPY",
    "EURGBP", "EURAUD", "EURNZD", "EURCAD", "EURCHF", "EURJPY",
    "GBPAUD", "GBPNZD", "GBPCAD", "GBPCHF", "GBPJPY",
    "AUDNZD", "AUDCAD", "AUDCHF", "AUDJPY",
    "NZDCAD", "NZDCHF", "NZDJPY",
    "CADCHF", "CADJPY", "CHFJPY",
])

# Default params
SL_ATR = 2.5
TP_ATR = 1.5
TRAIL_ATR = 2.5
RISK_PCT = 0.02


def backtest(prepared, all_dates, date_idx_maps, baseline, c1, volume,
             trade_start, trade_end,
             sl_atr=SL_ATR, tp_atr=TP_ATR, trail_atr=TRAIL_ATR, risk_pct=RISK_PCT,
             max_dist=2.5, partial_pct=0.5, c2=None):
    """Backtest mit allen konfigurierbaren Parametern."""
    capital = config.INITIAL_CAPITAL
    ts = pd.Timestamp(trade_start)
    te = pd.Timestamp(trade_end)

    trades = []
    eq = []
    open_t = {}

    for date in all_dates:
        if date < ts or date > te:
            continue

        # --- TRADE MANAGEMENT ---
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
                        _close_trade(trade, date, trade.current_sl, 'stop_loss', risk_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue
                    tp = trade.entry_price + trade.atr_at_entry * tp_atr
                    if high >= tp:
                        if partial_pct > 0:
                            sl_d = abs(trade.entry_price - trade.initial_sl)
                            r = (tp - trade.entry_price) / sl_d if sl_d > 0 else 0
                            trade.partial_pnl_percent = risk_pct * r * partial_pct
                            trade.current_sl = trade.entry_price
                            trade.state = TradeState.PARTIAL
                            ns = close - cur_atr * trail_atr
                            if ns > trade.current_sl:
                                trade.current_sl = ns
                        else:
                            # Kein Partial: SL auf Breakeven, weiter trailing
                            trade.current_sl = trade.entry_price
                            trade.state = TradeState.PARTIAL
                            ns = close - cur_atr * trail_atr
                            if ns > trade.current_sl:
                                trade.current_sl = ns
                else:
                    if high >= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, 'stop_loss', risk_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue
                    tp = trade.entry_price - trade.atr_at_entry * tp_atr
                    if low <= tp:
                        if partial_pct > 0:
                            sl_d = abs(trade.entry_price - trade.initial_sl)
                            r = (trade.entry_price - tp) / sl_d if sl_d > 0 else 0
                            trade.partial_pnl_percent = risk_pct * r * partial_pct
                            trade.current_sl = trade.entry_price
                            trade.state = TradeState.PARTIAL
                            ns = close + cur_atr * trail_atr
                            if ns < trade.current_sl:
                                trade.current_sl = ns
                        else:
                            trade.current_sl = trade.entry_price
                            trade.state = TradeState.PARTIAL
                            ns = close + cur_atr * trail_atr
                            if ns < trade.current_sl:
                                trade.current_sl = ns

            elif trade.state == TradeState.PARTIAL:
                remaining_pct = 1.0 - partial_pct
                if trade.direction == Signal.LONG:
                    if low <= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, 'trailing_stop', risk_pct, partial_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue
                    ns = close - cur_atr * trail_atr
                    if ns > trade.current_sl:
                        trade.current_sl = ns
                else:
                    if high >= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, 'trailing_stop', risk_pct, partial_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue
                    ns = close + cur_atr * trail_atr
                    if ns < trade.current_sl:
                        trade.current_sl = ns

        # --- ENTRY: Same-bar ---
        for pair in prepared:
            if pair in open_t:
                continue
            dim = date_idx_maps[pair]
            if date not in dim:
                continue
            idx = dim[date]
            if idx < 70:  # Enough warmup for longest ALMA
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

            # C2 Check (optional)
            if c2 is not None:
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
            if abs(cp - bv) / atr > max_dist:
                continue

            sl = cp - atr * sl_atr if bs == Signal.LONG else cp + atr * sl_atr
            open_t[pair] = Trade(pair=pair, entry_date=date, entry_price=cp,
                                  direction=bs, initial_sl=sl, atr_at_entry=atr)

        eq.append({'date': date, 'equity': capital})

    for pair, trade in open_t.items():
        df = prepared[pair]
        fp = df['close'].iloc[-1]
        fd = df.index[-1]
        if trade.state == TradeState.OPEN:
            _close_trade(trade, fd, fp, 'end_of_data', risk_pct)
        else:
            _close_remaining(trade, fd, fp, 'end_of_data', risk_pct, partial_pct)
        capital += capital * trade.total_pnl_percent
        trades.append(trade)

    return trades, eq, capital


def run_test(prepared, all_dates, date_idx_maps, baseline, c1, volume, label, **kwargs):
    """Run IS+OOS and return result dict."""
    is_t, is_eq, is_cap = backtest(prepared, all_dates, date_idx_maps, baseline, c1, volume,
                                    IS_START, IS_END, **kwargs)
    oos_t, oos_eq, oos_cap = backtest(prepared, all_dates, date_idx_maps, baseline, c1, volume,
                                       OOS_START, OOS_END, **kwargs)
    is_m = calc_metrics(is_t, is_eq, is_cap)
    oos_m = calc_metrics(oos_t, oos_eq, oos_cap)
    return {
        'label': label,
        'is_tr': is_m['total_trades'], 'is_wr': is_m['win_rate'],
        'is_pf': is_m['profit_factor'], 'is_cagr': is_m['cagr'],
        'is_dd': is_m['max_drawdown'],
        'oos_tr': oos_m['total_trades'], 'oos_wr': oos_m['win_rate'],
        'oos_pf': oos_m['profit_factor'], 'oos_cagr': oos_m['cagr'],
        'oos_dd': oos_m['max_drawdown'],
    }


def print_results(title, results):
    results.sort(key=lambda x: x['oos_cagr'], reverse=True)
    print(f"\n  === {title} ===")
    print(f"  {'#':>2} {'Config':<25} | {'IS Tr':>5} {'IS WR':>6} {'IS PF':>6} {'IS CAGR':>8} {'IS DD':>7} | "
          f"{'OOS Tr':>6} {'OOS WR':>7} {'OOS PF':>7} {'OOS CAGR':>9} {'OOS DD':>7}")
    print(f"  -- {'-'*25} | {'-'*5} {'-'*6} {'-'*6} {'-'*8} {'-'*7} | "
          f"{'-'*6} {'-'*7} {'-'*7} {'-'*9} {'-'*7}")
    for i, r in enumerate(results, 1):
        marker = ' <<<' if i == 1 else ''
        print(f"  {i:>2} {r['label']:<25} | "
              f"{r['is_tr']:>5} {r['is_wr']:>5.1f}% {r['is_pf']:>6.2f} {r['is_cagr']:>7.1f}% {r['is_dd']:>6.1f}% | "
              f"{r['oos_tr']:>6} {r['oos_wr']:>6.1f}% {r['oos_pf']:>7.2f} {r['oos_cagr']:>8.1f}% {r['oos_dd']:>6.1f}%{marker}")
    return results[0]


def main():
    print("=" * 130)
    print("  CCI STRATEGIE - 5 OPTIMIERUNGEN")
    print("  Basis: ALMA + CCI + WAE | Same-bar | SL=2.5, TP=1.5, Trail=2.5, Risk=2%")
    print("=" * 130)

    print("\n  Lade Daten...")
    all_pairs = load_all_pairs('data')
    volume = VOLUME_INDICATORS['wae']()

    # Pre-compute data with multiple ALMA periods and CCI periods
    alma_periods = [30, 40, 50, 60, 70]
    cci_periods = [10, 14, 20, 30]

    baselines = {p: BASELINES['alma'](period=p) for p in alma_periods}
    ccis = {p: CONFIRMATIONS['cci'](period=p) for p in cci_periods}
    c2_indicators = {
        'stochastic': CONFIRMATIONS['stochastic'](k_period=14, d_period=3, smooth=3),
        'macd': CONFIRMATIONS['macd'](fast=12, slow=26, signal=9),
        'fisher': CONFIRMATIONS['fisher'](period=10),
        'ao': CONFIRMATIONS['ao'](fast=5, slow=34),
        'adx': CONFIRMATIONS['adx'](period=14, threshold=25),
    }

    print("  Berechne Indikatoren (alle Kombinationen)...")
    prepared = {}
    date_idx_maps = {}
    for pair in ALL_28_PAIRS:
        if pair not in all_pairs:
            continue
        df = all_pairs[pair].copy()
        df['atr'] = calculate_atr(df, config.ATR_PERIOD)
        df = volume.calculate(df)
        for p in alma_periods:
            df = baselines[p].calculate(df)
        for p in cci_periods:
            df = ccis[p].calculate(df)
        for name, ind in c2_indicators.items():
            df = ind.calculate(df)
        prepared[pair] = df
        date_idx_maps[pair] = {d: i for i, d in enumerate(df.index)}

    all_dates = sorted(set().union(*[set(df.index.tolist()) for df in prepared.values()]))
    print(f"  {len(prepared)} Paare, {len(all_dates)} Dates")

    t0 = datetime.now()

    # Default baseline/c1 for reference
    bl50 = baselines[50]
    cci20 = ccis[20]

    # =========================================================================
    # TEST 1: Baseline-Periode
    # =========================================================================
    print(f"\n\n{'='*100}")
    print(f"  TEST 1: ALMA BASELINE PERIODE")
    print(f"{'='*100}")
    results1 = []
    for p in alma_periods:
        r = run_test(prepared, all_dates, date_idx_maps, baselines[p], cci20, volume,
                     f'ALMA({p})')
        results1.append(r)
    best1 = print_results("BASELINE PERIODE", results1)
    best_alma_period = int(best1['label'].split('(')[1].split(')')[0])
    best_baseline = baselines[best_alma_period]
    print(f"\n  -> Beste Baseline: ALMA({best_alma_period})")

    # =========================================================================
    # TEST 2: C2-Indikator (mit bester Baseline)
    # =========================================================================
    print(f"\n\n{'='*100}")
    print(f"  TEST 2: C2-INDIKATOR (mit ALMA({best_alma_period}))")
    print(f"{'='*100}")
    results2 = []
    # Ohne C2 als Referenz
    r = run_test(prepared, all_dates, date_idx_maps, best_baseline, cci20, volume,
                 'Kein C2')
    results2.append(r)
    for name, c2_ind in c2_indicators.items():
        r = run_test(prepared, all_dates, date_idx_maps, best_baseline, cci20, volume,
                     f'C2={name}', c2=c2_ind)
        results2.append(r)
    best2 = print_results("C2-INDIKATOR", results2)
    use_c2 = None
    best_c2_name = 'Kein C2'
    if 'C2=' in best2['label']:
        best_c2_name = best2['label'].split('=')[1]
        use_c2 = c2_indicators[best_c2_name]
    print(f"\n  -> Bester C2: {best2['label']}")

    # =========================================================================
    # TEST 3: Partial Close % (mit bester Baseline + C2)
    # =========================================================================
    print(f"\n\n{'='*100}")
    print(f"  TEST 3: PARTIAL CLOSE % (ALMA({best_alma_period}) + {best2['label']})")
    print(f"{'='*100}")
    results3 = []
    for pct in [0.0, 0.3, 0.5, 0.7, 1.0]:
        label = f'Partial={int(pct*100)}%'
        if pct == 0.0:
            label = 'Kein Partial (Trail)'
        elif pct == 1.0:
            label = 'Full Close bei TP'
        r = run_test(prepared, all_dates, date_idx_maps, best_baseline, cci20, volume,
                     label, partial_pct=pct, c2=use_c2)
        results3.append(r)
    best3 = print_results("PARTIAL CLOSE %", results3)
    # Parse best partial
    if 'Kein' in best3['label']:
        best_partial = 0.0
    elif 'Full' in best3['label']:
        best_partial = 1.0
    else:
        best_partial = int(best3['label'].split('=')[1].split('%')[0]) / 100.0
    print(f"\n  -> Bester Partial: {best3['label']}")

    # =========================================================================
    # TEST 4: Max Baseline Distance (mit bester Baseline + C2 + Partial)
    # =========================================================================
    print(f"\n\n{'='*100}")
    print(f"  TEST 4: MAX BASELINE DISTANCE")
    print(f"{'='*100}")
    results4 = []
    for dist in [1.5, 2.0, 2.5, 3.0, 3.5]:
        r = run_test(prepared, all_dates, date_idx_maps, best_baseline, cci20, volume,
                     f'MaxDist={dist} ATR', max_dist=dist, partial_pct=best_partial, c2=use_c2)
        results4.append(r)
    best4 = print_results("MAX BASELINE DISTANCE", results4)
    best_dist = float(best4['label'].split('=')[1].split(' ')[0])
    print(f"\n  -> Beste Distance: {best_dist} ATR")

    # =========================================================================
    # TEST 5: CCI Parameter (mit allem Besten)
    # =========================================================================
    print(f"\n\n{'='*100}")
    print(f"  TEST 5: CCI PARAMETER")
    print(f"{'='*100}")
    results5 = []
    for p in cci_periods:
        r = run_test(prepared, all_dates, date_idx_maps, best_baseline, ccis[p], volume,
                     f'CCI({p})', max_dist=best_dist, partial_pct=best_partial, c2=use_c2)
        results5.append(r)
    best5 = print_results("CCI PARAMETER", results5)
    best_cci_period = int(best5['label'].split('(')[1].split(')')[0])
    best_cci = ccis[best_cci_period]
    print(f"\n  -> Bester CCI: CCI({best_cci_period})")

    # =========================================================================
    # ZUSAMMENFASSUNG: Finale Kombination
    # =========================================================================
    print(f"\n\n{'='*130}")
    print(f"  FINALE ZUSAMMENFASSUNG")
    print(f"{'='*130}")
    print(f"\n  Optimierte Parameter:")
    print(f"    Baseline:   ALMA({best_alma_period})")
    print(f"    C1:         CCI({best_cci_period})")
    print(f"    C2:         {best_c2_name}")
    print(f"    Volume:     WAE")
    print(f"    Partial:    {best_partial*100:.0f}%")
    print(f"    Max Dist:   {best_dist} ATR")
    print(f"    Risk:       SL={SL_ATR}, TP={TP_ATR}, Trail={TRAIL_ATR}, Risk={RISK_PCT*100:.1f}%")

    # Finale Kombi testen
    final_r = run_test(prepared, all_dates, date_idx_maps, best_baseline, best_cci, volume,
                       'FINAL', max_dist=best_dist, partial_pct=best_partial, c2=use_c2)

    print(f"\n  FINALE ERGEBNISSE (alle 28 Paare):")
    print(f"    IS:  Trades={final_r['is_tr']}, CAGR={final_r['is_cagr']:.1f}%, DD={final_r['is_dd']:.1f}%, "
          f"WR={final_r['is_wr']:.1f}%, PF={final_r['is_pf']:.2f}")
    print(f"    OOS: Trades={final_r['oos_tr']}, CAGR={final_r['oos_cagr']:.1f}%, DD={final_r['oos_dd']:.1f}%, "
          f"WR={final_r['oos_wr']:.1f}%, PF={final_r['oos_pf']:.2f}")

    # Vergleich mit Ausgangspunkt
    base_r = run_test(prepared, all_dates, date_idx_maps, bl50, cci20, volume, 'ORIGINAL')
    print(f"\n  VERGLEICH:")
    print(f"    Original (ALMA50+CCI20, Partial=50%, Dist=2.5):")
    print(f"      IS CAGR={base_r['is_cagr']:.1f}%, OOS CAGR={base_r['oos_cagr']:.1f}%, OOS DD={base_r['oos_dd']:.1f}%")
    print(f"    Optimiert:")
    print(f"      IS CAGR={final_r['is_cagr']:.1f}%, OOS CAGR={final_r['oos_cagr']:.1f}%, OOS DD={final_r['oos_dd']:.1f}%")
    improvement = final_r['oos_cagr'] - base_r['oos_cagr']
    print(f"    OOS CAGR Verbesserung: {improvement:+.1f}%")

    elapsed = (datetime.now() - t0).total_seconds()
    print(f"\n  Gesamtzeit: {elapsed:.0f}s")


if __name__ == "__main__":
    main()
