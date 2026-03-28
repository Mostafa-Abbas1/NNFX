"""
TOP 20 - EXIT INDIKATOREN + CCI THRESHOLDS
=============================================
Basis: ALMA(60) + CCI(20) + Stochastic(C2) + WAE
SL=1.5, TP=2.0, Risk=2.0%, Full Close, MaxDist=3.0, Top 20 Paare

TEST A: Exit-Indikatoren (Rex, ASH, SSL, HalfTrend) - schliessen Trade frueh
TEST B: CCI Thresholds (>0, >25, >50, >100 statt nur >0)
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
from indicators.exits import EXIT_INDICATORS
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


def backtest_with_exit(prepared, all_dates, date_idx_maps, baseline, c1, volume, c2,
                       trade_start, trade_end, exit_ind=None, cci_threshold=0):
    """Backtest mit optionalem Exit-Indikator und CCI-Threshold."""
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
                # EXIT INDIKATOR CHECK (vor SL/TP)
                if exit_ind is not None:
                    if exit_ind.should_exit(df, idx, trade.direction):
                        # Close at current close price
                        _close_trade(trade, date, close, 'exit_indicator', RISK_PCT)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue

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
                # In PARTIAL with 100% close, just wait for trailing to close
                if trade.direction == Signal.LONG:
                    if low <= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, 'trailing_stop', RISK_PCT, 1.0)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue
                    ns = close - cur_atr * 2.0  # Trail ATR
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

        # --- ENTRY ---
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

            # CCI mit Threshold
            cci_val = df['cci'].iat[idx]
            if cci_val != cci_val:  # NaN check
                continue
            if bs == Signal.LONG and cci_val <= cci_threshold:
                continue
            if bs == Signal.SHORT and cci_val >= -cci_threshold:
                continue

            # C2 Stochastic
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


def run_test(prepared, all_dates, date_idx_maps, baseline, c1, volume, c2,
             label, exit_ind=None, cci_threshold=0):
    is_t, is_eq, is_cap = backtest_with_exit(prepared, all_dates, date_idx_maps,
                                              baseline, c1, volume, c2,
                                              IS_START, IS_END, exit_ind, cci_threshold)
    oos_t, oos_eq, oos_cap = backtest_with_exit(prepared, all_dates, date_idx_maps,
                                                 baseline, c1, volume, c2,
                                                 OOS_START, OOS_END, exit_ind, cci_threshold)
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
    print(f"  {'#':>2} {'Config':<30} | {'IS Tr':>5} {'IS WR':>6} {'IS PF':>6} {'IS CAGR':>8} {'IS DD':>7} | "
          f"{'OOS Tr':>6} {'OOS WR':>7} {'OOS PF':>7} {'OOS CAGR':>9} {'OOS DD':>7}")
    print(f"  -- {'-'*30} | {'-'*5} {'-'*6} {'-'*6} {'-'*8} {'-'*7} | "
          f"{'-'*6} {'-'*7} {'-'*7} {'-'*9} {'-'*7}")
    for i, r in enumerate(results, 1):
        marker = ' <<<' if i == 1 else ''
        print(f"  {i:>2} {r['label']:<30} | "
              f"{r['is_tr']:>5} {r['is_wr']:>5.1f}% {r['is_pf']:>6.2f} {r['is_cagr']:>7.1f}% {r['is_dd']:>6.1f}% | "
              f"{r['oos_tr']:>6} {r['oos_wr']:>6.1f}% {r['oos_pf']:>7.2f} {r['oos_cagr']:>8.1f}% {r['oos_dd']:>6.1f}%{marker}")
    return results[0]


def main():
    print("=" * 130)
    print("  EXIT-INDIKATOREN + CCI THRESHOLDS TEST")
    print("  ALMA(60) + CCI(20) + Stochastic(C2) + WAE | SL=1.5, TP=2.0, Risk=2.0%")
    print("  Top 20 Paare | Full Close | MaxDist=3.0")
    print("=" * 130)

    print("\n  Lade Daten...")
    all_pairs = load_all_pairs('data')

    baseline = BASELINES['alma'](period=60)
    c1 = CONFIRMATIONS['cci'](period=20)
    c2 = CONFIRMATIONS['stochastic'](k_period=14, d_period=3, smooth=3)
    volume = VOLUME_INDICATORS['wae']()

    # Exit indicators
    exit_indicators = {
        'rex': EXIT_INDICATORS['rex'](),
        'ash': EXIT_INDICATORS['ash'](),
        'ssl': EXIT_INDICATORS['ssl'](),
        'halftrend': EXIT_INDICATORS['halftrend'](),
    }

    # Prepare data with all indicators
    prepared = {}
    date_idx_maps = {}
    for pair in TOP_20:
        if pair not in all_pairs:
            continue
        df = all_pairs[pair].copy()
        df['atr'] = calculate_atr(df, config.ATR_PERIOD)
        df = baseline.calculate(df)
        df = c1.calculate(df)
        df = c2.calculate(df)
        df = volume.calculate(df)
        for name, ei in exit_indicators.items():
            df = ei.calculate(df)
        prepared[pair] = df
        date_idx_maps[pair] = {d: i for i, d in enumerate(df.index)}

    all_dates = sorted(set().union(*[set(df.index.tolist()) for df in prepared.values()]))
    print(f"  {len(prepared)} Paare geladen\n")

    # =========================================================================
    # TEST A: EXIT-INDIKATOREN
    # =========================================================================
    print(f"  {'='*100}")
    print(f"  TEST A: EXIT-INDIKATOREN")
    print(f"  Exit-Indikator schliesst Trade VOR SL/TP wenn Signal kippt")
    print(f"  {'='*100}")

    exit_results = []

    # Baseline: kein Exit
    r = run_test(prepared, all_dates, date_idx_maps, baseline, c1, volume, c2,
                 'Kein Exit (Referenz)')
    exit_results.append(r)

    # Test each exit indicator
    for name, ei in exit_indicators.items():
        r = run_test(prepared, all_dates, date_idx_maps, baseline, c1, volume, c2,
                     f'Exit: {name}', exit_ind=ei)
        exit_results.append(r)

    best_exit = print_results("EXIT-INDIKATOREN", exit_results)
    print(f"\n  -> Bester Exit: {best_exit['label']}")

    # =========================================================================
    # TEST B: CCI THRESHOLDS
    # =========================================================================
    print(f"\n\n  {'='*100}")
    print(f"  TEST B: CCI THRESHOLDS")
    print(f"  Aktuell: CCI > 0 = LONG. Teste staerkere Filter.")
    print(f"  {'='*100}")

    cci_results = []
    for thresh in [0, 25, 50, 75, 100, 150]:
        label = f'CCI > {thresh} (< -{thresh})'
        if thresh == 0:
            label = 'CCI > 0 (Referenz)'
        r = run_test(prepared, all_dates, date_idx_maps, baseline, c1, volume, c2,
                     label, cci_threshold=thresh)
        cci_results.append(r)

    best_cci = print_results("CCI THRESHOLDS", cci_results)
    print(f"\n  -> Bester CCI Threshold: {best_cci['label']}")

    # =========================================================================
    # TEST C: KOMBINATION (bester Exit + bester CCI Threshold)
    # =========================================================================
    # Parse best exit
    use_exit = None
    if 'Exit:' in best_exit['label']:
        exit_name = best_exit['label'].split(': ')[1]
        use_exit = exit_indicators[exit_name]

    # Parse best CCI threshold
    best_thresh = 0
    if 'Referenz' not in best_cci['label']:
        parts = best_cci['label'].split('> ')[1].split(' ')[0]
        best_thresh = int(parts)

    if use_exit is not None or best_thresh > 0:
        print(f"\n\n  {'='*100}")
        print(f"  TEST C: KOMBINATION")
        print(f"  {'='*100}")

        combo_results = []

        # Referenz
        r = run_test(prepared, all_dates, date_idx_maps, baseline, c1, volume, c2,
                     'Referenz (CCI>0, kein Exit)')
        combo_results.append(r)

        # Nur bester Exit
        if use_exit is not None:
            r = run_test(prepared, all_dates, date_idx_maps, baseline, c1, volume, c2,
                         f'Nur Exit: {best_exit["label"].split(": ")[1]}',
                         exit_ind=use_exit)
            combo_results.append(r)

        # Nur bester CCI
        if best_thresh > 0:
            r = run_test(prepared, all_dates, date_idx_maps, baseline, c1, volume, c2,
                         f'Nur CCI > {best_thresh}',
                         cci_threshold=best_thresh)
            combo_results.append(r)

        # Kombination
        if use_exit is not None and best_thresh > 0:
            r = run_test(prepared, all_dates, date_idx_maps, baseline, c1, volume, c2,
                         f'Exit + CCI > {best_thresh}',
                         exit_ind=use_exit, cci_threshold=best_thresh)
            combo_results.append(r)

        # Auch andere interessante Kombis
        if best_thresh > 0:
            for ename, ei in exit_indicators.items():
                r = run_test(prepared, all_dates, date_idx_maps, baseline, c1, volume, c2,
                             f'{ename} + CCI>{best_thresh}',
                             exit_ind=ei, cci_threshold=best_thresh)
                combo_results.append(r)

        print_results("KOMBINATION", combo_results)

    # =========================================================================
    # ZUSAMMENFASSUNG
    # =========================================================================
    print(f"\n\n  {'='*130}")
    print(f"  ZUSAMMENFASSUNG")
    print(f"  {'='*130}")

    ref = exit_results[0]  # Referenz (kein Exit, CCI>0)
    print(f"\n  Referenz (CCI>0, kein Exit):")
    print(f"    IS:  CAGR={ref['is_cagr']:.1f}%, DD={ref['is_dd']:.1f}%, WR={ref['is_wr']:.1f}%, PF={ref['is_pf']:.2f}, Tr={ref['is_tr']}")
    print(f"    OOS: CAGR={ref['oos_cagr']:.1f}%, DD={ref['oos_dd']:.1f}%, WR={ref['oos_wr']:.1f}%, PF={ref['oos_pf']:.2f}, Tr={ref['oos_tr']}")

    print(f"\n  Bester Exit: {best_exit['label']}")
    print(f"    IS:  CAGR={best_exit['is_cagr']:.1f}%, DD={best_exit['is_dd']:.1f}%, WR={best_exit['is_wr']:.1f}%, PF={best_exit['is_pf']:.2f}, Tr={best_exit['is_tr']}")
    print(f"    OOS: CAGR={best_exit['oos_cagr']:.1f}%, DD={best_exit['oos_dd']:.1f}%, WR={best_exit['oos_wr']:.1f}%, PF={best_exit['oos_pf']:.2f}, Tr={best_exit['oos_tr']}")

    print(f"\n  Bester CCI Threshold: {best_cci['label']}")
    print(f"    IS:  CAGR={best_cci['is_cagr']:.1f}%, DD={best_cci['is_dd']:.1f}%, WR={best_cci['is_wr']:.1f}%, PF={best_cci['is_pf']:.2f}, Tr={best_cci['is_tr']}")
    print(f"    OOS: CAGR={best_cci['oos_cagr']:.1f}%, DD={best_cci['oos_dd']:.1f}%, WR={best_cci['oos_wr']:.1f}%, PF={best_cci['oos_pf']:.2f}, Tr={best_cci['oos_tr']}")


if __name__ == "__main__":
    main()
