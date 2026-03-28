"""
GROSSER VERGLEICHSTEST: Entry-Logik × C1-Indikator × Paar-Eliminierung
========================================================================
1. Same-bar vs Pending Signal Entry
2. 7 verschiedene C1-Indikatoren
3. Paar-Eliminierung mit bester Kombi

Alle Tests mit besten Risk-Params: SL=2.5 ATR, TP=1.5 ATR, Trail=2.5 ATR, Risk=1.5%
Warmup-Fix: Indikatoren auf ALLEN Daten berechnet.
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

# Beste Risk-Parameter aus Grid
SL_ATR = 2.5
TP_ATR = 1.5
TRAIL_ATR = 2.5
RISK_PCT = 0.015
MAX_DIST = 2.5


def backtest_portfolio(prepared, all_dates, date_idx_maps, baseline, c1, volume,
                       trade_start, trade_end, entry_mode='same_bar'):
    """Backtest mit konfigurierbarer Entry-Logik.

    entry_mode:
      'same_bar' - Alle Bedingungen am ALMA Cross Tag
      'pending'  - ALMA Cross setzt Richtung, warte auf C1+Volume Bestaetigung
    """
    partial_pct = 0.5
    capital = config.INITIAL_CAPITAL
    ts = pd.Timestamp(trade_start)
    te = pd.Timestamp(trade_end)

    trades = []
    eq = []
    open_t = {}
    pending = {}  # pair -> direction (nur fuer pending mode)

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
                        _close_trade(trade, date, trade.current_sl, 'stop_loss', RISK_PCT)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue
                    tp = trade.entry_price + trade.atr_at_entry * TP_ATR
                    if high >= tp:
                        sl_d = abs(trade.entry_price - trade.initial_sl)
                        r = (tp - trade.entry_price) / sl_d if sl_d > 0 else 0
                        trade.partial_pnl_percent = RISK_PCT * r * partial_pct
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL
                        ns = close - cur_atr * TRAIL_ATR
                        if ns > trade.current_sl:
                            trade.current_sl = ns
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
                        trade.partial_pnl_percent = RISK_PCT * r * partial_pct
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL
                        ns = close + cur_atr * TRAIL_ATR
                        if ns < trade.current_sl:
                            trade.current_sl = ns

            elif trade.state == TradeState.PARTIAL:
                if trade.direction == Signal.LONG:
                    if low <= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, 'trailing_stop', RISK_PCT, partial_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue
                    ns = close - cur_atr * TRAIL_ATR
                    if ns > trade.current_sl:
                        trade.current_sl = ns
                else:
                    if high >= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, 'trailing_stop', RISK_PCT, partial_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue
                    ns = close + cur_atr * TRAIL_ATR
                    if ns < trade.current_sl:
                        trade.current_sl = ns

        # --- ENTRY ---
        for pair in prepared:
            if pair in open_t:
                pending.pop(pair, None)
                continue
            dim = date_idx_maps[pair]
            if date not in dim:
                continue
            idx = dim[date]
            if idx < 50:
                continue
            df = prepared[pair]

            if date.dayofweek == 4:
                continue

            if entry_mode == 'same_bar':
                # SAME-BAR: Alle Bedingungen am ALMA Cross Tag
                bs = baseline.get_signal(df, idx)
                if bs == Signal.NEUTRAL:
                    continue
                # C1 muss gleiche Richtung
                c1_sig = c1.get_signal(df, idx)
                if c1_sig != bs:
                    continue
                # WAE Volume
                if not volume.has_volume(df, idx):
                    continue
                d = bs

            elif entry_mode == 'pending':
                # PENDING: ALMA Cross setzt Richtung, warte auf C1+WAE
                bs = baseline.get_signal(df, idx)
                if bs != Signal.NEUTRAL:
                    pending[pair] = bs
                if pair not in pending:
                    continue
                d = pending[pair]
                # Preis muss auf richtiger Seite sein
                if baseline.get_trend(df, idx) != d:
                    del pending[pair]
                    continue
                # C1 Bestaetigung
                c1_sig = c1.get_signal(df, idx)
                if c1_sig != d:
                    continue
                # WAE Volume
                if not volume.has_volume(df, idx):
                    continue
                # Bestaetigt -> pending loeschen
                del pending[pair]

            # Baseline Distance
            cp = df['close'].iat[idx]
            atr = df['atr'].iat[idx]
            if atr != atr or atr <= 0:
                continue
            bv = baseline.get_baseline_value(df, idx)
            if bv != bv:
                continue
            if abs(cp - bv) / atr > MAX_DIST:
                continue

            # ENTRY
            sl = cp - atr * SL_ATR if d == Signal.LONG else cp + atr * SL_ATR
            open_t[pair] = Trade(pair=pair, entry_date=date, entry_price=cp,
                                  direction=d, initial_sl=sl, atr_at_entry=atr)

        eq.append({'date': date, 'equity': capital})

    # Close remaining
    for pair, trade in open_t.items():
        df = prepared[pair]
        fp = df['close'].iloc[-1]
        fd = df.index[-1]
        if trade.state == TradeState.OPEN:
            _close_trade(trade, fd, fp, 'end_of_data', RISK_PCT)
        else:
            _close_remaining(trade, fd, fp, 'end_of_data', RISK_PCT, partial_pct)
        capital += capital * trade.total_pnl_percent
        trades.append(trade)

    return trades, eq, capital


def backtest_single_pair(pair, prepared, all_dates, date_idx_maps, baseline, c1, volume,
                         trade_start, trade_end, entry_mode='same_bar'):
    """Backtest fuer ein einzelnes Paar."""
    pair_prep = {pair: prepared[pair]}
    pair_dim = {pair: date_idx_maps[pair]}
    return backtest_portfolio(pair_prep, all_dates, pair_dim, baseline, c1, volume,
                              trade_start, trade_end, entry_mode)


def main():
    print("=" * 130)
    print("  GROSSER VERGLEICHSTEST: Entry-Logik x C1-Indikator x Paar-Eliminierung")
    print("  Risk: SL=2.5 ATR, TP=1.5 ATR, Trail=2.5 ATR, Risk=1.5% | Warmup-Fix")
    print("=" * 130)

    # Daten laden
    print("\n  Lade Daten...")
    all_pairs = load_all_pairs('data')

    baseline = BASELINES['alma'](period=50)
    volume = VOLUME_INDICATORS['wae']()

    # Alle C1-Indikatoren vorbereiten
    c1_configs = {
        'stochastic': CONFIRMATIONS['stochastic'](k_period=14, d_period=3, smooth=3),
        'cci':        CONFIRMATIONS['cci'](period=20),
        'macd':       CONFIRMATIONS['macd'](fast=12, slow=26, signal=9),
        'adx':        CONFIRMATIONS['adx'](period=14, threshold=25),
        'ao':         CONFIRMATIONS['ao'](fast=5, slow=34),
        'fisher':     CONFIRMATIONS['fisher'](period=10),
        'rsi':        CONFIRMATIONS['rsi'](period=14),
    }

    # Daten vorbereiten - alle Indikatoren auf ALLEN Daten berechnen
    print("  Berechne Indikatoren...")
    prepared = {}
    date_idx_maps = {}

    for pair in ALL_28_PAIRS:
        if pair not in all_pairs:
            continue
        df = all_pairs[pair].copy()
        df['atr'] = calculate_atr(df, config.ATR_PERIOD)
        df = baseline.calculate(df)
        df = volume.calculate(df)
        # Alle C1-Indikatoren berechnen
        for c1_name, c1_ind in c1_configs.items():
            df = c1_ind.calculate(df)
        prepared[pair] = df
        date_idx_maps[pair] = {d: i for i, d in enumerate(df.index)}

    all_dates = sorted(set().union(*[set(df.index.tolist()) for df in prepared.values()]))
    print(f"  {len(prepared)} Paare, {len(all_dates)} Dates")

    # =========================================================================
    # TEIL 1: Entry-Logik x C1-Indikator Grid
    # =========================================================================
    entry_modes = ['same_bar', 'pending']
    c1_names = list(c1_configs.keys())

    total = len(entry_modes) * len(c1_names)
    print(f"\n\n  === TEIL 1: ENTRY x C1 GRID ({total} Kombinationen) ===")
    print(f"\n  {'Entry':<10} {'C1':<12} | {'IS Tr':>5} {'IS WR':>6} {'IS PF':>6} {'IS CAGR':>8} {'IS DD':>7} | "
          f"{'OOS Tr':>6} {'OOS WR':>7} {'OOS PF':>7} {'OOS CAGR':>9} {'OOS DD':>7}")
    print(f"  {'-'*10} {'-'*12} | {'-'*5} {'-'*6} {'-'*6} {'-'*8} {'-'*7} | "
          f"{'-'*6} {'-'*7} {'-'*7} {'-'*9} {'-'*7}")

    grid_results = []
    t0 = datetime.now()

    for entry_mode in entry_modes:
        for c1_name in c1_names:
            c1_ind = c1_configs[c1_name]

            is_t, is_eq, is_cap = backtest_portfolio(
                prepared, all_dates, date_idx_maps, baseline, c1_ind, volume,
                IS_START, IS_END, entry_mode)
            oos_t, oos_eq, oos_cap = backtest_portfolio(
                prepared, all_dates, date_idx_maps, baseline, c1_ind, volume,
                OOS_START, OOS_END, entry_mode)

            is_m = calc_metrics(is_t, is_eq, is_cap)
            oos_m = calc_metrics(oos_t, oos_eq, oos_cap)

            r = {
                'entry': entry_mode, 'c1': c1_name,
                'is_tr': is_m['total_trades'], 'is_wr': is_m['win_rate'],
                'is_pf': is_m['profit_factor'], 'is_cagr': is_m['cagr'],
                'is_dd': is_m['max_drawdown'],
                'oos_tr': oos_m['total_trades'], 'oos_wr': oos_m['win_rate'],
                'oos_pf': oos_m['profit_factor'], 'oos_cagr': oos_m['cagr'],
                'oos_dd': oos_m['max_drawdown'],
            }
            grid_results.append(r)

            entry_label = 'Same-bar' if entry_mode == 'same_bar' else 'Pending'
            print(f"  {entry_label:<10} {c1_name:<12} | "
                  f"{r['is_tr']:>5} {r['is_wr']:>5.1f}% {r['is_pf']:>6.2f} {r['is_cagr']:>7.1f}% {r['is_dd']:>6.1f}% | "
                  f"{r['oos_tr']:>6} {r['oos_wr']:>6.1f}% {r['oos_pf']:>7.2f} {r['oos_cagr']:>8.1f}% {r['oos_dd']:>6.1f}%")

    elapsed = (datetime.now() - t0).total_seconds()
    print(f"\n  Fertig in {elapsed:.0f}s")

    # Ranking nach OOS CAGR
    grid_results.sort(key=lambda x: x['oos_cagr'], reverse=True)
    print(f"\n  === RANKING NACH OOS CAGR ===")
    print(f"  {'#':>2} {'Entry':<10} {'C1':<12} | {'IS CAGR':>8} {'IS DD':>7} {'IS PF':>6} | "
          f"{'OOS CAGR':>9} {'OOS DD':>7} {'OOS PF':>7} {'OOS WR':>7}")
    print(f"  -- {'-'*10} {'-'*12} | {'-'*8} {'-'*7} {'-'*6} | "
          f"{'-'*9} {'-'*7} {'-'*7} {'-'*7}")
    for i, r in enumerate(grid_results, 1):
        entry_label = 'Same-bar' if r['entry'] == 'same_bar' else 'Pending'
        marker = ' <<<' if i == 1 else ''
        print(f"  {i:>2} {entry_label:<10} {r['c1']:<12} | "
              f"{r['is_cagr']:>7.1f}% {r['is_dd']:>6.1f}% {r['is_pf']:>6.2f} | "
              f"{r['oos_cagr']:>8.1f}% {r['oos_dd']:>6.1f}% {r['oos_pf']:>7.2f} {r['oos_wr']:>6.1f}%{marker}")

    # =========================================================================
    # TEIL 2: Pro-Paar Analyse mit Top-3 Kombis
    # =========================================================================
    top3 = grid_results[:3]
    print(f"\n\n  === TEIL 2: PRO-PAAR ANALYSE MIT TOP-3 KOMBIS ===")

    best_combo = None
    best_oos_cagr = -999

    for rank, combo in enumerate(top3, 1):
        entry_mode = combo['entry']
        c1_name = combo['c1']
        c1_ind = c1_configs[c1_name]
        entry_label = 'Same-bar' if entry_mode == 'same_bar' else 'Pending'

        print(f"\n  --- #{rank}: {entry_label} + {c1_name} ---")
        print(f"  {'Pair':<10} | {'IS Tr':>5} {'IS WR':>6} {'IS CAGR':>8} | "
              f"{'OOS Tr':>6} {'OOS WR':>7} {'OOS CAGR':>9} {'OOS DD':>7}")
        print(f"  {'-'*10} | {'-'*5} {'-'*6} {'-'*8} | "
              f"{'-'*6} {'-'*7} {'-'*9} {'-'*7}")

        pair_results = []
        for pair in ALL_28_PAIRS:
            if pair not in prepared:
                continue

            is_t, is_eq, is_cap = backtest_single_pair(
                pair, prepared, all_dates, date_idx_maps, baseline, c1_ind, volume,
                IS_START, IS_END, entry_mode)
            oos_t, oos_eq, oos_cap = backtest_single_pair(
                pair, prepared, all_dates, date_idx_maps, baseline, c1_ind, volume,
                OOS_START, OOS_END, entry_mode)

            is_m = calc_metrics(is_t, is_eq, is_cap)
            oos_m = calc_metrics(oos_t, oos_eq, oos_cap)

            pair_results.append({
                'pair': pair,
                'is_tr': is_m['total_trades'], 'is_wr': is_m['win_rate'],
                'is_cagr': is_m['cagr'], 'is_pf': is_m['profit_factor'],
                'is_dd': is_m['max_drawdown'],
                'oos_tr': oos_m['total_trades'], 'oos_wr': oos_m['win_rate'],
                'oos_cagr': oos_m['cagr'], 'oos_pf': oos_m['profit_factor'],
                'oos_dd': oos_m['max_drawdown'],
            })

            oos_mark = '+' if oos_m['cagr'] > 0 else ' '
            print(f"  {pair:<10} | {is_m['total_trades']:>5} {is_m['win_rate']:>5.1f}% {is_m['cagr']:>7.1f}% | "
                  f"{oos_m['total_trades']:>6} {oos_m['win_rate']:>6.1f}% {oos_m['cagr']:>8.1f}% {oos_m['max_drawdown']:>6.1f}% {oos_mark}")

        oos_pos = [p for p in pair_results if p['oos_cagr'] > 0]
        oos_neg = [p for p in pair_results if p['oos_cagr'] <= 0]
        print(f"  OOS+: {len(oos_pos)}, OOS-: {len(oos_neg)}")

        # =====================================================================
        # TEIL 3: Paar-Eliminierung (IS-basiert)
        # =====================================================================
        print(f"\n  --- Paar-Eliminierung fuer #{rank}: {entry_label} + {c1_name} ---")

        # Filter: IS CAGR > 0
        filter_a = [p['pair'] for p in pair_results if p['is_cagr'] > 0]
        # Filter: IS CAGR > 0 + IS PF >= 1.05
        filter_b = [p['pair'] for p in pair_results if p['is_cagr'] > 0 and p['is_pf'] >= 1.05]
        # Filter: IS CAGR >= 0.5 + IS PF >= 1.10
        filter_c = [p['pair'] for p in pair_results if p['is_cagr'] >= 0.5 and p['is_pf'] >= 1.10]

        filters = {
            'ALL': ('Alle 28', ALL_28_PAIRS),
            'A': (f'IS CAGR>0 ({len(filter_a)})', filter_a),
            'B': (f'IS CAGR>0 + PF>=1.05 ({len(filter_b)})', filter_b),
            'C': (f'IS CAGR>=0.5 + PF>=1.10 ({len(filter_c)})', filter_c),
        }

        print(f"  {'Filter':<5} {'Kriterien':<30} {'N':>3} | {'IS CAGR':>8} {'IS DD':>7} | "
              f"{'OOS CAGR':>9} {'OOS DD':>7} {'OOS PF':>7} {'OOS WR':>7}")
        print(f"  {'-'*5} {'-'*30} {'-'*3} | {'-'*8} {'-'*7} | "
              f"{'-'*9} {'-'*7} {'-'*7} {'-'*7}")

        for fname, (desc, pairs) in filters.items():
            if not pairs:
                continue
            fp = {p: prepared[p] for p in pairs if p in prepared}
            fd = {p: date_idx_maps[p] for p in pairs if p in date_idx_maps}

            is_t, is_eq, is_cap = backtest_portfolio(
                fp, all_dates, fd, baseline, c1_ind, volume,
                IS_START, IS_END, entry_mode)
            oos_t, oos_eq, oos_cap = backtest_portfolio(
                fp, all_dates, fd, baseline, c1_ind, volume,
                OOS_START, OOS_END, entry_mode)

            is_m = calc_metrics(is_t, is_eq, is_cap)
            oos_m = calc_metrics(oos_t, oos_eq, oos_cap)

            print(f"  {fname:<5} {desc:<30} {len(pairs):>3} | "
                  f"{is_m['cagr']:>7.1f}% {is_m['max_drawdown']:>6.1f}% | "
                  f"{oos_m['cagr']:>8.1f}% {oos_m['max_drawdown']:>6.1f}% {oos_m['profit_factor']:>7.2f} {oos_m['win_rate']:>6.1f}%")

            # Track best OOS CAGR for filter B or C
            if fname in ('B', 'C') and oos_m['cagr'] > best_oos_cagr:
                best_oos_cagr = oos_m['cagr']
                best_combo = {
                    'entry': entry_mode, 'c1': c1_name, 'filter': fname,
                    'pairs': pairs, 'n_pairs': len(pairs),
                    'is_cagr': is_m['cagr'], 'is_dd': is_m['max_drawdown'],
                    'oos_cagr': oos_m['cagr'], 'oos_dd': oos_m['max_drawdown'],
                    'oos_pf': oos_m['profit_factor'], 'oos_wr': oos_m['win_rate'],
                }

    # =========================================================================
    # ZUSAMMENFASSUNG
    # =========================================================================
    print(f"\n\n  {'='*100}")
    print(f"  ZUSAMMENFASSUNG")
    print(f"  {'='*100}")

    if best_combo:
        entry_label = 'Same-bar' if best_combo['entry'] == 'same_bar' else 'Pending'
        print(f"\n  BESTE GEFUNDENE KOMBINATION:")
        print(f"    Entry:   {entry_label}")
        print(f"    C1:      {best_combo['c1']}")
        print(f"    Filter:  {best_combo['filter']} ({best_combo['n_pairs']} Paare)")
        print(f"    Risk:    SL={SL_ATR} ATR, TP={TP_ATR} ATR, Trail={TRAIL_ATR} ATR, Risk={RISK_PCT*100:.1f}%")
        print(f"    Paare:   {', '.join(sorted(best_combo['pairs']))}")
        print(f"\n    IS:  CAGR={best_combo['is_cagr']:.1f}%, DD={best_combo['is_dd']:.1f}%")
        print(f"    OOS: CAGR={best_combo['oos_cagr']:.1f}%, DD={best_combo['oos_dd']:.1f}%, "
              f"PF={best_combo['oos_pf']:.2f}, WR={best_combo['oos_wr']:.1f}%")


if __name__ == "__main__":
    main()
