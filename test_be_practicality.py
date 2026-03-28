"""
Test: BE-Trigger Praktikabilität
Option 2: Verschiedene BE-Trigger Levels (Intrabar wie bisher)
Option 3: Close-basierte Prüfung statt Intrabar
Kombiniert: Alle BE-Levels x beide Prüfmethoden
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
             trade_start, trade_end, be_atr, be_mode='intrabar'):
    """
    be_atr: BE trigger level in ATR (0 = kein BE)
    be_mode: 'intrabar' = High/Low check (aktuell), 'close' = nur Close check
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

        # --- Manage open trades ---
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
                    # SL check
                    if low <= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, 'stop_loss', trade.risk_used)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue

                    # TP check
                    tp_level = trade.entry_price + trade.atr_at_entry * TP_ATR
                    if high >= tp_level:
                        sl_d = abs(trade.entry_price - trade.initial_sl)
                        r = (tp_level - trade.entry_price) / sl_d if sl_d > 0 else 0
                        trade.partial_pnl_percent = trade.risk_used * r * 1.0
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL
                        trade.tp_date = date
                        trade.tp_price = tp_level

                    # BE check (only if SL still below entry = not yet at BE)
                    elif be_atr > 0 and trade.current_sl < trade.entry_price:
                        be_level = trade.entry_price + be_atr * trade.atr_at_entry
                        if be_mode == 'intrabar':
                            # Check if High reached BE level
                            if high >= be_level:
                                trade.current_sl = trade.entry_price
                        else:  # close
                            # Check if Close is above BE level
                            if close >= be_level:
                                trade.current_sl = trade.entry_price

                else:  # SHORT
                    if high >= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, 'stop_loss', trade.risk_used)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue

                    tp_level = trade.entry_price - trade.atr_at_entry * TP_ATR
                    if low <= tp_level:
                        sl_d = abs(trade.entry_price - trade.initial_sl)
                        r = (trade.entry_price - tp_level) / sl_d if sl_d > 0 else 0
                        trade.partial_pnl_percent = trade.risk_used * r * 1.0
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL
                        trade.tp_date = date
                        trade.tp_price = tp_level

                    elif be_atr > 0 and trade.current_sl > trade.entry_price:
                        be_level = trade.entry_price - be_atr * trade.atr_at_entry
                        if be_mode == 'intrabar':
                            if low <= be_level:
                                trade.current_sl = trade.entry_price
                        else:  # close
                            if close <= be_level:
                                trade.current_sl = trade.entry_price

            elif trade.state == TradeState.PARTIAL:
                # PARTIAL state: trailing with 2.0 ATR from close (current behavior)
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

        # --- Entry logic ---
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

        # Expire pending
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

    # Close remaining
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
    print('=' * 160)
    print('  TEST: BE-TRIGGER PRAKTIKABILITAET')
    print('  Option 2: Verschiedene BE-Levels (0.10 bis 1.50 ATR) mit Intrabar-Pruefung')
    print('  Option 3: Close-basierte Pruefung (nur Tagesclose, einmal am Tag pruefen)')
    print('  Kombiniert: Alle Levels x beide Methoden')
    print('=' * 160)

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

    # BE levels to test
    be_levels = [0.00, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.75, 1.00, 1.25, 1.50]
    modes = ['intrabar', 'close']

    all_results = []

    for mode in modes:
        for be in be_levels:
            if be == 0 and mode == 'close':
                continue  # kein BE = kein Unterschied zwischen Modes
            label = f'BE={be:.2f} ({mode})'
            if be == 0:
                label = 'KEIN BE (baseline)'
            print(f'  Testing: {label}...')

            is_t, is_eq, is_cap = backtest(prepared, all_dates, date_idx_maps,
                                            baseline, c1, volume, c2,
                                            '2010-01-01', '2018-12-31', be, mode)
            oos_t, oos_eq, oos_cap = backtest(prepared, all_dates, date_idx_maps,
                                               baseline, c1, volume, c2,
                                               '2019-01-01', '2025-12-31', be, mode)
            full_t, full_eq, full_cap = backtest(prepared, all_dates, date_idx_maps,
                                                  baseline, c1, volume, c2,
                                                  '2010-01-01', '2025-12-31', be, mode)

            is_m = calc_metrics(is_t, is_eq, is_cap)
            oos_m = calc_metrics(oos_t, oos_eq, oos_cap)
            full_m = calc_metrics(full_t, full_eq, full_cap)

            wins = sum(1 for t in full_t if t.total_pnl_percent > 0)
            losses = sum(1 for t in full_t if t.total_pnl_percent < 0)
            be_exits = sum(1 for t in full_t if t.total_pnl_percent == 0)

            # Per-pair analysis
            pair_pnl = {}
            for t in full_t:
                if t.pair not in pair_pnl:
                    pair_pnl[t.pair] = 0
                pair_pnl[t.pair] += t.total_pnl_percent * 100
            pos_pairs = sum(1 for v in pair_pnl.values() if v > 0)
            neg_pairs = sum(1 for v in pair_pnl.values() if v <= 0)

            all_results.append({
                'label': label, 'be': be, 'mode': mode,
                'is': is_m, 'oos': oos_m, 'full': full_m,
                'wins': wins, 'losses': losses, 'be_exits': be_exits,
                'pos_pairs': pos_pairs, 'neg_pairs': neg_pairs,
                'full_cap': full_cap,
            })

    # ============================================================
    # Print INTRABAR results
    # ============================================================
    print('\n\n')
    print('=' * 170)
    print('  A) INTRABAR-PRUEFUNG (High/Low Check - aktuelle Methode)')
    print('     Erfordert Intraday-Monitoring: Preis muss BE-Level waehrend des Tages beruehren')
    print('=' * 170)

    intra = [r for r in all_results if r['mode'] == 'intrabar' or r['be'] == 0]

    print(f"\n  {'BE Level':<22s} | {'CAGR IS':>9} {'CAGR OOS':>10} {'CAGR Ges':>10} | {'DD IS':>7} {'DD OOS':>8} {'DD Ges':>8} | {'PF':>6} {'WR':>6} {'Trades':>7} | {'W':>5} {'L':>5} {'BE':>6} | {'CAGR/DD':>8} {'+P':>4} {'-P':>4} | {'Endkapital':>16}")
    print(f"  {'-'*22} | {'-'*9} {'-'*10} {'-'*10} | {'-'*7} {'-'*8} {'-'*8} | {'-'*6} {'-'*6} {'-'*7} | {'-'*5} {'-'*5} {'-'*6} | {'-'*8} {'-'*4} {'-'*4} | {'-'*16}")

    for r in intra:
        oos_ratio = r['oos']['cagr'] / abs(r['oos']['max_drawdown']) if r['oos']['max_drawdown'] != 0 else 0
        marker = ' <- AKTUELL' if r['be'] == 0.10 and r['mode'] == 'intrabar' else ''
        print(f"  {r['label']:<22s} | "
              f"{r['is']['cagr']:>+8.1f}% {r['oos']['cagr']:>+9.1f}% {r['full']['cagr']:>+9.1f}% | "
              f"{r['is']['max_drawdown']:>6.1f}% {r['oos']['max_drawdown']:>7.1f}% {r['full']['max_drawdown']:>7.1f}% | "
              f"{r['full']['profit_factor']:>6.2f} {r['full']['win_rate']:>5.1f}% {r['full']['total_trades']:>7d} | "
              f"{r['wins']:>5d} {r['losses']:>5d} {r['be_exits']:>6d} | "
              f"{oos_ratio:>8.2f} {r['pos_pairs']:>4d} {r['neg_pairs']:>4d} | "
              f"{r['full_cap']:>16,.0f}{marker}")

    # ============================================================
    # Print CLOSE results
    # ============================================================
    print('\n\n')
    print('=' * 170)
    print('  B) CLOSE-BASIERTE PRUEFUNG (nur Tagesclose, einmal am Tag pruefen)')
    print('     Praktisch: Einmal am Tag nach Marktschluss pruefen ob Close > Entry + X*ATR')
    print('=' * 170)

    close_results = [r for r in all_results if r['mode'] == 'close']
    # Add "kein BE" as reference
    kein_be = [r for r in all_results if r['be'] == 0][0]

    print(f"\n  {'BE Level':<22s} | {'CAGR IS':>9} {'CAGR OOS':>10} {'CAGR Ges':>10} | {'DD IS':>7} {'DD OOS':>8} {'DD Ges':>8} | {'PF':>6} {'WR':>6} {'Trades':>7} | {'W':>5} {'L':>5} {'BE':>6} | {'CAGR/DD':>8} {'+P':>4} {'-P':>4} | {'Endkapital':>16}")
    print(f"  {'-'*22} | {'-'*9} {'-'*10} {'-'*10} | {'-'*7} {'-'*8} {'-'*8} | {'-'*6} {'-'*6} {'-'*7} | {'-'*5} {'-'*5} {'-'*6} | {'-'*8} {'-'*4} {'-'*4} | {'-'*16}")

    # Print kein BE as reference
    r = kein_be
    oos_ratio = r['oos']['cagr'] / abs(r['oos']['max_drawdown']) if r['oos']['max_drawdown'] != 0 else 0
    print(f"  {r['label']:<22s} | "
          f"{r['is']['cagr']:>+8.1f}% {r['oos']['cagr']:>+9.1f}% {r['full']['cagr']:>+9.1f}% | "
          f"{r['is']['max_drawdown']:>6.1f}% {r['oos']['max_drawdown']:>7.1f}% {r['full']['max_drawdown']:>7.1f}% | "
          f"{r['full']['profit_factor']:>6.2f} {r['full']['win_rate']:>5.1f}% {r['full']['total_trades']:>7d} | "
          f"{r['wins']:>5d} {r['losses']:>5d} {r['be_exits']:>6d} | "
          f"{oos_ratio:>8.2f} {r['pos_pairs']:>4d} {r['neg_pairs']:>4d} | "
          f"{r['full_cap']:>16,.0f}")

    for r in close_results:
        oos_ratio = r['oos']['cagr'] / abs(r['oos']['max_drawdown']) if r['oos']['max_drawdown'] != 0 else 0
        print(f"  {r['label']:<22s} | "
              f"{r['is']['cagr']:>+8.1f}% {r['oos']['cagr']:>+9.1f}% {r['full']['cagr']:>+9.1f}% | "
              f"{r['is']['max_drawdown']:>6.1f}% {r['oos']['max_drawdown']:>7.1f}% {r['full']['max_drawdown']:>7.1f}% | "
              f"{r['full']['profit_factor']:>6.2f} {r['full']['win_rate']:>5.1f}% {r['full']['total_trades']:>7d} | "
              f"{r['wins']:>5d} {r['losses']:>5d} {r['be_exits']:>6d} | "
              f"{oos_ratio:>8.2f} {r['pos_pairs']:>4d} {r['neg_pairs']:>4d} | "
              f"{r['full_cap']:>16,.0f}")

    # ============================================================
    # Direct comparison: Intrabar vs Close for same BE level
    # ============================================================
    print('\n\n')
    print('=' * 170)
    print('  C) DIREKTVERGLEICH: INTRABAR vs CLOSE fuer gleiches BE-Level')
    print('=' * 170)

    print(f"\n  {'BE Level':>8} | {'--- INTRABAR (High/Low) ---':^45s} | {'--- CLOSE (Tagesclose) ---':^45s} | {'Differenz':^20s}")
    print(f"  {'':>8} | {'CAGR OOS':>10} {'DD OOS':>8} {'CAGR/DD':>8} {'PF OOS':>8} {'BE%':>6} | {'CAGR OOS':>10} {'DD OOS':>8} {'CAGR/DD':>8} {'PF OOS':>8} {'BE%':>6} | {'dCAGR':>8} {'dDD':>8}")
    print(f"  {'-'*8} | {'-'*10} {'-'*8} {'-'*8} {'-'*8} {'-'*6} | {'-'*10} {'-'*8} {'-'*8} {'-'*8} {'-'*6} | {'-'*8} {'-'*8}")

    for be in be_levels:
        if be == 0:
            continue
        intra_r = [r for r in all_results if r['be'] == be and r['mode'] == 'intrabar']
        close_r = [r for r in all_results if r['be'] == be and r['mode'] == 'close']
        if not intra_r or not close_r:
            continue
        ir = intra_r[0]
        cr = close_r[0]

        i_ratio = ir['oos']['cagr'] / abs(ir['oos']['max_drawdown']) if ir['oos']['max_drawdown'] != 0 else 0
        c_ratio = cr['oos']['cagr'] / abs(cr['oos']['max_drawdown']) if cr['oos']['max_drawdown'] != 0 else 0

        i_be_pct = ir['be_exits'] / ir['full']['total_trades'] * 100 if ir['full']['total_trades'] > 0 else 0
        c_be_pct = cr['be_exits'] / cr['full']['total_trades'] * 100 if cr['full']['total_trades'] > 0 else 0

        d_cagr = cr['oos']['cagr'] - ir['oos']['cagr']
        d_dd = cr['oos']['max_drawdown'] - ir['oos']['max_drawdown']

        marker = ' <- AKT' if be == 0.10 else ''
        print(f"  {be:>7.2f} | "
              f"{ir['oos']['cagr']:>+9.1f}% {ir['oos']['max_drawdown']:>7.1f}% {i_ratio:>8.2f} {ir['oos']['profit_factor']:>8.2f} {i_be_pct:>5.1f}% | "
              f"{cr['oos']['cagr']:>+9.1f}% {cr['oos']['max_drawdown']:>7.1f}% {c_ratio:>8.2f} {cr['oos']['profit_factor']:>8.2f} {c_be_pct:>5.1f}% | "
              f"{d_cagr:>+7.1f}% {d_dd:>+7.1f}%{marker}")

    # ============================================================
    # FAZIT
    # ============================================================
    print('\n\n')
    print('=' * 170)
    print('  FAZIT')
    print('=' * 170)

    print('\n  Top 5 nach OOS CAGR/DD (alle Varianten):')
    ranked = sorted(all_results, key=lambda r: r['oos']['cagr'] / abs(r['oos']['max_drawdown']) if r['oos']['max_drawdown'] != 0 else 0, reverse=True)
    for i, r in enumerate(ranked[:10]):
        oos_ratio = r['oos']['cagr'] / abs(r['oos']['max_drawdown']) if r['oos']['max_drawdown'] != 0 else 0
        be_pct = r['be_exits'] / r['full']['total_trades'] * 100 if r['full']['total_trades'] > 0 else 0
        print(f"    {i+1:>2}. {r['label']:<25s}  OOS: CAGR={r['oos']['cagr']:>+7.1f}%  DD={r['oos']['max_drawdown']:>6.1f}%  CAGR/DD={oos_ratio:.2f}  PF={r['oos']['profit_factor']:.2f}  BE-Exits={be_pct:.1f}%")

    print('\n  Top 5 nach OOS CAGR (alle Varianten):')
    ranked = sorted(all_results, key=lambda r: r['oos']['cagr'], reverse=True)
    for i, r in enumerate(ranked[:10]):
        oos_ratio = r['oos']['cagr'] / abs(r['oos']['max_drawdown']) if r['oos']['max_drawdown'] != 0 else 0
        be_pct = r['be_exits'] / r['full']['total_trades'] * 100 if r['full']['total_trades'] > 0 else 0
        print(f"    {i+1:>2}. {r['label']:<25s}  OOS: CAGR={r['oos']['cagr']:>+7.1f}%  DD={r['oos']['max_drawdown']:>6.1f}%  CAGR/DD={oos_ratio:.2f}  PF={r['oos']['profit_factor']:.2f}  BE-Exits={be_pct:.1f}%")

    # Practical recommendation
    print('\n\n  PRAKTISCHE EMPFEHLUNG:')
    print('  ' + '-' * 60)

    # Find best close-based option
    close_only = [r for r in all_results if r['mode'] == 'close']
    best_close = max(close_only, key=lambda r: r['oos']['cagr'] / abs(r['oos']['max_drawdown']) if r['oos']['max_drawdown'] != 0 else 0)
    bc_ratio = best_close['oos']['cagr'] / abs(best_close['oos']['max_drawdown']) if best_close['oos']['max_drawdown'] != 0 else 0

    # Current
    current = [r for r in all_results if r['be'] == 0.10 and r['mode'] == 'intrabar'][0]
    cur_ratio = current['oos']['cagr'] / abs(current['oos']['max_drawdown']) if current['oos']['max_drawdown'] != 0 else 0

    print(f'  Aktuell:     BE=0.10 ATR (intrabar)  -> OOS CAGR={current["oos"]["cagr"]:+.1f}%, DD={current["oos"]["max_drawdown"]:.1f}%, CAGR/DD={cur_ratio:.2f}')
    print(f'  Bester Close: {best_close["label"]:<22s} -> OOS CAGR={best_close["oos"]["cagr"]:+.1f}%, DD={best_close["oos"]["max_drawdown"]:.1f}%, CAGR/DD={bc_ratio:.2f}')
    print(f'  Kein BE:     {kein_be["label"]:<22s} -> OOS CAGR={kein_be["oos"]["cagr"]:+.1f}%, DD={kein_be["oos"]["max_drawdown"]:.1f}%')

    print()
