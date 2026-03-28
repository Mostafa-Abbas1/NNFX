"""
TEST: SL auf Breakeven schieben wenn Preis X ATR in Gewinnrichtung laeuft.
Teste verschiedene BE-Trigger Levels.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np
from data.loader import load_all_pairs
from indicators.base import Signal, calculate_atr
from indicators.baselines import ALMA
from indicators.confirmations import CCI, Stochastic
from indicators.volume import WAE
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
DD_THRESHOLDS = [(-0.15, 0.75), (-0.25, 0.50), (-0.40, 0.25)]


def backtest(prepared, all_dates, date_idx_maps, baseline, c1, volume, c2,
             trade_start, trade_end, be_trigger_atr, be_use_close=False):
    """be_trigger_atr: ATR-Level bei dem SL auf Breakeven geschoben wird. 0 = deaktiviert.
       be_use_close: True = Close muss ueber BE-Level sein, False = Intrabar (High/Low)."""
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

        # Trade management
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
                    tp = trade.entry_price + trade.atr_at_entry * TP_ATR
                    if high >= tp:
                        sl_d = abs(trade.entry_price - trade.initial_sl)
                        r = (tp - trade.entry_price) / sl_d if sl_d > 0 else 0
                        trade.partial_pnl_percent = trade.risk_used * r * 1.0
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL
                        trade.tp_date = date
                        trade.tp_price = tp
                    # BE check: Wenn Preis >= Entry + be_trigger_atr * ATR, SL auf Breakeven
                    elif be_trigger_atr > 0 and trade.current_sl < trade.entry_price:
                        be_level = trade.entry_price + be_trigger_atr * trade.atr_at_entry
                        be_price = close if be_use_close else high
                        if be_price >= be_level:
                            trade.current_sl = trade.entry_price
                else:  # SHORT
                    # SL check
                    if high >= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, 'stop_loss', trade.risk_used)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue
                    # TP check
                    tp = trade.entry_price - trade.atr_at_entry * TP_ATR
                    if low <= tp:
                        sl_d = abs(trade.entry_price - trade.initial_sl)
                        r = (trade.entry_price - tp) / sl_d if sl_d > 0 else 0
                        trade.partial_pnl_percent = trade.risk_used * r * 1.0
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL
                        trade.tp_date = date
                        trade.tp_price = tp
                    # BE check
                    elif be_trigger_atr > 0 and trade.current_sl > trade.entry_price:
                        be_level = trade.entry_price - be_trigger_atr * trade.atr_at_entry
                        be_price = close if be_use_close else low
                        if be_price <= be_level:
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

        # Entry logic (identical to original)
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
    print("=" * 100)
    print("  BREAKEVEN SL TEST")
    print("  ALMA(70) + CCI(20) + Stoch(14,3,5) + WAE | Pending(7d) | DD-Throttle mild")
    print("  SL auf Breakeven wenn Preis X ATR in Gewinnrichtung laeuft")
    print("=" * 100)

    print("\n  Lade Daten...")
    all_data = load_all_pairs()
    prepared = {}
    baseline = ALMA(period=70)
    c1 = CCI(period=20)
    c2 = Stochastic(k_period=14, d_period=3, smooth=5)
    volume = WAE()

    for pair in TOP_20:
        df = all_data[pair].copy()
        df['atr'] = calculate_atr(df, config.ATR_PERIOD)
        df = baseline.calculate(df)
        df = c1.calculate(df)
        df = c2.calculate(df)
        df = volume.calculate(df)
        prepared[pair] = df

    all_dates = sorted(set().union(*[set(df.index.tolist()) for df in prepared.values()]))
    date_idx_maps = {}
    for pair in prepared:
        df = prepared[pair]
        date_idx_maps[pair] = {d: i for i, d in enumerate(df.index)}

    print(f"  {len(TOP_20)} Paare geladen\n")

    # BE trigger levels to test (feinere Abstufung)
    be_levels = [0, 0.10, 0.25, 0.50, 0.75, 1.0, 1.25, 1.5]
    # Test both modes: Intrabar (High/Low) and Close
    be_modes = [
        (False, "Intrabar (High/Low)"),
        (True,  "Close"),
    ]

    def count_trade_types(trade_list):
        """Zaehle TP Wins, SL Losses, BE Exits, Trail Exits."""
        tp_wins = sum(1 for t in trade_list if t.total_pnl_percent > 0.001)
        sl_loss = sum(1 for t in trade_list if t.total_pnl_percent < -0.001 and t.exit_reason == 'stop_loss')
        be_exit = sum(1 for t in trade_list if abs(t.total_pnl_percent) <= 0.001 and t.exit_reason == 'stop_loss')
        trail = sum(1 for t in trade_list if t.exit_reason == 'trailing_stop')
        eod = sum(1 for t in trade_list if t.exit_reason == 'end_of_data')
        return tp_wins, sl_loss, be_exit, trail, eod

    def print_results_table(results_list, mode_label):
        # === IS ERGEBNISSE ===
        print("\n\n" + "=" * 130)
        print(f"  IN-SAMPLE ERGEBNISSE (2010-2018) - BE Trigger: {mode_label}")
        print("=" * 130)
        print(f"\n   {'Config':>12s} | {'Trades':>6s} {'TP Win':>7s} {'SL Loss':>8s} {'BE Exit':>8s} {'Trail':>6s} | "
              f"{'WR':>6s} {'PF':>6s} {'CAGR':>8s} {'MaxDD':>8s} {'Ratio':>7s} | {'EndCap':>12s}")
        print("  " + "-" * 115)

        for r in results_list:
            m = r['is_m']
            ratio = abs(m['cagr'] / m['max_drawdown']) if m['max_drawdown'] != 0 else 0
            current = " <<< AKTUELL" if r['be_atr'] == 0 else ""
            print(f"  {r['label']:>12s} | {r['is_trades']:>6d} {r['is_tp']:>7d} {r['is_sl']:>8d} {r['is_be']:>8d} {r['is_trail']:>6d} | "
                  f"{m['win_rate']:>5.1f}% {m['profit_factor']:>5.2f} {m['cagr']:>+7.1f}% {m['max_drawdown']:>7.1f}% {ratio:>7.3f} | "
                  f"{r['is_cap']:>12,.0f}{current}")

        # === OOS ERGEBNISSE ===
        print("\n\n" + "=" * 130)
        print(f"  OUT-OF-SAMPLE ERGEBNISSE (2019-2025) - BE Trigger: {mode_label}")
        print("=" * 130)
        print(f"\n   {'Config':>12s} | {'Trades':>6s} {'TP Win':>7s} {'SL Loss':>8s} {'BE Exit':>8s} {'Trail':>6s} | "
              f"{'WR':>6s} {'PF':>6s} {'CAGR':>8s} {'MaxDD':>8s} {'Ratio':>7s} | {'EndCap':>12s}")
        print("  " + "-" * 115)

        for r in results_list:
            m = r['oos_m']
            ratio = abs(m['cagr'] / m['max_drawdown']) if m['max_drawdown'] != 0 else 0
            current = " <<< AKTUELL" if r['be_atr'] == 0 else ""
            print(f"  {r['label']:>12s} | {r['oos_trades']:>6d} {r['oos_tp']:>7d} {r['oos_sl']:>8d} {r['oos_be']:>8d} {r['oos_trail']:>6d} | "
                  f"{m['win_rate']:>5.1f}% {m['profit_factor']:>5.2f} {m['cagr']:>+7.1f}% {m['max_drawdown']:>7.1f}% {ratio:>7.3f} | "
                  f"{r['oos_cap']:>12,.0f}{current}")

    all_mode_results = {}

    for use_close, mode_label in be_modes:
        print(f"\n\n{'#' * 130}")
        print(f"  MODUS: BE Trigger per {mode_label}")
        print(f"{'#' * 130}")

        results = []

        for be_atr in be_levels:
            label = "KEIN BE" if be_atr == 0 else f"BE@{be_atr:.2f}ATR"
            print(f"  Teste {label} ({mode_label})...", end=" ", flush=True)

            is_trades, is_eq, is_cap = backtest(prepared, all_dates, date_idx_maps, baseline, c1, volume, c2,
                                                 IS_START, IS_END, be_atr, be_use_close=use_close)
            oos_trades, oos_eq, oos_cap = backtest(prepared, all_dates, date_idx_maps, baseline, c1, volume, c2,
                                                   OOS_START, OOS_END, be_atr, be_use_close=use_close)

            is_m = calc_metrics(is_trades, is_eq, is_cap)
            oos_m = calc_metrics(oos_trades, oos_eq, oos_cap)

            is_tp, is_sl, is_be, is_trail, is_eod = count_trade_types(is_trades)
            oos_tp, oos_sl, oos_be, oos_trail, oos_eod = count_trade_types(oos_trades)

            results.append({
                'label': label, 'be_atr': be_atr, 'mode': mode_label,
                'is_m': is_m, 'oos_m': oos_m,
                'is_trades': len(is_trades), 'oos_trades': len(oos_trades),
                'is_tp': is_tp, 'is_sl': is_sl, 'is_be': is_be, 'is_trail': is_trail,
                'oos_tp': oos_tp, 'oos_sl': oos_sl, 'oos_be': oos_be, 'oos_trail': oos_trail,
                'is_cap': is_cap, 'oos_cap': oos_cap,
            })
            print("fertig")

        print_results_table(results, mode_label)
        all_mode_results[mode_label] = results

    # === VERGLEICH INTRABAR vs CLOSE ===
    print("\n\n" + "=" * 130)
    print("  DIREKTVERGLEICH: INTRABAR (High/Low) vs CLOSE - OOS Ergebnisse")
    print("=" * 130)

    intrabar = all_mode_results["Intrabar (High/Low)"]
    close_r = all_mode_results["Close"]

    print(f"\n   {'BE Level':>12s} | {'--- Intrabar (High/Low) ---':^35s} | {'--- Close ---':^35s} | {'Diff CAGR':>10s} {'Diff DD':>8s}")
    print(f"   {'':>12s} | {'CAGR':>8s} {'DD':>8s} {'PF':>6s} {'WR':>6s} {'BE#':>5s} | {'CAGR':>8s} {'DD':>8s} {'PF':>6s} {'WR':>6s} {'BE#':>5s} |")
    print("  " + "-" * 115)

    for i_r, c_r in zip(intrabar, close_r):
        if i_r['be_atr'] == 0:
            # Baseline is the same for both
            i_m = i_r['oos_m']
            print(f"  {i_r['label']:>12s} | {i_m['cagr']:>+7.1f}% {i_m['max_drawdown']:>7.1f}% {i_m['profit_factor']:>5.2f} {i_m['win_rate']:>5.1f}% {i_r['oos_be']:>5d} | "
                  f"{'--- gleich ---':^35s} |")
            continue

        i_m = i_r['oos_m']
        c_m = c_r['oos_m']
        d_cagr = c_m['cagr'] - i_m['cagr']
        d_dd = c_m['max_drawdown'] - i_m['max_drawdown']
        i_ratio = i_m['cagr'] / abs(i_m['max_drawdown']) if i_m['max_drawdown'] != 0 else 0
        c_ratio = c_m['cagr'] / abs(c_m['max_drawdown']) if c_m['max_drawdown'] != 0 else 0
        better = "<< Close" if c_ratio > i_ratio else "Intrabar >>"
        print(f"  {i_r['label']:>12s} | {i_m['cagr']:>+7.1f}% {i_m['max_drawdown']:>7.1f}% {i_m['profit_factor']:>5.2f} {i_m['win_rate']:>5.1f}% {i_r['oos_be']:>5d} | "
              f"{c_m['cagr']:>+7.1f}% {c_m['max_drawdown']:>7.1f}% {c_m['profit_factor']:>5.2f} {c_m['win_rate']:>5.1f}% {c_r['oos_be']:>5d} | "
              f"{d_cagr:>+9.1f}% {d_dd:>+7.1f}%  {better}")

    # === GESAMT FAZIT ===
    all_results = []
    for mode_label, res_list in all_mode_results.items():
        for r in res_list:
            r['full_label'] = f"{r['label']} ({r['mode'][:5]})"
            all_results.append(r)

    best_overall = max(all_results, key=lambda x: abs(x['oos_m']['cagr'] / x['oos_m']['max_drawdown']) if x['oos_m']['max_drawdown'] != 0 else 0)
    baseline_r = [r for r in all_results if r['be_atr'] == 0][0]

    print("\n\n" + "=" * 130)
    print("  GESAMT-FAZIT")
    print("=" * 130)
    print(f"\n  Baseline (KEIN BE):")
    print(f"    IS:  CAGR={baseline_r['is_m']['cagr']:>+.1f}%  DD={baseline_r['is_m']['max_drawdown']:.1f}%  PF={baseline_r['is_m']['profit_factor']:.2f}  Trades={baseline_r['is_trades']}")
    print(f"    OOS: CAGR={baseline_r['oos_m']['cagr']:>+.1f}%  DD={baseline_r['oos_m']['max_drawdown']:.1f}%  PF={baseline_r['oos_m']['profit_factor']:.2f}  Trades={baseline_r['oos_trades']}")

    print(f"\n  Bester Gesamt: {best_overall['label']} ({best_overall['mode']}):")
    print(f"    IS:  CAGR={best_overall['is_m']['cagr']:>+.1f}%  DD={best_overall['is_m']['max_drawdown']:.1f}%  PF={best_overall['is_m']['profit_factor']:.2f}  Trades={best_overall['is_trades']}")
    print(f"    OOS: CAGR={best_overall['oos_m']['cagr']:>+.1f}%  DD={best_overall['oos_m']['max_drawdown']:.1f}%  PF={best_overall['oos_m']['profit_factor']:.2f}  Trades={best_overall['oos_trades']}")

    d_cagr_oos = best_overall['oos_m']['cagr'] - baseline_r['oos_m']['cagr']
    d_dd_oos = best_overall['oos_m']['max_drawdown'] - baseline_r['oos_m']['max_drawdown']
    d_pf_oos = best_overall['oos_m']['profit_factor'] - baseline_r['oos_m']['profit_factor']
    print(f"\n  Veraenderung OOS vs Baseline: CAGR {d_cagr_oos:>+.1f}%  DD {d_dd_oos:>+.1f}%  PF {d_pf_oos:>+.2f}")


if __name__ == '__main__':
    main()
