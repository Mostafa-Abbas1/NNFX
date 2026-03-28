"""
TREND CONTINUATION TEST
========================
Vergleich: Nur Baseline-Cross vs Baseline-Cross + Continuation Entries.

Continuation-Logik:
  - Preis ist ueber/unter ALMA (Trend intakt)
  - Kein offener Trade auf dem Paar
  - RSI gibt neues Signal in Trendrichtung (> 55 LONG / < 45 SHORT)
  - Momentum bestaetigt (> 0 LONG / < 0 SHORT)
  - WAE Volume aktiv
  - Baseline Distance < 2.5 ATR
  - Kein Freitag
  - Mindestens X Bars seit letztem Exit auf dem Paar (Cooldown)

Varianten:
  A. Nur Baseline-Cross (Referenz)
  B. Cross + Continuation (Cooldown 5 Bars)
  C. Cross + Continuation (Cooldown 10 Bars)
  D. Cross + Continuation (Cooldown 20 Bars)

Strategie: ALMA(50), RSI(14) [55/45], Momentum(10), WAE
14 Robuste Paare, 2% Risiko, SL 1.75 ATR, TP 2.0 ATR, Trail 2.0 ATR
IS: 2010-2018 | OOS: 2019-2025
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np
from typing import Dict, List, Optional
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from data.loader import load_all_pairs, filter_date_range
from indicators.base import Signal, calculate_atr, calculate_rsi
from indicators.baselines import BASELINES
from indicators.volume import VOLUME_INDICATORS
from current_strategy_summary import (
    STRATEGY_CONFIG, Trade, TradeState, _close_trade, _close_remaining
)
from test_rsi_confirmation import calc_metrics
import config


IS_START = '2010-01-01'
IS_END = '2018-12-31'
OOS_START = '2019-01-01'
OOS_END = '2025-12-31'

RSI_PERIOD = 14
RSI_LONG_THRESHOLD = 55
RSI_SHORT_THRESHOLD = 45
MOMENTUM_PERIOD = 10
RISK_PCT = 0.02
SL_ATR = 1.75

ROBUST_14_PAIRS = ['NZDJPY', 'AUDNZD', 'NZDCAD', 'GBPJPY', 'EURCHF',
                   'GBPUSD', 'AUDCAD', 'CADJPY', 'CHFJPY', 'GBPNZD',
                   'AUDUSD', 'EURGBP', 'EURNZD', 'USDJPY']


def run_strategy_continuation(pairs_data: Dict[str, pd.DataFrame],
                              enable_continuation: bool = False,
                              cooldown_bars: int = 10) -> tuple:
    """Strategie mit optionaler Trend Continuation."""

    cfg = STRATEGY_CONFIG
    partial_close_pct = 0.5
    initial_capital = config.INITIAL_CAPITAL

    baseline = BASELINES['alma'](period=50)
    volume = VOLUME_INDICATORS['wae']()

    prepared_data = {}
    for pair, df in pairs_data.items():
        df = df.copy()
        df['atr'] = calculate_atr(df, config.ATR_PERIOD)
        df = baseline.calculate(df)
        df = volume.calculate(df)
        df['rsi'] = calculate_rsi(df['close'], RSI_PERIOD)
        df['momentum'] = df['close'] - df['close'].shift(MOMENTUM_PERIOD)
        prepared_data[pair] = df

    trades: List[Trade] = []
    equity_curve = []
    capital = initial_capital
    cross_trades = 0
    cont_trades = 0

    all_dates = sorted(set().union(*[set(df.index.tolist()) for df in prepared_data.values()]))
    open_trades: Dict[str, Trade] = {}

    # Track last exit bar per pair for cooldown
    last_exit_bar: Dict[str, int] = {}
    # Track last RSI signal per pair to detect fresh C1 signals
    last_rsi_state: Dict[str, Optional[str]] = {}

    for date in all_dates:
        # ================================================================
        # MANAGE OPEN TRADES
        # ================================================================
        for pair in list(open_trades.keys()):
            if pair not in prepared_data:
                continue
            df = prepared_data[pair]
            if date not in df.index:
                continue

            idx = df.index.get_loc(date)
            trade = open_trades[pair]
            high = df['high'].iloc[idx]
            low = df['low'].iloc[idx]
            close = df['close'].iloc[idx]
            current_atr = df['atr'].iloc[idx] if not pd.isna(df['atr'].iloc[idx]) else trade.atr_at_entry

            closed = False

            if trade.state == TradeState.OPEN:
                if trade.direction == Signal.LONG:
                    if low <= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, "stop_loss", RISK_PCT)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        last_exit_bar[pair] = idx
                        del open_trades[pair]
                        closed = True
                    else:
                        tp_level = trade.entry_price + (trade.atr_at_entry * cfg['partial_tp_atr'])
                        if high >= tp_level:
                            sl_dist = abs(trade.entry_price - trade.initial_sl)
                            profit_dist = tp_level - trade.entry_price
                            r_mult = profit_dist / sl_dist if sl_dist > 0 else 0
                            trade.partial_pnl_percent = (RISK_PCT * r_mult) * partial_close_pct
                            trade.current_sl = trade.entry_price
                            trade.state = TradeState.PARTIAL
                            new_trailing_sl = close - (current_atr * cfg['trailing_sl_atr'])
                            if new_trailing_sl > trade.current_sl:
                                trade.current_sl = new_trailing_sl
                else:  # SHORT
                    if high >= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, "stop_loss", RISK_PCT)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        last_exit_bar[pair] = idx
                        del open_trades[pair]
                        closed = True
                    else:
                        tp_level = trade.entry_price - (trade.atr_at_entry * cfg['partial_tp_atr'])
                        if low <= tp_level:
                            sl_dist = abs(trade.entry_price - trade.initial_sl)
                            profit_dist = trade.entry_price - tp_level
                            r_mult = profit_dist / sl_dist if sl_dist > 0 else 0
                            trade.partial_pnl_percent = (RISK_PCT * r_mult) * partial_close_pct
                            trade.current_sl = trade.entry_price
                            trade.state = TradeState.PARTIAL
                            new_trailing_sl = close + (current_atr * cfg['trailing_sl_atr'])
                            if new_trailing_sl < trade.current_sl:
                                trade.current_sl = new_trailing_sl

            elif trade.state == TradeState.PARTIAL and not closed:
                if trade.direction == Signal.LONG:
                    if low <= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, "trailing_stop", RISK_PCT, partial_close_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        last_exit_bar[pair] = idx
                        del open_trades[pair]
                        continue
                    new_trailing_sl = close - (current_atr * cfg['trailing_sl_atr'])
                    if new_trailing_sl > trade.current_sl:
                        trade.current_sl = new_trailing_sl
                else:
                    if high >= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, "trailing_stop", RISK_PCT, partial_close_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        last_exit_bar[pair] = idx
                        del open_trades[pair]
                        continue
                    new_trailing_sl = close + (current_atr * cfg['trailing_sl_atr'])
                    if new_trailing_sl < trade.current_sl:
                        trade.current_sl = new_trailing_sl

        # ================================================================
        # ENTRY SIGNALS
        # ================================================================
        for pair, df in prepared_data.items():
            if pair in open_trades:
                continue
            if date not in df.index:
                continue

            idx = df.index.get_loc(date)
            if idx < 50:
                continue

            # Friday filter
            if date.dayofweek == 4:
                continue

            close_price = df['close'].iloc[idx]
            atr = df['atr'].iloc[idx]
            if pd.isna(atr) or atr <= 0:
                continue

            baseline_value = baseline.get_baseline_value(df, idx)
            if pd.isna(baseline_value):
                continue

            # Baseline distance check
            distance_atr = abs(close_price - baseline_value) / atr
            if distance_atr > cfg['max_baseline_distance_atr']:
                continue

            # RSI
            rsi_val = df['rsi'].iloc[idx]
            if pd.isna(rsi_val):
                continue

            # Momentum
            mom_val = df['momentum'].iloc[idx]
            if pd.isna(mom_val):
                continue

            # WAE
            if not volume.has_volume(df, idx):
                continue

            # ============================================================
            # ENTRY TYPE 1: Baseline Cross (normal)
            # ============================================================
            baseline_signal = baseline.get_signal(df, idx)
            entry_signal = None
            entry_type = None

            if baseline_signal != Signal.NEUTRAL:
                # Confirm with RSI
                if baseline_signal == Signal.LONG and rsi_val > RSI_LONG_THRESHOLD and mom_val > 0:
                    entry_signal = Signal.LONG
                    entry_type = "cross"
                elif baseline_signal == Signal.SHORT and rsi_val < RSI_SHORT_THRESHOLD and mom_val < 0:
                    entry_signal = Signal.SHORT
                    entry_type = "cross"

            # ============================================================
            # ENTRY TYPE 2: Continuation (only if enabled)
            # ============================================================
            if entry_signal is None and enable_continuation:
                # Check trend direction (price vs baseline)
                trend = baseline.get_trend(df, idx)
                if trend == Signal.NEUTRAL:
                    continue

                # Cooldown check
                if pair in last_exit_bar:
                    bars_since_exit = idx - last_exit_bar[pair]
                    if bars_since_exit < cooldown_bars:
                        continue

                # Need fresh RSI signal: RSI just crossed threshold
                prev_rsi = df['rsi'].iloc[idx - 1] if idx > 0 else None
                if prev_rsi is None or pd.isna(prev_rsi):
                    continue

                if trend == Signal.LONG:
                    # RSI crosses above 55 (was below, now above)
                    rsi_fresh = prev_rsi <= RSI_LONG_THRESHOLD and rsi_val > RSI_LONG_THRESHOLD
                    if rsi_fresh and mom_val > 0:
                        entry_signal = Signal.LONG
                        entry_type = "continuation"
                elif trend == Signal.SHORT:
                    # RSI crosses below 45 (was above, now below)
                    rsi_fresh = prev_rsi >= RSI_SHORT_THRESHOLD and rsi_val < RSI_SHORT_THRESHOLD
                    if rsi_fresh and mom_val < 0:
                        entry_signal = Signal.SHORT
                        entry_type = "continuation"

            # ============================================================
            # OPEN TRADE
            # ============================================================
            if entry_signal is not None:
                if entry_signal == Signal.LONG:
                    sl = close_price - (atr * SL_ATR)
                else:
                    sl = close_price + (atr * SL_ATR)

                trade = Trade(
                    pair=pair,
                    entry_date=date,
                    entry_price=close_price,
                    direction=entry_signal,
                    initial_sl=sl,
                    atr_at_entry=atr
                )
                open_trades[pair] = trade

                if entry_type == "cross":
                    cross_trades += 1
                else:
                    cont_trades += 1

        equity_curve.append({'date': date, 'equity': capital})

    # Close remaining
    for pair, trade in open_trades.items():
        df = prepared_data[pair]
        final_price = df['close'].iloc[-1]
        final_date = df.index[-1]
        if trade.state == TradeState.OPEN:
            _close_trade(trade, final_date, final_price, "end_of_data", RISK_PCT)
        else:
            _close_remaining(trade, final_date, final_price, "end_of_data", RISK_PCT, partial_close_pct)
        capital += capital * trade.total_pnl_percent
        trades.append(trade)

    return trades, equity_curve, capital, cross_trades, cont_trades


def main():
    print("=" * 120)
    print("  TREND CONTINUATION TEST")
    print("=" * 120)
    print(f"  ALMA(50) + RSI(14) [55/45] + Momentum(10) + WAE | 2% Risiko | SL 1.75 ATR")
    print(f"  IS: {IS_START} bis {IS_END}  |  OOS: {OOS_START} bis {OOS_END}")
    print(f"  14 Robuste Paare: {', '.join(ROBUST_14_PAIRS)}")
    print("=" * 120)
    print(f"\n  Continuation-Logik:")
    print(f"    - Preis ueber/unter ALMA (Trend intakt, kein neuer Cross noetig)")
    print(f"    - RSI kreuzt frisch ueber 55 (LONG) oder unter 45 (SHORT)")
    print(f"    - Momentum bestaetigt Richtung")
    print(f"    - WAE Volume aktiv")
    print(f"    - Cooldown seit letztem Exit (5/10/20 Bars)")
    print(f"    - Baseline Distance < 2.5 ATR")

    # Load data
    print("\n[1] Lade Daten...")
    all_data = load_all_pairs('data')
    fx_pairs = {k: v for k, v in all_data.items() if k in ROBUST_14_PAIRS}
    print(f"  {len(fx_pairs)} Paare geladen")

    is_pairs = {}
    oos_pairs = {}
    for pair, df in fx_pairs.items():
        is_df = filter_date_range(df, IS_START, IS_END)
        oos_df = filter_date_range(df, OOS_START, OOS_END)
        if len(is_df) > 50:
            is_pairs[pair] = is_df
        if len(oos_df) > 50:
            oos_pairs[pair] = oos_df
    print(f"  IS: {len(is_pairs)} | OOS: {len(oos_pairs)}")

    # Variants
    variants = [
        ("A: Nur Cross (Ref)", False, 0),
        ("B: Cross+Cont CD5",  True,  5),
        ("C: Cross+Cont CD10", True,  10),
        ("D: Cross+Cont CD20", True,  20),
    ]

    results = {}
    step = 2
    for name, cont, cd in variants:
        print(f"\n[{step}] {name} IS...")
        is_t, is_e, is_c, is_cross, is_cont = run_strategy_continuation(
            is_pairs, enable_continuation=cont, cooldown_bars=cd)
        is_m = calc_metrics(is_t, is_e, is_c)
        print(f"  {len(is_t)} Trades (Cross: {is_cross}, Cont: {is_cont}), ${is_c:,.0f}")

        print(f"[{step+1}] {name} OOS...")
        oos_t, oos_e, oos_c, oos_cross, oos_cont = run_strategy_continuation(
            oos_pairs, enable_continuation=cont, cooldown_bars=cd)
        oos_m = calc_metrics(oos_t, oos_e, oos_c)
        print(f"  {len(oos_t)} Trades (Cross: {oos_cross}, Cont: {oos_cont}), ${oos_c:,.0f}")

        results[name] = {
            'is': is_m, 'oos': oos_m,
            'is_cross': is_cross, 'is_cont': is_cont,
            'oos_cross': oos_cross, 'oos_cont': oos_cont,
        }
        step += 2

    # ================================================================
    # RESULTS
    # ================================================================
    print("\n" + "=" * 120)
    print("  OOS ERGEBNISSE (2019-2025)")
    print("=" * 120)
    print(f"\n  {'Variante':<22} {'Trades':>7} {'Cross':>6} {'Cont':>6} {'CAGR':>8} {'MaxDD':>8} {'PF':>7} {'WR':>7} {'Expect':>9} {'CAGR/DD':>8}")
    print(f"  {'-'*22} {'-'*7} {'-'*6} {'-'*6} {'-'*8} {'-'*8} {'-'*7} {'-'*7} {'-'*9} {'-'*8}")

    for name, _, _ in variants:
        r = results[name]
        m = r['oos']
        cagr_dd = m['cagr'] / abs(m['max_drawdown']) if m['max_drawdown'] != 0 else 0
        marker = " <-" if "Ref" in name else ""
        print(f"  {name:<22} {m['total_trades']:>7} {r['oos_cross']:>6} {r['oos_cont']:>6} {m['cagr']:>7.1f}% {m['max_drawdown']:>7.1f}% {m['profit_factor']:>6.2f} {m['win_rate']:>6.1f}% {m['expectancy']:>+8.4f}% {cagr_dd:>7.2f}x{marker}")

    print(f"\n  IS ERGEBNISSE (2010-2018):")
    print(f"  {'Variante':<22} {'Trades':>7} {'Cross':>6} {'Cont':>6} {'CAGR':>8} {'MaxDD':>8} {'PF':>7} {'WR':>7} {'Expect':>9} {'CAGR/DD':>8}")
    print(f"  {'-'*22} {'-'*7} {'-'*6} {'-'*6} {'-'*8} {'-'*8} {'-'*7} {'-'*7} {'-'*9} {'-'*8}")

    for name, _, _ in variants:
        r = results[name]
        m = r['is']
        cagr_dd = m['cagr'] / abs(m['max_drawdown']) if m['max_drawdown'] != 0 else 0
        marker = " <-" if "Ref" in name else ""
        print(f"  {name:<22} {m['total_trades']:>7} {r['is_cross']:>6} {r['is_cont']:>6} {m['cagr']:>7.1f}% {m['max_drawdown']:>7.1f}% {m['profit_factor']:>6.2f} {m['win_rate']:>6.1f}% {m['expectancy']:>+8.4f}% {cagr_dd:>7.2f}x{marker}")

    # Stability
    print(f"\n  STABILITAET (OOS/IS Ratio):")
    print(f"  {'Variante':<22} {'CAGR':>9} {'WR':>9} {'PF':>9} {'Avg Stab':>10}")
    print(f"  {'-'*22} {'-'*9} {'-'*9} {'-'*9} {'-'*10}")

    for name, _, _ in variants:
        is_m = results[name]['is']
        oos_m = results[name]['oos']
        cagr_r = oos_m['cagr'] / is_m['cagr'] if is_m['cagr'] != 0 else 0
        wr_r = oos_m['win_rate'] / is_m['win_rate'] if is_m['win_rate'] != 0 else 0
        pf_r = oos_m['profit_factor'] / is_m['profit_factor'] if is_m['profit_factor'] != 0 else 0
        avg = np.mean([cagr_r, wr_r, pf_r])
        marker = " <-" if "Ref" in name else ""
        print(f"  {name:<22} {cagr_r:>8.2f}x {wr_r:>8.2f}x {pf_r:>8.2f}x {avg:>9.2f}x{marker}")

    # Continuation trade quality
    print(f"\n  CONTINUATION TRADE QUALITAET (OOS):")
    print(f"  {'Variante':<22} {'Cont Trades':>12} {'Cont WR':>8} {'Cont PF':>8} {'Cont Avg%':>10}")
    print(f"  {'-'*22} {'-'*12} {'-'*8} {'-'*8} {'-'*10}")

    for name, cont, cd in variants:
        if not cont:
            continue
        # We can't easily separate metrics, but we show the trade count split
        r = results[name]
        oos_m = r['oos']
        cont_pct = r['oos_cont'] / oos_m['total_trades'] * 100 if oos_m['total_trades'] > 0 else 0
        print(f"  {name:<22} {r['oos_cont']:>12} ({cont_pct:>4.1f}% aller Trades)")

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    fig.suptitle('Trend Continuation Test', fontsize=14, fontweight='bold')
    colors = ['#2196F3', '#FF9800', '#4CAF50', '#E91E63']

    for ax_idx, (phase, label) in enumerate([('oos', 'OOS (2019-2025)'), ('is', 'IS (2010-2018)')]):
        ax = axes[ax_idx]
        for i, (name, _, _) in enumerate(variants):
            m = results[name][phase]
            eq = m['equity_df']
            ax.plot(eq['date'], eq['equity'], color=colors[i], linewidth=1.2,
                    label=f"{name} (CAGR {m['cagr']:.1f}%)")
        ax.axhline(y=config.INITIAL_CAPITAL, color='gray', linestyle='--', alpha=0.5)
        ax.set_title(label)
        ax.set_ylabel('Kapital ($)')
        ax.legend(loc='upper left', fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, p: f"${x:,.0f}"))
        ax.tick_params(axis='x', rotation=45)

    plt.tight_layout()
    filepath = Path('results') / 'trend_continuation.png'
    filepath.parent.mkdir(exist_ok=True)
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  Equity Curves gespeichert: {filepath}")

    print("\n" + "=" * 120)
    print("  TEST ABGESCHLOSSEN")
    print("=" * 120)


if __name__ == "__main__":
    main()
