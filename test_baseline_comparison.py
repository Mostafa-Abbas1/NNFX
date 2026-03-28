"""
BASELINE VERGLEICH
==================
Teste 7 verschiedene Baselines mit der aktuellen Strategie-Konfiguration.

Baselines:
  1. ALMA(50)      - Arnaud Legoux MA (aktuelle Basis)
  2. HMA(20)       - Hull Moving Average
  3. Kijun-Sen(26) - Ichimoku Baseline
  4. McGinley(14)  - McGinley Dynamic
  5. EMA(50)       - Exponential MA
  6. SMA(50)       - Simple MA
  7. KAMA(10)      - Kaufman Adaptive MA

Strategie: RSI(14) C1, Momentum(10) C2, WAE, 2% Risiko, SL 1.75 ATR
Paare: 9 Robuste (NZDJPY, AUDNZD, NZDCAD, NZDUSD, AUDJPY, USDCHF, CADJPY, AUDUSD, GBPCHF)
IS: 2010-2018 | OOS: 2019-2025
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np
from typing import Dict, List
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

ROBUST_PAIRS = ['NZDJPY', 'AUDNZD', 'NZDCAD', 'NZDUSD', 'AUDJPY',
                'USDCHF', 'CADJPY', 'AUDUSD', 'GBPCHF']

# Baseline configs: (key, display_name, kwargs)
BASELINE_CONFIGS = [
    ('alma',      'ALMA(50)',       {'period': 50}),
    ('hma',       'HMA(20)',        {'period': 20}),
    ('kijun_sen', 'Kijun(26)',      {'period': 26}),
    ('mcginley',  'McGinley(14)',   {'period': 14}),
    ('ema',       'EMA(50)',        {'period': 50}),
    ('sma',       'SMA(50)',        {'period': 50}),
    ('kama',      'KAMA(10)',       {'period': 10}),
]


def run_baseline_test(pairs_data: Dict[str, pd.DataFrame], baseline_key: str,
                      baseline_kwargs: dict) -> tuple:
    """Strategie mit variabler Baseline."""

    cfg = STRATEGY_CONFIG
    partial_close_pct = 0.5
    initial_capital = config.INITIAL_CAPITAL

    baseline = BASELINES[baseline_key](**baseline_kwargs)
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

    all_dates = sorted(set().union(*[set(df.index.tolist()) for df in prepared_data.values()]))
    open_trades: Dict[str, Trade] = {}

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

            if trade.state == TradeState.OPEN:
                if trade.direction == Signal.LONG:
                    if low <= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, "stop_loss", RISK_PCT)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue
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
                        del open_trades[pair]
                        continue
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

            elif trade.state == TradeState.PARTIAL:
                if trade.direction == Signal.LONG:
                    if low <= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, "trailing_stop", RISK_PCT, partial_close_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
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

            # 1. Baseline Cross
            baseline_signal = baseline.get_signal(df, idx)
            if baseline_signal == Signal.NEUTRAL:
                continue

            # 2. RSI C1
            rsi_val = df['rsi'].iloc[idx]
            if pd.isna(rsi_val):
                continue
            if baseline_signal == Signal.LONG and rsi_val <= RSI_LONG_THRESHOLD:
                continue
            if baseline_signal == Signal.SHORT and rsi_val >= RSI_SHORT_THRESHOLD:
                continue

            # 3. Momentum C2
            mom_val = df['momentum'].iloc[idx]
            if pd.isna(mom_val):
                continue
            if baseline_signal == Signal.LONG and mom_val <= 0:
                continue
            if baseline_signal == Signal.SHORT and mom_val >= 0:
                continue

            # 4. WAE Volume
            if not volume.has_volume(df, idx):
                continue

            # 5. Baseline Distance
            close_price = df['close'].iloc[idx]
            atr = df['atr'].iloc[idx]
            if pd.isna(atr) or atr <= 0:
                continue

            baseline_value = baseline.get_baseline_value(df, idx)
            if pd.isna(baseline_value):
                continue

            distance_atr = abs(close_price - baseline_value) / atr
            if distance_atr > cfg['max_baseline_distance_atr']:
                continue

            # Open trade
            if baseline_signal == Signal.LONG:
                sl = close_price - (atr * SL_ATR)
            else:
                sl = close_price + (atr * SL_ATR)

            open_trades[pair] = Trade(
                pair=pair,
                entry_date=date,
                entry_price=close_price,
                direction=baseline_signal,
                initial_sl=sl,
                atr_at_entry=atr
            )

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

    return trades, equity_curve, capital


def main():
    print("=" * 120)
    print("  BASELINE VERGLEICH: 7 Baselines mit aktueller Strategie")
    print("=" * 120)
    print(f"  Strategie: RSI(14) [55/45] C1, Momentum(10) C2, WAE, 2% Risiko, SL {SL_ATR} ATR")
    print(f"  IS: {IS_START} bis {IS_END}  |  OOS: {OOS_START} bis {OOS_END}")
    print(f"  Paare: {', '.join(ROBUST_PAIRS)}")
    print("=" * 120)

    # Load data
    print("\n[1] Lade Daten...")
    all_data = load_all_pairs('data')
    fx_pairs = {k: v for k, v in all_data.items()
                if k in ROBUST_PAIRS}
    print(f"  {len(fx_pairs)} Paare geladen")

    # Split IS/OOS
    print("[2] Teile Daten...")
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

    # Test all baselines
    results = {}
    step = 3
    for key, name, kwargs in BASELINE_CONFIGS:
        print(f"\n[{step}] {name} IS...")
        is_t, is_e, is_c = run_baseline_test(is_pairs, key, kwargs)
        print(f"  {len(is_t)} Trades, ${is_c:,.0f}")

        print(f"[{step+1}] {name} OOS...")
        oos_t, oos_e, oos_c = run_baseline_test(oos_pairs, key, kwargs)
        print(f"  {len(oos_t)} Trades, ${oos_c:,.0f}")

        is_m = calc_metrics(is_t, is_e, is_c)
        oos_m = calc_metrics(oos_t, oos_e, oos_c)
        results[name] = {'is': is_m, 'oos': oos_m}
        step += 2

    # ================================================================
    # RESULTS
    # ================================================================
    ref_name = 'ALMA(50)'

    # OOS Results
    print("\n" + "=" * 120)
    print("  OOS ERGEBNISSE (2019-2025)")
    print("=" * 120)
    print(f"\n  {'Baseline':<16} {'Trades':>7} {'CAGR':>8} {'MaxDD':>8} {'PF':>7} {'WR':>7} {'AvgR':>8} {'Expect':>9} {'Return':>9} {'RRR':>6}")
    print(f"  {'-'*16} {'-'*7} {'-'*8} {'-'*8} {'-'*7} {'-'*7} {'-'*8} {'-'*9} {'-'*9} {'-'*6}")

    for name in [c[1] for c in BASELINE_CONFIGS]:
        m = results[name]['oos']
        marker = " <-" if name == ref_name else ""
        avg_win = m['avg_win']
        avg_loss = abs(m['avg_loss']) if m['avg_loss'] != 0 else 1
        rrr = avg_win / avg_loss if avg_loss > 0 else 0
        print(f"  {name:<16} {m['total_trades']:>7} {m['cagr']:>7.1f}% {m['max_drawdown']:>7.1f}% {m['profit_factor']:>6.2f} {m['win_rate']:>6.1f}% {m['avg_r']:>+7.4f} {m['expectancy']:>+8.4f}% {m['total_return']:>+8.1f}% {rrr:>5.2f}{marker}")

    # IS Results
    print(f"\n  IS ERGEBNISSE (2010-2018):")
    print(f"  {'Baseline':<16} {'Trades':>7} {'CAGR':>8} {'MaxDD':>8} {'PF':>7} {'WR':>7} {'AvgR':>8} {'Expect':>9} {'Return':>9} {'RRR':>6}")
    print(f"  {'-'*16} {'-'*7} {'-'*8} {'-'*8} {'-'*7} {'-'*7} {'-'*8} {'-'*9} {'-'*9} {'-'*6}")

    for name in [c[1] for c in BASELINE_CONFIGS]:
        m = results[name]['is']
        marker = " <-" if name == ref_name else ""
        avg_win = m['avg_win']
        avg_loss = abs(m['avg_loss']) if m['avg_loss'] != 0 else 1
        rrr = avg_win / avg_loss if avg_loss > 0 else 0
        print(f"  {name:<16} {m['total_trades']:>7} {m['cagr']:>7.1f}% {m['max_drawdown']:>7.1f}% {m['profit_factor']:>6.2f} {m['win_rate']:>6.1f}% {m['avg_r']:>+7.4f} {m['expectancy']:>+8.4f}% {m['total_return']:>+8.1f}% {rrr:>5.2f}{marker}")

    # Stability
    print(f"\n  STABILITAET (OOS/IS Ratio):")
    print(f"  {'Baseline':<16} {'CAGR':>9} {'WR':>9} {'PF':>9} {'Avg Stab':>10} {'Bewertung':>12}")
    print(f"  {'-'*16} {'-'*9} {'-'*9} {'-'*9} {'-'*10} {'-'*12}")

    stab_data = []
    for name in [c[1] for c in BASELINE_CONFIGS]:
        is_m = results[name]['is']
        oos_m = results[name]['oos']

        def ratio(oos, is_val):
            if is_val == 0 or np.isinf(is_val):
                return 0
            return oos / is_val

        cagr_r = ratio(oos_m['cagr'], is_m['cagr'])
        wr_r = ratio(oos_m['win_rate'], is_m['win_rate'])
        pf_r = ratio(oos_m['profit_factor'], is_m['profit_factor'])
        avg_stab = np.mean([cagr_r, wr_r, pf_r])

        if avg_stab >= 0.85:
            bewertung = "STABIL"
        elif avg_stab >= 0.65:
            bewertung = "AKZEPTABEL"
        else:
            bewertung = "INSTABIL"

        marker = " <-" if name == ref_name else ""
        print(f"  {name:<16} {cagr_r:>8.2f}x {wr_r:>8.2f}x {pf_r:>8.2f}x {avg_stab:>9.2f}x {bewertung:>12}{marker}")
        stab_data.append((name, avg_stab, oos_m['cagr'], oos_m['max_drawdown'], oos_m['profit_factor']))

    # CAGR/DD Ratio
    print(f"\n  RISIKO-RENDITE (OOS):")
    print(f"  {'Baseline':<16} {'CAGR':>8} {'MaxDD':>8} {'CAGR/DD':>9} {'PF':>7} {'Stab':>8}")
    print(f"  {'-'*16} {'-'*8} {'-'*8} {'-'*9} {'-'*7} {'-'*8}")

    for name, stab, cagr, dd, pf in sorted(stab_data, key=lambda x: (x[2] / abs(x[3]) if x[3] != 0 else 0), reverse=True):
        cagr_dd = cagr / abs(dd) if dd != 0 else 0
        marker = " <-" if name == ref_name else ""
        print(f"  {name:<16} {cagr:>7.1f}% {dd:>7.1f}% {cagr_dd:>8.2f}x {pf:>6.2f} {stab:>7.2f}x{marker}")

    # Ranking
    print(f"\n  GESAMTRANKING (sortiert nach Avg Stabilitaet):")
    print(f"  {'Rang':<6} {'Baseline':<16} {'Stab':>8} {'OOS CAGR':>10} {'OOS DD':>8} {'OOS PF':>8}")
    print(f"  {'-'*6} {'-'*16} {'-'*8} {'-'*10} {'-'*8} {'-'*8}")

    for i, (name, stab, cagr, dd, pf) in enumerate(sorted(stab_data, key=lambda x: x[1], reverse=True), 1):
        marker = " <-" if name == ref_name else ""
        print(f"  #{i:<5} {name:<16} {stab:>7.2f}x {cagr:>9.1f}% {dd:>7.1f}% {pf:>7.2f}{marker}")

    # Plot
    fig, axes = plt.subplots(2, 1, figsize=(16, 10))
    fig.suptitle('Baseline Vergleich: Equity Curves (OOS 2019-2025)', fontsize=14, fontweight='bold')

    colors = ['#2196F3', '#FF9800', '#4CAF50', '#E91E63', '#9C27B0', '#795548', '#00BCD4']

    for ax_idx, (phase, phase_label) in enumerate([('oos', 'OOS (2019-2025)'), ('is', 'IS (2010-2018)')]):
        ax = axes[ax_idx]
        for i, (key, name, kwargs) in enumerate(BASELINE_CONFIGS):
            m = results[name][phase]
            eq = m['equity_df']
            ax.plot(eq['date'], eq['equity'], color=colors[i], linewidth=1.2,
                    label=f"{name} (CAGR {m['cagr']:.1f}%, PF {m['profit_factor']:.2f})")

        ax.axhline(y=config.INITIAL_CAPITAL, color='gray', linestyle='--', alpha=0.5)
        ax.set_title(phase_label)
        ax.set_ylabel('Kapital ($)')
        ax.legend(loc='upper left', fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, p: f"${x:,.0f}"))
        ax.tick_params(axis='x', rotation=45)

    plt.tight_layout()
    filepath = Path('results') / 'baseline_comparison.png'
    filepath.parent.mkdir(exist_ok=True)
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  Equity Curves gespeichert: {filepath}")

    print("\n" + "=" * 120)
    print("  TEST ABGESCHLOSSEN")
    print("=" * 120)


if __name__ == "__main__":
    main()
