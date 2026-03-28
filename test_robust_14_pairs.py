"""
TEST 14 ROBUSTE PAARE vs 9 ALTE PAARE
======================================
Vergleich der neuen 14 robusten Paare mit den alten 9 robusten Paaren.

Finale Strategie: ALMA(50), RSI(14) [55/45], Momentum(10), WAE
2% Risiko, SL 1.75 ATR, TP 2.0 ATR, Trail 2.0 ATR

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

OLD_14_PAIRS = ['NZDJPY', 'AUDNZD', 'NZDCAD', 'GBPJPY', 'EURCHF',
                'GBPUSD', 'AUDCAD', 'CADJPY', 'CHFJPY', 'GBPNZD',
                'AUDUSD', 'EURGBP', 'EURNZD', 'USDJPY']

NEW_9_STRONG = ['EURUSD', 'EURGBP', 'AUDJPY', 'CHFJPY', 'NZDCAD',
                'EURCAD', 'NZDUSD', 'NZDJPY', 'EURJPY']

NEW_11_ALL = ['EURUSD', 'EURGBP', 'AUDJPY', 'CHFJPY', 'NZDCAD',
              'EURCAD', 'NZDUSD', 'NZDJPY', 'EURJPY',
              'CADCHF', 'EURNZD']

VARIANTS = [
    ('9 Starke (neu)',    NEW_9_STRONG),
    ('11 Alle Rob (neu)', NEW_11_ALL),
    ('14 Alte (falsch)',  OLD_14_PAIRS),
]


def run_strategy(pairs_data: Dict[str, pd.DataFrame],
                  trade_start: str = None, trade_end: str = None) -> tuple:
    """Finale Strategie. Indikatoren auf vollen Daten, Trades in trade_start..trade_end."""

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

    all_dates = sorted(set().union(*[set(df.index.tolist()) for df in prepared_data.values()]))
    trade_start_ts = pd.Timestamp(trade_start) if trade_start else None
    trade_end_ts = pd.Timestamp(trade_end) if trade_end else None
    open_trades: Dict[str, Trade] = {}
    pending_signals: Dict[str, Signal] = {}

    for date in all_dates:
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
                else:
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

        # --- ENTRY: ALMA Cross setzt Richtung, dann warten auf Confirmations ---
        for pair, df in prepared_data.items():
            if pair in open_trades:
                if pair in pending_signals:
                    del pending_signals[pair]
                continue
            if date not in df.index:
                continue
            idx = df.index.get_loc(date)

            baseline_signal = baseline.get_signal(df, idx)
            if baseline_signal != Signal.NEUTRAL:
                pending_signals[pair] = baseline_signal

            if pair not in pending_signals:
                continue

            direction = pending_signals[pair]

            trend = baseline.get_trend(df, idx)
            if trend != direction:
                del pending_signals[pair]
                continue

            # Nur in der Trade-Periode tatsaechlich Trades oeffnen
            if trade_start_ts and date < trade_start_ts:
                continue
            if trade_end_ts and date > trade_end_ts:
                continue

            if date.dayofweek == 4:
                continue

            rsi_val = df['rsi'].iloc[idx]
            if pd.isna(rsi_val):
                continue
            if direction == Signal.LONG and rsi_val <= RSI_LONG_THRESHOLD:
                continue
            if direction == Signal.SHORT and rsi_val >= RSI_SHORT_THRESHOLD:
                continue

            mom_val = df['momentum'].iloc[idx]
            if pd.isna(mom_val):
                continue
            if direction == Signal.LONG and mom_val <= 0:
                continue
            if direction == Signal.SHORT and mom_val >= 0:
                continue

            if not volume.has_volume(df, idx):
                continue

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

            if direction == Signal.LONG:
                sl = close_price - (atr * SL_ATR)
            else:
                sl = close_price + (atr * SL_ATR)

            open_trades[pair] = Trade(
                pair=pair,
                entry_date=date,
                entry_price=close_price,
                direction=direction,
                initial_sl=sl,
                atr_at_entry=atr
            )
            del pending_signals[pair]

        equity_curve.append({'date': date, 'equity': capital})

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
    print("  KORRIGIERTE PAAR-AUSWAHL (Wilder's RMA + Weekend-Filter)")
    print("=" * 120)
    print(f"  ALMA(50) + RSI(14) [55/45] + Momentum(10) + WAE | 2% Risiko | SL 1.75 ATR | TP 2.0 ATR | Trail 2.0 ATR")
    print(f"  IS: {IS_START} bis {IS_END}  |  OOS: {OOS_START} bis {OOS_END}")
    print("=" * 120)

    # Load data
    print("\n[1] Lade Daten...")
    all_data = load_all_pairs('data')

    results = {}
    step = 2
    for name, pair_list in VARIANTS:
        fx_pairs = {k: v for k, v in all_data.items() if k in pair_list}

        print(f"\n[{step}] {name} IS ({len(fx_pairs)} Paare)...")
        is_t, is_e, is_c = run_strategy(fx_pairs, trade_start=IS_START, trade_end=IS_END)
        is_m = calc_metrics(is_t, is_e, is_c)
        print(f"  {len(is_t)} Trades, ${is_c:,.0f}")

        print(f"[{step+1}] {name} OOS ({len(fx_pairs)} Paare)...")
        oos_t, oos_e, oos_c = run_strategy(fx_pairs, trade_start=OOS_START, trade_end=OOS_END)
        oos_m = calc_metrics(oos_t, oos_e, oos_c)
        print(f"  {len(oos_t)} Trades, ${oos_c:,.0f}")

        results[name] = {'is': is_m, 'oos': oos_m, 'is_trades': is_t, 'oos_trades': oos_t}
        step += 2

    # ================================================================
    # RESULTS
    # ================================================================
    print("\n" + "=" * 120)
    print("  ERGEBNISSE")
    print("=" * 120)

    print(f"\n  OOS (2019-2025):")
    print(f"  {'Variante':<20} {'Trades':>7} {'CAGR':>8} {'MaxDD':>8} {'PF':>7} {'WR':>7} {'AvgR':>8} {'Expect':>9} {'Return':>9} {'CAGR/DD':>8}")
    print(f"  {'-'*20} {'-'*7} {'-'*8} {'-'*8} {'-'*7} {'-'*7} {'-'*8} {'-'*9} {'-'*9} {'-'*8}")
    for name, _ in VARIANTS:
        m = results[name]['oos']
        cagr_dd = m['cagr'] / abs(m['max_drawdown']) if m['max_drawdown'] != 0 else 0
        print(f"  {name:<20} {m['total_trades']:>7} {m['cagr']:>7.1f}% {m['max_drawdown']:>7.1f}% {m['profit_factor']:>6.2f} {m['win_rate']:>6.1f}% {m['avg_r']:>+7.4f} {m['expectancy']:>+8.4f}% {m['total_return']:>+8.1f}% {cagr_dd:>7.2f}x")

    print(f"\n  IS (2010-2018):")
    print(f"  {'Variante':<20} {'Trades':>7} {'CAGR':>8} {'MaxDD':>8} {'PF':>7} {'WR':>7} {'AvgR':>8} {'Expect':>9} {'Return':>9} {'CAGR/DD':>8}")
    print(f"  {'-'*20} {'-'*7} {'-'*8} {'-'*8} {'-'*7} {'-'*7} {'-'*8} {'-'*9} {'-'*9} {'-'*8}")
    for name, _ in VARIANTS:
        m = results[name]['is']
        cagr_dd = m['cagr'] / abs(m['max_drawdown']) if m['max_drawdown'] != 0 else 0
        print(f"  {name:<20} {m['total_trades']:>7} {m['cagr']:>7.1f}% {m['max_drawdown']:>7.1f}% {m['profit_factor']:>6.2f} {m['win_rate']:>6.1f}% {m['avg_r']:>+7.4f} {m['expectancy']:>+8.4f}% {m['total_return']:>+8.1f}% {cagr_dd:>7.2f}x")

    # Stability
    print(f"\n  STABILITAET (OOS/IS Ratio):")
    print(f"  {'Variante':<20} {'CAGR':>9} {'WR':>9} {'PF':>9} {'Avg Stab':>10}")
    print(f"  {'-'*20} {'-'*9} {'-'*9} {'-'*9} {'-'*10}")
    for name, _ in VARIANTS:
        is_m = results[name]['is']
        oos_m = results[name]['oos']
        cagr_r = oos_m['cagr'] / is_m['cagr'] if is_m['cagr'] != 0 else 0
        wr_r = oos_m['win_rate'] / is_m['win_rate'] if is_m['win_rate'] != 0 else 0
        pf_r = oos_m['profit_factor'] / is_m['profit_factor'] if is_m['profit_factor'] != 0 else 0
        avg = np.mean([cagr_r, wr_r, pf_r])
        print(f"  {name:<20} {cagr_r:>8.2f}x {wr_r:>8.2f}x {pf_r:>8.2f}x {avg:>9.2f}x")

    # Exit breakdown
    print(f"\n  EXIT VERTEILUNG (OOS):")
    print(f"  {'Variante':<20} {'SL Exits':>9} {'SL %':>7} {'Trail':>7} {'Trail %':>8} {'SL Avg':>8} {'Tr Avg':>8}")
    print(f"  {'-'*20} {'-'*9} {'-'*7} {'-'*7} {'-'*8} {'-'*8} {'-'*8}")
    for name, _ in VARIANTS:
        trades = results[name]['oos_trades']
        sl_trades = [t for t in trades if t.exit_reason == 'stop_loss']
        tr_trades = [t for t in trades if t.exit_reason == 'trailing_stop']
        total = len(trades)
        sl_pct = len(sl_trades) / total * 100 if total > 0 else 0
        tr_pct = len(tr_trades) / total * 100 if total > 0 else 0
        sl_avg = np.mean([t.total_pnl_percent * 100 for t in sl_trades]) if sl_trades else 0
        tr_avg = np.mean([t.total_pnl_percent * 100 for t in tr_trades]) if tr_trades else 0
        print(f"  {name:<20} {len(sl_trades):>9} {sl_pct:>6.1f}% {len(tr_trades):>7} {tr_pct:>7.1f}% {sl_avg:>+7.2f}% {tr_avg:>+7.2f}%")

    # Pair list
    print(f"\n  9 STARKE ROBUSTE PAARE (korrigierte Berechnung):")
    print(f"  {', '.join(sorted(NEW_9_STRONG))}")
    print(f"\n  11 ALLE ROBUSTEN (+ grenzwertige):")
    print(f"  {', '.join(sorted(NEW_11_ALL))}")
    print(f"\n  ALTE 14 (falsche ATR/RSI Berechnung):")
    print(f"  {', '.join(sorted(OLD_14_PAIRS))}")

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    fig.suptitle('Korrigierte Paar-Auswahl: 9 Starke vs 11 Alle vs 14 Alte', fontsize=14, fontweight='bold')
    colors = ['#4CAF50', '#2196F3', '#FF5722']

    for ax_idx, (phase, label) in enumerate([('oos', 'OOS (2019-2025)'), ('is', 'IS (2010-2018)')]):
        ax = axes[ax_idx]
        for i, (name, _) in enumerate(VARIANTS):
            m = results[name][phase]
            eq = m['equity_df']
            ax.plot(eq['date'], eq['equity'], color=colors[i], linewidth=1.5,
                    label=f"{name} (CAGR {m['cagr']:.1f}%, DD {m['max_drawdown']:.1f}%)")
        ax.axhline(y=config.INITIAL_CAPITAL, color='gray', linestyle='--', alpha=0.5)
        ax.set_title(label)
        ax.set_ylabel('Kapital ($)')
        ax.legend(loc='upper left', fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, p: f"${x:,.0f}"))
        ax.tick_params(axis='x', rotation=45)

    plt.tight_layout()
    filepath = Path('results') / 'robust_corrected_comparison.png'
    filepath.parent.mkdir(exist_ok=True)
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  Equity Curves gespeichert: {filepath}")

    print("\n" + "=" * 120)
    print("  TEST ABGESCHLOSSEN")
    print("=" * 120)


if __name__ == "__main__":
    main()
