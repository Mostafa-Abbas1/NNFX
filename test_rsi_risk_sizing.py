"""
RSI RISK SIZING TEST
=====================
Teste 1.5%, 2.0%, 3.0% Risiko pro Trade auf 9 robusten Paaren.
Jeweils mit und ohne Momentum(10) C2.

6 Varianten:
  1. 9R 1.5% ohne Mom (Referenz)
  2. 9R 1.5% + Mom
  3. 9R 2.0% ohne Mom
  4. 9R 2.0% + Mom
  5. 9R 3.0% ohne Mom
  6. 9R 3.0% + Mom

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

ROBUST_PAIRS = ['NZDJPY', 'AUDNZD', 'NZDCAD', 'NZDUSD', 'AUDJPY',
                'USDCHF', 'CADJPY', 'AUDUSD', 'GBPCHF']


def run_rsi_risk(pairs_data: Dict[str, pd.DataFrame], risk_pct: float, use_momentum: bool) -> tuple:
    """RSI-Strategie mit variablem Risiko und optionalem Momentum C2."""

    cfg = STRATEGY_CONFIG
    partial_close_pct = 0.5
    initial_capital = config.INITIAL_CAPITAL

    baseline = BASELINES['alma'](period=cfg['baseline']['period'])
    volume = VOLUME_INDICATORS['wae']()

    prepared_data = {}
    for pair, df in pairs_data.items():
        df = df.copy()
        df['atr'] = calculate_atr(df, config.ATR_PERIOD)
        df = baseline.calculate(df)
        df = volume.calculate(df)
        df['rsi'] = calculate_rsi(df['close'], RSI_PERIOD)
        if use_momentum:
            df['momentum'] = df['close'] - df['close'].shift(MOMENTUM_PERIOD)
        prepared_data[pair] = df

    trades: List[Trade] = []
    equity_curve = []
    capital = initial_capital

    all_dates = sorted(set().union(*[set(df.index.tolist()) for df in prepared_data.values()]))
    open_trades: Dict[str, Trade] = {}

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
                        _close_trade(trade, date, trade.current_sl, "stop_loss", risk_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue
                    tp_level = trade.entry_price + (trade.atr_at_entry * cfg['partial_tp_atr'])
                    if high >= tp_level:
                        sl_dist = abs(trade.entry_price - trade.initial_sl)
                        profit_dist = tp_level - trade.entry_price
                        r_mult = profit_dist / sl_dist if sl_dist > 0 else 0
                        trade.partial_pnl_percent = (risk_pct * r_mult) * partial_close_pct
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL
                        new_trailing_sl = close - (current_atr * cfg['trailing_sl_atr'])
                        if new_trailing_sl > trade.current_sl:
                            trade.current_sl = new_trailing_sl
                else:
                    if high >= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, "stop_loss", risk_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue
                    tp_level = trade.entry_price - (trade.atr_at_entry * cfg['partial_tp_atr'])
                    if low <= tp_level:
                        sl_dist = abs(trade.entry_price - trade.initial_sl)
                        profit_dist = trade.entry_price - tp_level
                        r_mult = profit_dist / sl_dist if sl_dist > 0 else 0
                        trade.partial_pnl_percent = (risk_pct * r_mult) * partial_close_pct
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL
                        new_trailing_sl = close + (current_atr * cfg['trailing_sl_atr'])
                        if new_trailing_sl < trade.current_sl:
                            trade.current_sl = new_trailing_sl

            elif trade.state == TradeState.PARTIAL:
                if trade.direction == Signal.LONG:
                    if low <= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, "trailing_stop", risk_pct, partial_close_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue
                    new_trailing_sl = close - (current_atr * cfg['trailing_sl_atr'])
                    if new_trailing_sl > trade.current_sl:
                        trade.current_sl = new_trailing_sl
                else:
                    if high >= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, "trailing_stop", risk_pct, partial_close_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue
                    new_trailing_sl = close + (current_atr * cfg['trailing_sl_atr'])
                    if new_trailing_sl < trade.current_sl:
                        trade.current_sl = new_trailing_sl

        for pair, df in prepared_data.items():
            if pair in open_trades:
                continue
            if date not in df.index:
                continue

            idx = df.index.get_loc(date)
            if idx < 50:
                continue

            if cfg.get('skip_friday_signals', False) and date.dayofweek == 4:
                continue

            baseline_signal = baseline.get_signal(df, idx)
            if baseline_signal == Signal.NEUTRAL:
                continue

            rsi_val = df['rsi'].iloc[idx]
            if pd.isna(rsi_val):
                continue
            if baseline_signal == Signal.LONG and rsi_val <= RSI_LONG_THRESHOLD:
                continue
            if baseline_signal == Signal.SHORT and rsi_val >= RSI_SHORT_THRESHOLD:
                continue

            if not volume.has_volume(df, idx):
                continue

            # Momentum C2
            if use_momentum:
                mom = df['momentum'].iloc[idx]
                if pd.isna(mom):
                    continue
                if baseline_signal == Signal.LONG and mom <= 0:
                    continue
                if baseline_signal == Signal.SHORT and mom >= 0:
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

            if baseline_signal == Signal.LONG:
                sl = close_price - (atr * cfg['sl_atr'])
            else:
                sl = close_price + (atr * cfg['sl_atr'])

            open_trades[pair] = Trade(
                pair=pair, entry_date=date, entry_price=close_price,
                direction=baseline_signal, initial_sl=sl, atr_at_entry=atr
            )

        equity_curve.append({'date': date, 'equity': capital})

    for pair, trade in open_trades.items():
        df = prepared_data[pair]
        final_price = df['close'].iloc[-1]
        final_date = df.index[-1]
        if trade.state == TradeState.OPEN:
            _close_trade(trade, final_date, final_price, "end_of_data", risk_pct)
        else:
            _close_remaining(trade, final_date, final_price, "end_of_data", risk_pct, partial_close_pct)
        capital += capital * trade.total_pnl_percent
        trades.append(trade)

    return trades, equity_curve, capital


def main():
    cfg = STRATEGY_CONFIG

    print("\n" + "=" * 120)
    print("  RSI RISK SIZING: 1.5% vs 2.0% vs 3.0% auf 9 robusten Paaren")
    print("=" * 120)
    print(f"  IS: {IS_START} bis {IS_END}  |  OOS: {OOS_START} bis {OOS_END}")
    print(f"  Strategie: ALMA(50) + RSI(14) [55/45] + WAE +/- Momentum(10)")
    print(f"  Exit: SL {cfg['sl_atr']} ATR | TP {cfg['partial_tp_atr']} ATR (50%) | Trail {cfg['trailing_sl_atr']} ATR")
    print(f"  Paare: {', '.join(ROBUST_PAIRS)}")
    print("=" * 120)

    # Load
    print("\n[1] Lade Daten...")
    pairs_data = load_all_pairs('data')
    fx_pairs = {k: v for k, v in pairs_data.items()
                if k not in ['BTCUSD', 'ETHUSD', 'BRENTCMDUSD']
                and k not in cfg['excluded_pairs']
                and k in ROBUST_PAIRS}
    print(f"  {len(fx_pairs)} Paare")

    # Split
    print("[2] Teile Daten...")
    is_pairs = {}
    oos_pairs = {}
    for pair, df in fx_pairs.items():
        is_df = filter_date_range(df, IS_START, IS_END)
        oos_df = filter_date_range(df, OOS_START, OOS_END)
        if len(is_df) > 50: is_pairs[pair] = is_df
        if len(oos_df) > 50: oos_pairs[pair] = oos_df
    print(f"  IS: {len(is_pairs)} | OOS: {len(oos_pairs)}")

    # 6 Varianten testen
    test_configs = [
        ('1.5% ohne Mom', 0.015, False),
        ('1.5% + Mom',    0.015, True),
        ('2.0% ohne Mom', 0.020, False),
        ('2.0% + Mom',    0.020, True),
        ('3.0% ohne Mom', 0.030, False),
        ('3.0% + Mom',    0.030, True),
    ]

    results = {}
    for i, (name, risk, mom) in enumerate(test_configs):
        print(f"\n[{i*2+3}] {name} IS...")
        is_t, is_e, is_c = run_rsi_risk(is_pairs, risk, mom)
        print(f"  {len(is_t)} Trades, ${is_c:,.0f}")

        print(f"[{i*2+4}] {name} OOS...")
        oos_t, oos_e, oos_c = run_rsi_risk(oos_pairs, risk, mom)
        print(f"  {len(oos_t)} Trades, ${oos_c:,.0f}")

        results[name] = (calc_metrics(is_t, is_e, is_c), calc_metrics(oos_t, oos_e, oos_c))

    # Ergebnisse
    def ratio(oos, is_val):
        if is_val == 0 or np.isinf(is_val): return 0
        return oos / is_val

    print("\n" + "=" * 120)
    print("  OOS ERGEBNISSE (2019-2025)")
    print("=" * 120)
    print(f"\n  {'Variante':<18} {'Trades':>7} {'CAGR':>7} {'MaxDD':>8} {'PF':>6} {'WR':>7} {'AvgR':>8} {'Expect':>9} {'Return':>9} {'AvgWin':>8} {'AvgLos':>8}")
    print(f"  {'-'*18} {'-'*7} {'-'*7} {'-'*8} {'-'*6} {'-'*7} {'-'*8} {'-'*9} {'-'*9} {'-'*8} {'-'*8}")

    for name, (is_m, oos_m) in results.items():
        print(f"  {name:<18} {oos_m['total_trades']:>7} {oos_m['cagr']:>6.1f}% {oos_m['max_drawdown']:>7.1f}% {oos_m['profit_factor']:>6.2f} {oos_m['win_rate']:>6.1f}% {oos_m['avg_r']:>+7.4f} {oos_m['expectancy']:>+8.4f}% {oos_m['total_return']:>+8.1f}% {oos_m['avg_win']:>+7.2f}% {oos_m['avg_loss']:>+7.2f}%")

    print(f"\n  IS ERGEBNISSE (2010-2018):")
    print(f"  {'Variante':<18} {'Trades':>7} {'CAGR':>7} {'MaxDD':>8} {'PF':>6} {'WR':>7} {'AvgR':>8} {'Expect':>9} {'Return':>9} {'AvgWin':>8} {'AvgLos':>8}")
    print(f"  {'-'*18} {'-'*7} {'-'*7} {'-'*8} {'-'*6} {'-'*7} {'-'*8} {'-'*9} {'-'*9} {'-'*8} {'-'*8}")

    for name, (is_m, oos_m) in results.items():
        print(f"  {name:<18} {is_m['total_trades']:>7} {is_m['cagr']:>6.1f}% {is_m['max_drawdown']:>7.1f}% {is_m['profit_factor']:>6.2f} {is_m['win_rate']:>6.1f}% {is_m['avg_r']:>+7.4f} {is_m['expectancy']:>+8.4f}% {is_m['total_return']:>+8.1f}% {is_m['avg_win']:>+7.2f}% {is_m['avg_loss']:>+7.2f}%")

    # Stabilitaet
    print(f"\n  STABILITAET (OOS/IS Ratio):")
    print(f"  {'Variante':<18} {'CAGR':>8} {'WR':>8} {'PF':>8} {'Avg Stab':>10}")
    print(f"  {'-'*18} {'-'*8} {'-'*8} {'-'*8} {'-'*10}")

    for name, (is_m, oos_m) in results.items():
        r_cagr = ratio(oos_m['cagr'], is_m['cagr'])
        r_wr = ratio(oos_m['win_rate'], is_m['win_rate'])
        r_pf = ratio(oos_m['profit_factor'], is_m['profit_factor'])
        avg = np.mean([r_cagr, r_wr, r_pf])
        print(f"  {name:<18} {r_cagr:>7.2f}x {r_wr:>7.2f}x {r_pf:>7.2f}x {avg:>9.2f}x")

    # Risiko-Rendite Zusammenfassung
    print(f"\n  RISIKO-RENDITE ZUSAMMENFASSUNG (OOS):")
    print(f"  {'Variante':<18} {'CAGR':>7} {'MaxDD':>8} {'CAGR/DD':>8} {'PF':>6} {'Return':>9}")
    print(f"  {'-'*18} {'-'*7} {'-'*8} {'-'*8} {'-'*6} {'-'*9}")

    for name, (is_m, oos_m) in results.items():
        cagr_dd = abs(oos_m['cagr'] / oos_m['max_drawdown']) if oos_m['max_drawdown'] != 0 else 0
        print(f"  {name:<18} {oos_m['cagr']:>6.1f}% {oos_m['max_drawdown']:>7.1f}% {cagr_dd:>7.2f}x {oos_m['profit_factor']:>6.2f} {oos_m['total_return']:>+8.1f}%")

    # Plot
    fig, axes = plt.subplots(3, 2, figsize=(16, 14))
    fig.suptitle('Risk Sizing: 1.5% vs 2.0% vs 3.0% (9 Robuste Paare, OOS)', fontsize=14, fontweight='bold')

    colors = ['#2196F3', '#4CAF50', '#FF9800', '#E91E63', '#9C27B0', '#00BCD4']
    for i, (name, (is_m, oos_m)) in enumerate(results.items()):
        ax = axes[i // 2][i % 2]
        eq = oos_m['equity_df']
        ax.plot(eq['date'], eq['equity'], color=colors[i], linewidth=1.0)
        ax.fill_between(eq['date'], config.INITIAL_CAPITAL, eq['equity'], alpha=0.1, color=colors[i])
        ax.axhline(y=config.INITIAL_CAPITAL, color='gray', linestyle='--', alpha=0.5)
        ax.set_title(f"{name} (OOS)\nReturn: {oos_m['total_return']:.1f}% | CAGR: {oos_m['cagr']:.1f}% | "
                     f"DD: {oos_m['max_drawdown']:.1f}% | PF: {oos_m['profit_factor']:.2f}", fontsize=9)
        ax.set_ylabel('Kapital ($)')
        ax.grid(True, alpha=0.3)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, p: f"${x:,.0f}"))
        ax.tick_params(axis='x', rotation=45)

    plt.tight_layout()
    filepath = Path('results') / 'rsi_risk_sizing.png'
    filepath.parent.mkdir(exist_ok=True)
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  Equity Curves gespeichert: {filepath}")

    print("\n" + "=" * 120)
    print("  TEST ABGESCHLOSSEN")
    print("=" * 120)


if __name__ == "__main__":
    main()
