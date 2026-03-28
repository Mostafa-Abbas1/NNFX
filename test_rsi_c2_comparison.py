"""
RSI + C2 CONFIRMATION TEST
============================
Teste verschiedene C2-Indikatoren als zusaetzliche Bestaetigung zur RSI C1.

C1: RSI(14) [55/45] (unveraendert)
C2 Varianten:
  1. KEINE C2 (Referenz)
  2. CCI(20) > 0 / < 0
  3. ADX(14) > 25 (Trendstaerke)
  4. Fisher Transform(10) > 0 / < 0
  5. Stochastic RSI(14) > 50 / < 50
  6. Momentum(10) > 0 / < 0

Alle auf 21 Paare, IS/OOS.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np
from typing import Dict, List, Callable, Optional
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from data.loader import load_all_pairs, filter_date_range
from indicators.base import Signal, calculate_atr, calculate_rsi
from indicators.baselines import BASELINES
from indicators.volume import VOLUME_INDICATORS
from indicators.confirmations import CONFIRMATIONS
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


# ============================================================================
# C2 INDIKATOREN - Berechnung und Signal-Logik
# ============================================================================

def calc_cci(df, period=20):
    """CCI(20) berechnen."""
    tp = (df['high'] + df['low'] + df['close']) / 3
    sma_tp = tp.rolling(window=period).mean()
    mean_dev = tp.rolling(window=period).apply(lambda x: np.mean(np.abs(x - x.mean())), raw=True)
    df['cci'] = (tp - sma_tp) / (0.015 * mean_dev)
    return df


def calc_adx(df, period=14):
    """ADX(14) berechnen."""
    adx_ind = CONFIRMATIONS['adx'](period=period, threshold=25)
    df = adx_ind.calculate(df)
    return df


def calc_fisher(df, period=10):
    """Fisher Transform(10) berechnen."""
    fisher_ind = CONFIRMATIONS['fisher'](period=period)
    df = fisher_ind.calculate(df)
    return df


def calc_stoch_rsi(df, rsi_period=14, stoch_period=14):
    """Stochastic RSI: Stochastic-Formel angewendet auf RSI-Werte."""
    rsi = df['rsi'].copy()
    rsi_min = rsi.rolling(window=stoch_period).min()
    rsi_max = rsi.rolling(window=stoch_period).max()
    stoch_rsi_raw = (rsi - rsi_min) / (rsi_max - rsi_min) * 100
    df['stoch_rsi'] = stoch_rsi_raw.rolling(window=3).mean()  # %K smoothed
    return df


def calc_momentum(df, period=10):
    """Momentum: Close - Close[period]."""
    df['momentum'] = df['close'] - df['close'].shift(period)
    return df


# C2 Signal-Funktionen
def c2_none(df, idx, direction):
    """Keine C2 - immer True."""
    return True


def c2_cci(df, idx, direction):
    """CCI > 0 fuer LONG, CCI < 0 fuer SHORT."""
    cci = df['cci'].iloc[idx]
    if pd.isna(cci):
        return False
    if direction == Signal.LONG:
        return cci > 0
    else:
        return cci < 0


def c2_adx(df, idx, direction):
    """ADX > 25 (Trendstaerke, richtungsunabhaengig)."""
    adx = df['adx'].iloc[idx]
    if pd.isna(adx):
        return False
    return adx > 25


def c2_fisher(df, idx, direction):
    """Fisher > 0 fuer LONG, Fisher < 0 fuer SHORT."""
    fisher = df['fisher'].iloc[idx]
    if pd.isna(fisher):
        return False
    if direction == Signal.LONG:
        return fisher > 0
    else:
        return fisher < 0


def c2_stoch_rsi(df, idx, direction):
    """Stoch RSI > 50 fuer LONG, < 50 fuer SHORT."""
    srsi = df['stoch_rsi'].iloc[idx]
    if pd.isna(srsi):
        return False
    if direction == Signal.LONG:
        return srsi > 50
    else:
        return srsi < 50


def c2_momentum(df, idx, direction):
    """Momentum > 0 fuer LONG, < 0 fuer SHORT."""
    mom = df['momentum'].iloc[idx]
    if pd.isna(mom):
        return False
    if direction == Signal.LONG:
        return mom > 0
    else:
        return mom < 0


# C2 Registry
C2_VARIANTS = [
    ('Keine C2',        c2_none,      []),
    ('CCI(20)',         c2_cci,       [calc_cci]),
    ('ADX(14)>25',      c2_adx,       [calc_adx]),
    ('Fisher(10)',      c2_fisher,    [calc_fisher]),
    ('StochRSI(14)',    c2_stoch_rsi, [calc_stoch_rsi]),
    ('Momentum(10)',    c2_momentum,  [calc_momentum]),
]


# ============================================================================
# GENERISCHE BACKTEST-FUNKTION MIT C2
# ============================================================================
def run_rsi_with_c2(pairs_data: Dict[str, pd.DataFrame],
                     c2_func: Callable,
                     c2_calcs: List[Callable]) -> tuple:
    """RSI-Strategie mit optionalem C2-Indikator."""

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
        # C2-spezifische Berechnungen
        for calc_fn in c2_calcs:
            df = calc_fn(df)
        prepared_data[pair] = df

    trades: List[Trade] = []
    equity_curve = []
    capital = initial_capital
    c2_filtered = 0

    all_dates = sorted(set().union(*[set(df.index.tolist()) for df in prepared_data.values()]))
    open_trades: Dict[str, Trade] = {}

    for date in all_dates:
        # Process open trades (identisch)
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
                        _close_trade(trade, date, trade.current_sl, "stop_loss", cfg['risk_per_trade'])
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue
                    tp_level = trade.entry_price + (trade.atr_at_entry * cfg['partial_tp_atr'])
                    if high >= tp_level:
                        sl_dist = abs(trade.entry_price - trade.initial_sl)
                        profit_dist = tp_level - trade.entry_price
                        r_mult = profit_dist / sl_dist if sl_dist > 0 else 0
                        trade.partial_pnl_percent = (cfg['risk_per_trade'] * r_mult) * partial_close_pct
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL
                        new_trailing_sl = close - (current_atr * cfg['trailing_sl_atr'])
                        if new_trailing_sl > trade.current_sl:
                            trade.current_sl = new_trailing_sl
                else:
                    if high >= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, "stop_loss", cfg['risk_per_trade'])
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue
                    tp_level = trade.entry_price - (trade.atr_at_entry * cfg['partial_tp_atr'])
                    if low <= tp_level:
                        sl_dist = abs(trade.entry_price - trade.initial_sl)
                        profit_dist = trade.entry_price - tp_level
                        r_mult = profit_dist / sl_dist if sl_dist > 0 else 0
                        trade.partial_pnl_percent = (cfg['risk_per_trade'] * r_mult) * partial_close_pct
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL
                        new_trailing_sl = close + (current_atr * cfg['trailing_sl_atr'])
                        if new_trailing_sl < trade.current_sl:
                            trade.current_sl = new_trailing_sl

            elif trade.state == TradeState.PARTIAL:
                if trade.direction == Signal.LONG:
                    if low <= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, "trailing_stop", cfg['risk_per_trade'], partial_close_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue
                    new_trailing_sl = close - (current_atr * cfg['trailing_sl_atr'])
                    if new_trailing_sl > trade.current_sl:
                        trade.current_sl = new_trailing_sl
                else:
                    if high >= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, "trailing_stop", cfg['risk_per_trade'], partial_close_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue
                    new_trailing_sl = close + (current_atr * cfg['trailing_sl_atr'])
                    if new_trailing_sl < trade.current_sl:
                        trade.current_sl = new_trailing_sl

        # Entry Signals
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

            # C1: Baseline Cross
            baseline_signal = baseline.get_signal(df, idx)
            if baseline_signal == Signal.NEUTRAL:
                continue

            # C1: RSI
            rsi_val = df['rsi'].iloc[idx]
            if pd.isna(rsi_val):
                continue
            if baseline_signal == Signal.LONG and rsi_val <= RSI_LONG_THRESHOLD:
                continue
            if baseline_signal == Signal.SHORT and rsi_val >= RSI_SHORT_THRESHOLD:
                continue

            # WAE Volume
            if not volume.has_volume(df, idx):
                continue

            # C2: Zweite Bestaetigung
            if not c2_func(df, idx, baseline_signal):
                c2_filtered += 1
                continue

            # Baseline Distance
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

    # Close remaining
    for pair, trade in open_trades.items():
        df = prepared_data[pair]
        final_price = df['close'].iloc[-1]
        final_date = df.index[-1]
        if trade.state == TradeState.OPEN:
            _close_trade(trade, final_date, final_price, "end_of_data", cfg['risk_per_trade'])
        else:
            _close_remaining(trade, final_date, final_price, "end_of_data", cfg['risk_per_trade'], partial_close_pct)
        capital += capital * trade.total_pnl_percent
        trades.append(trade)

    return trades, equity_curve, capital, c2_filtered


def main():
    cfg = STRATEGY_CONFIG

    print("\n" + "=" * 120)
    print("  RSI + C2 CONFIRMATION VERGLEICH")
    print("  C1: RSI(14) [55/45]  |  C2: 6 Varianten")
    print("=" * 120)
    print(f"  IS: {IS_START} bis {IS_END}  |  OOS: {OOS_START} bis {OOS_END}")
    print(f"  Entry: ALMA(50) Cross + RSI(14) C1 + WAE + C2")
    print(f"  Exit: SL {cfg['sl_atr']} ATR | TP {cfg['partial_tp_atr']} ATR (50%) | Trail {cfg['trailing_sl_atr']} ATR")
    print(f"  C2 Varianten: Keine, CCI(20), ADX(14)>25, Fisher(10), StochRSI(14), Momentum(10)")
    print("=" * 120)

    # Load
    print("\n[1] Lade Daten...")
    pairs_data = load_all_pairs('data')
    fx_pairs = {k: v for k, v in pairs_data.items()
                if k not in ['BTCUSD', 'ETHUSD', 'BRENTCMDUSD']
                and k not in cfg['excluded_pairs']}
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
    print(f"  IS: {len(is_pairs)} | OOS: {len(oos_pairs)} Paare")

    # Test alle C2 Varianten
    results = {}
    for i, (name, c2_func, c2_calcs) in enumerate(C2_VARIANTS):
        print(f"\n[{i*2+3}] {name} IS...")
        is_t, is_e, is_c, is_f = run_rsi_with_c2(is_pairs, c2_func, c2_calcs)
        print(f"  {len(is_t)} Trades, ${is_c:,.0f} (C2 gefiltert: {is_f})")

        print(f"[{i*2+4}] {name} OOS...")
        oos_t, oos_e, oos_c, oos_f = run_rsi_with_c2(oos_pairs, c2_func, c2_calcs)
        print(f"  {len(oos_t)} Trades, ${oos_c:,.0f} (C2 gefiltert: {oos_f})")

        is_m = calc_metrics(is_t, is_e, is_c)
        oos_m = calc_metrics(oos_t, oos_e, oos_c)
        results[name] = {
            'is': is_m, 'oos': oos_m,
            'is_filtered': is_f, 'oos_filtered': oos_f
        }

    # ================================================================
    # ERGEBNIS-TABELLE
    # ================================================================
    def ratio(oos, is_val):
        if is_val == 0 or np.isinf(is_val): return 0
        return oos / is_val

    print("\n" + "=" * 120)
    print("  ERGEBNIS: ALLE C2 VARIANTEN IM VERGLEICH")
    print("=" * 120)

    # IS Ergebnisse
    print(f"\n  IN-SAMPLE (2010-2018):")
    print(f"  {'C2':<16} {'Trades':>7} {'CAGR':>7} {'MaxDD':>8} {'PF':>6} {'WR':>7} {'AvgR':>8} {'Expect':>9} {'Return':>9} {'AvgWin':>8} {'AvgLos':>8} {'RRR':>6}")
    print(f"  {'-'*16} {'-'*7} {'-'*7} {'-'*8} {'-'*6} {'-'*7} {'-'*8} {'-'*9} {'-'*9} {'-'*8} {'-'*8} {'-'*6}")

    for name in [n for n, _, _ in C2_VARIANTS]:
        m = results[name]['is']
        aw = m['avg_win']; al = abs(m['avg_loss']) if m['avg_loss'] != 0 else 1
        rrr = aw / al
        print(f"  {name:<16} {m['total_trades']:>7} {m['cagr']:>6.1f}% {m['max_drawdown']:>7.1f}% {m['profit_factor']:>6.2f} {m['win_rate']:>6.1f}% {m['avg_r']:>+7.4f} {m['expectancy']:>+8.4f}% {m['total_return']:>+8.1f}% {m['avg_win']:>+7.2f}% {m['avg_loss']:>+7.2f}% {rrr:>6.2f}")

    # OOS Ergebnisse
    print(f"\n  OUT-OF-SAMPLE (2019-2025):")
    print(f"  {'C2':<16} {'Trades':>7} {'CAGR':>7} {'MaxDD':>8} {'PF':>6} {'WR':>7} {'AvgR':>8} {'Expect':>9} {'Return':>9} {'AvgWin':>8} {'AvgLos':>8} {'RRR':>6}")
    print(f"  {'-'*16} {'-'*7} {'-'*7} {'-'*8} {'-'*6} {'-'*7} {'-'*8} {'-'*9} {'-'*9} {'-'*8} {'-'*8} {'-'*6}")

    for name in [n for n, _, _ in C2_VARIANTS]:
        m = results[name]['oos']
        aw = m['avg_win']; al = abs(m['avg_loss']) if m['avg_loss'] != 0 else 1
        rrr = aw / al
        print(f"  {name:<16} {m['total_trades']:>7} {m['cagr']:>6.1f}% {m['max_drawdown']:>7.1f}% {m['profit_factor']:>6.2f} {m['win_rate']:>6.1f}% {m['avg_r']:>+7.4f} {m['expectancy']:>+8.4f}% {m['total_return']:>+8.1f}% {m['avg_win']:>+7.2f}% {m['avg_loss']:>+7.2f}% {rrr:>6.2f}")

    # OOS/IS Stabilitaet
    print(f"\n  STABILITAET (OOS/IS Ratio):")
    print(f"  {'C2':<16} {'CAGR':>8} {'WR':>8} {'PF':>8} {'Expect':>8} {'Avg':>8} {'Trades':>10} {'C2 Filt':>10}")
    print(f"  {'-'*16} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*10} {'-'*10}")

    stabilities = {}
    for name in [n for n, _, _ in C2_VARIANTS]:
        is_m = results[name]['is']
        oos_m = results[name]['oos']
        r_cagr = ratio(oos_m['cagr'], is_m['cagr'])
        r_wr = ratio(oos_m['win_rate'], is_m['win_rate'])
        r_pf = ratio(oos_m['profit_factor'], is_m['profit_factor'])
        r_exp = ratio(oos_m['expectancy'], is_m['expectancy'])
        avg_stab = np.mean([r_cagr, r_wr, r_pf])
        stabilities[name] = avg_stab

        trade_diff = oos_m['total_trades'] - results['Keine C2']['oos']['total_trades']
        c2_filt = results[name]['oos_filtered']

        print(f"  {name:<16} {r_cagr:>7.2f}x {r_wr:>7.2f}x {r_pf:>7.2f}x {r_exp:>7.2f}x {avg_stab:>7.2f}x {trade_diff:>+9d} {c2_filt:>10d}")

    # Ranking
    print(f"\n  RANKING NACH GESAMT-STABILITAET:")
    ranked = sorted(stabilities.items(), key=lambda x: x[1], reverse=True)
    for i, (name, stab) in enumerate(ranked):
        oos_m = results[name]['oos']
        marker = " <-- REFERENZ" if name == "Keine C2" else ""
        status = "STABIL" if stab >= 0.85 else ("AKZEPTABEL" if stab >= 0.65 else "INSTABIL")
        print(f"    {i+1}. {name:<16} Stab: {stab:.2f}x  OOS PF: {oos_m['profit_factor']:.2f}  OOS CAGR: {oos_m['cagr']:.1f}%  OOS DD: {oos_m['max_drawdown']:.1f}%  [{status}]{marker}")

    # Bester C2
    best_c2 = ranked[0]
    ref = results['Keine C2']
    best = results[best_c2[0]]

    print(f"\n  BESTER C2: {best_c2[0]}")
    print(f"    vs Referenz (Keine C2):")
    print(f"      CAGR:       {ref['oos']['cagr']:.1f}% -> {best['oos']['cagr']:.1f}%")
    print(f"      Max DD:     {ref['oos']['max_drawdown']:.1f}% -> {best['oos']['max_drawdown']:.1f}%")
    print(f"      PF:         {ref['oos']['profit_factor']:.2f} -> {best['oos']['profit_factor']:.2f}")
    print(f"      WR:         {ref['oos']['win_rate']:.1f}% -> {best['oos']['win_rate']:.1f}%")
    print(f"      Avg R:      {ref['oos']['avg_r']:.4f} -> {best['oos']['avg_r']:.4f}")
    print(f"      Trades:     {ref['oos']['total_trades']} -> {best['oos']['total_trades']}")
    print(f"      Stabilitaet: {stabilities['Keine C2']:.2f}x -> {best_c2[1]:.2f}x")

    # Plot: Top 3 + Referenz
    top3 = [r[0] for r in ranked[:3]]
    if 'Keine C2' not in top3:
        top3.append('Keine C2')

    fig, axes = plt.subplots(len(top3), 2, figsize=(16, 4 * len(top3)))
    fig.suptitle('C2 Vergleich: IS/OOS Equity Curves', fontsize=14, fontweight='bold')

    colors = ['#2196F3', '#4CAF50', '#E91E63', '#FF9800', '#9C27B0', '#00BCD4']
    for i, name in enumerate(top3):
        for j, (period, label) in enumerate([('is', 'In-Sample'), ('oos', 'Out-of-Sample')]):
            ax = axes[i][j] if len(top3) > 1 else axes[j]
            m = results[name][period]
            eq = m['equity_df']
            ax.plot(eq['date'], eq['equity'], color=colors[i % len(colors)], linewidth=1.0)
            ax.fill_between(eq['date'], config.INITIAL_CAPITAL, eq['equity'], alpha=0.1, color=colors[i % len(colors)])
            ax.axhline(y=config.INITIAL_CAPITAL, color='gray', linestyle='--', alpha=0.5)
            stab_val = stabilities[name]
            ax.set_title(f"{name} - {label}\nReturn: {m['total_return']:.1f}% | PF: {m['profit_factor']:.2f} | "
                         f"DD: {m['max_drawdown']:.1f}% | Stab: {stab_val:.2f}x", fontsize=9)
            ax.set_ylabel('Kapital ($)')
            ax.grid(True, alpha=0.3)
            ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, p: f"${x:,.0f}"))
            ax.tick_params(axis='x', rotation=45)

    plt.tight_layout()
    filepath = Path('results') / 'rsi_c2_comparison.png'
    filepath.parent.mkdir(exist_ok=True)
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  Equity Curves gespeichert: {filepath}")

    print("\n" + "=" * 120)
    print("  TEST ABGESCHLOSSEN")
    print("=" * 120)


if __name__ == "__main__":
    main()
