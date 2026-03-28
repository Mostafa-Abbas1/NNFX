"""
IN-SAMPLE / OUT-OF-SAMPLE VALIDIERUNG
======================================
Testet die aktuelle NNFX Strategie auf zwei separaten Zeitraeumen
um die Robustheit zu bewerten.

In-Sample:      2010-01-01 bis 2018-12-31 (9 Jahre)
Out-of-Sample:  2019-01-01 bis 2025-12-31 (7 Jahre)

KEINE Optimierung - nur die bestehende Strategie wird getestet.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from data.loader import load_all_pairs, filter_date_range
from current_strategy_summary import run_strategy_backtest, STRATEGY_CONFIG
import config


# ============================================================================
# ZEITRAEUME
# ============================================================================
IS_START = '2010-01-01'
IS_END = '2018-12-31'
OOS_START = '2019-01-01'
OOS_END = '2025-12-31'


# ============================================================================
# METRIKEN BERECHNUNG
# ============================================================================
def calculate_metrics(trades, equity_curve, final_capital):
    """Berechne alle Validierungs-Metriken fuer einen Zeitraum."""

    initial_capital = config.INITIAL_CAPITAL

    trades_df = pd.DataFrame([{
        'pair': t.pair,
        'direction': t.direction.name,
        'entry_date': t.entry_date,
        'exit_date': t.exit_date,
        'exit_reason': t.exit_reason,
        'pnl': t.total_pnl_percent * 100,
        'r': t.r_multiple,
        'holding_days': t.holding_days
    } for t in trades])

    equity_df = pd.DataFrame(equity_curve)

    total_trades = len(trades_df)
    if total_trades == 0:
        return {
            'total_return': 0, 'cagr': 0, 'max_drawdown': 0,
            'profit_factor': 0, 'win_rate': 0, 'total_trades': 0,
            'avg_r': 0, 'avg_win': 0, 'avg_loss': 0, 'expectancy': 0,
            'equity_df': equity_df, 'trades_df': trades_df,
            'final_capital': initial_capital, 'years': 0,
        }

    wins = len(trades_df[trades_df['pnl'] > 0])
    losses = len(trades_df[trades_df['pnl'] < 0])
    win_rate = wins / total_trades * 100
    loss_rate = 100 - win_rate

    # Total Return
    total_return = (final_capital - initial_capital) / initial_capital * 100

    # CAGR
    years = (equity_df['date'].iloc[-1] - equity_df['date'].iloc[0]).days / 365.25
    cagr = ((final_capital / initial_capital) ** (1 / years) - 1) * 100 if years > 0 else 0

    # Max Drawdown
    equity_df['peak'] = equity_df['equity'].cummax()
    equity_df['dd'] = (equity_df['equity'] - equity_df['peak']) / equity_df['peak'] * 100
    max_dd = equity_df['dd'].min()

    # Profit Factor
    gross_profit = trades_df[trades_df['pnl'] > 0]['pnl'].sum()
    gross_loss = abs(trades_df[trades_df['pnl'] < 0]['pnl'].sum())
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')

    # Avg R-Multiple
    avg_r = trades_df['r'].mean()

    # Avg Win / Avg Loss
    avg_win = trades_df[trades_df['pnl'] > 0]['pnl'].mean() if wins > 0 else 0
    avg_loss = trades_df[trades_df['pnl'] < 0]['pnl'].mean() if losses > 0 else 0

    # Expectancy
    expectancy = (win_rate / 100) * avg_win + (loss_rate / 100) * avg_loss

    return {
        'total_return': total_return,
        'cagr': cagr,
        'max_drawdown': max_dd,
        'profit_factor': profit_factor,
        'win_rate': win_rate,
        'total_trades': total_trades,
        'avg_r': avg_r,
        'avg_win': avg_win,
        'avg_loss': avg_loss,
        'expectancy': expectancy,
        'equity_df': equity_df,
        'trades_df': trades_df,
        'final_capital': final_capital,
        'years': years,
    }


# ============================================================================
# VERGLEICHSTABELLE
# ============================================================================
def print_comparison_table(is_metrics, oos_metrics):
    """Drucke Vergleichstabelle IS vs OOS."""

    print("\n" + "=" * 80)
    print("  VERGLEICH: IN-SAMPLE vs OUT-OF-SAMPLE")
    print("=" * 80)

    rows = [
        ('Total Return',       'total_return',   '%',  '.1f'),
        ('CAGR',               'cagr',           '%',  '.1f'),
        ('Max Drawdown',       'max_drawdown',   '%',  '.1f'),
        ('Profit Factor',      'profit_factor',  '',   '.2f'),
        ('Win Rate',           'win_rate',       '%',  '.1f'),
        ('Anzahl Trades',      'total_trades',   '',   'd'),
        ('Avg R-Multiple',     'avg_r',          '',   '.4f'),
        ('Avg Gewinntrade',    'avg_win',        '%',  '.2f'),
        ('Avg Verlusttrade',   'avg_loss',       '%',  '.2f'),
        ('Expectancy/Trade',   'expectancy',     '%',  '.4f'),
    ]

    header = f"  {'Metrik':<22} {'In-Sample':>15} {'Out-of-Sample':>15} {'OOS/IS Ratio':>14}"
    print(f"\n{header}")
    print(f"  {'-' * 22} {'-' * 15} {'-' * 15} {'-' * 14}")

    for label, key, suffix, fmt in rows:
        is_val = is_metrics[key]
        oos_val = oos_metrics[key]

        # Ratio berechnen
        if key == 'max_drawdown':
            # Drawdown ist negativ - Ratio auf Absolutwerte
            ratio = abs(oos_val) / abs(is_val) if abs(is_val) > 0 else 0
        elif key == 'total_trades':
            ratio = oos_val / is_val if is_val > 0 else 0
        else:
            ratio = oos_val / is_val if is_val != 0 and not np.isinf(is_val) else 0

        if key == 'total_trades':
            is_str = f"{is_val:>10d}{suffix}"
            oos_str = f"{oos_val:>10d}{suffix}"
        else:
            is_str = f"{is_val:>10{fmt}}{suffix}"
            oos_str = f"{oos_val:>10{fmt}}{suffix}"

        ratio_str = f"{ratio:>10.2f}x"
        print(f"  {label:<22} {is_str:>15} {oos_str:>15} {ratio_str:>14}")


# ============================================================================
# EQUITY CURVE PLOT
# ============================================================================
def plot_equity_curves(is_metrics, oos_metrics):
    """Erstelle Equity Curve Plots fuer IS und OOS."""

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('In-Sample vs Out-of-Sample Equity Curves', fontsize=14, fontweight='bold')

    # In-Sample
    is_eq = is_metrics['equity_df']
    ax1.plot(is_eq['date'], is_eq['equity'], color='#2196F3', linewidth=1.0)
    ax1.fill_between(is_eq['date'], config.INITIAL_CAPITAL, is_eq['equity'],
                     alpha=0.1, color='#2196F3')
    ax1.axhline(y=config.INITIAL_CAPITAL, color='gray', linestyle='--', alpha=0.5)
    ax1.set_title(f"In-Sample ({IS_START} bis {IS_END})\n"
                  f"Return: {is_metrics['total_return']:.1f}% | "
                  f"CAGR: {is_metrics['cagr']:.1f}% | "
                  f"Max DD: {is_metrics['max_drawdown']:.1f}%",
                  fontsize=10)
    ax1.set_xlabel('Datum')
    ax1.set_ylabel('Kapital ($)')
    ax1.grid(True, alpha=0.3)
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, p: f"${x:,.0f}"))
    ax1.tick_params(axis='x', rotation=45)

    # Out-of-Sample
    oos_eq = oos_metrics['equity_df']
    ax2.plot(oos_eq['date'], oos_eq['equity'], color='#FF9800', linewidth=1.0)
    ax2.fill_between(oos_eq['date'], config.INITIAL_CAPITAL, oos_eq['equity'],
                     alpha=0.1, color='#FF9800')
    ax2.axhline(y=config.INITIAL_CAPITAL, color='gray', linestyle='--', alpha=0.5)
    ax2.set_title(f"Out-of-Sample ({OOS_START} bis {OOS_END})\n"
                  f"Return: {oos_metrics['total_return']:.1f}% | "
                  f"CAGR: {oos_metrics['cagr']:.1f}% | "
                  f"Max DD: {oos_metrics['max_drawdown']:.1f}%",
                  fontsize=10)
    ax2.set_xlabel('Datum')
    ax2.set_ylabel('Kapital ($)')
    ax2.grid(True, alpha=0.3)
    ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, p: f"${x:,.0f}"))
    ax2.tick_params(axis='x', rotation=45)

    plt.tight_layout()

    results_dir = Path('results')
    results_dir.mkdir(exist_ok=True)
    filepath = results_dir / 'is_oos_equity_curves.png'
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  Equity Curves gespeichert: {filepath}")


# ============================================================================
# STRATEGIE ZUSAMMENFASSUNG & FAZIT
# ============================================================================
def print_strategy_summary(is_metrics, oos_metrics):
    """Drucke Strategie-Zusammenfassung und Stabilitaets-Fazit."""

    cfg = STRATEGY_CONFIG

    print("\n" + "=" * 80)
    print("  STRATEGIE ZUSAMMENFASSUNG")
    print("=" * 80)

    print(f"""
  INDIKATOREN:
    Baseline:       {cfg['baseline']['name']} (Period: {cfg['baseline']['period']})
    Confirmation 1: {cfg['c1']['name']} (K: {cfg['c1']['k_period']}, D: {cfg['c1']['d_period']})
    Confirmation 2: Keiner
    Volume:         {cfg['volume']['name']}
    Exit:           Keiner (nur Trailing Stop)

  ENTRY LOGIK:
    1. ALMA Baseline Cross: Preis kreuzt ueber ALMA = LONG, unter ALMA = SHORT
    2. Stochastic bestaetigt Richtung:
       - LONG:  K > D und K > 20 (bullish Momentum, nicht ueberverkauft)
       - SHORT: K < D und K < 80 (bearish Momentum, nicht ueberkauft)
    3. WAE Volume Filter: Explosion Line > Dead Zone (Bollinger Band Breite)
       -> Nur traden wenn Volatilitaet ueber dem Grundrauschen liegt
    4. Baseline Distance Filter: Preis max. {cfg['max_baseline_distance_atr']} ATR von Baseline entfernt
       -> Verhindert ueberextendierte Entries
    5. Freitag-Filter: Keine Signale am Freitag (dayofweek = 4)
    6. Mindestens 50 Kerzen Historie fuer Indikator-Berechnung

  EXIT LOGIK (2-Phasen-System):
    Phase 1 - OPEN (100% Position):
      - Stop Loss bei Entry +/- {cfg['sl_atr']} x ATR
      - Partial Take Profit bei +/- {cfg['partial_tp_atr']} x ATR:
        -> 50% der Position wird geschlossen
        -> SL wird auf Breakeven (Entry-Preis) verschoben
        -> Uebergang zu Phase 2

    Phase 2 - PARTIAL (50% Position verbleibt):
      - Trailing Stop Loss = Close -/+ {cfg['trailing_sl_atr']} x aktuellem ATR
      - SL bewegt sich NUR in Gewinnrichtung, NIE zurueck
      - Update taeglich nach Kerzenschluss

  RISK MANAGEMENT:
    Risiko pro Trade:     {cfg['risk_per_trade'] * 100:.1f}%
    Startkapital:         ${config.INITIAL_CAPITAL:,}
    Position Sizing:      R-Multiple basiert (PnL = Risiko x R)

  AKTIVE PAARE:
    21 von 30 FX-Paaren (9 Verlustpaare entfernt)
    Entfernt: {', '.join(cfg['excluded_pairs'])}""")

    # Stabilitaetsbewertung
    print("\n" + "=" * 80)
    print("  STABILITAETS-BEWERTUNG (OOS vs IS)")
    print("=" * 80)

    cagr_ratio = oos_metrics['cagr'] / is_metrics['cagr'] if is_metrics['cagr'] != 0 else 0
    wr_ratio = oos_metrics['win_rate'] / is_metrics['win_rate'] if is_metrics['win_rate'] != 0 else 0
    pf_ratio = (oos_metrics['profit_factor'] / is_metrics['profit_factor']
                if is_metrics['profit_factor'] != 0 and not np.isinf(is_metrics['profit_factor']) else 0)
    exp_ratio = oos_metrics['expectancy'] / is_metrics['expectancy'] if is_metrics['expectancy'] != 0 else 0

    def rate(ratio):
        if ratio >= 0.85:
            return "STABIL"
        elif ratio >= 0.65:
            return "AKZEPTABEL"
        else:
            return "INSTABIL"

    print(f"""
  Metrik-Vergleich:
    CAGR Ratio:           {cagr_ratio:.2f}x  -> {rate(cagr_ratio)}
    Win Rate Ratio:       {wr_ratio:.2f}x  -> {rate(wr_ratio)}
    Profit Factor Ratio:  {pf_ratio:.2f}x  -> {rate(pf_ratio)}
    Expectancy Ratio:     {exp_ratio:.2f}x  -> {rate(exp_ratio)}""")

    # Gesamt-Bewertung
    ratios = [r for r in [cagr_ratio, wr_ratio, pf_ratio, exp_ratio] if r > 0]
    avg_ratio = np.mean(ratios) if ratios else 0

    print(f"\n  Durchschnittliche Stabilitaet: {avg_ratio:.2f}x")

    if avg_ratio >= 0.85:
        fazit = ("STABIL - Die Strategie zeigt robuste Performance im Out-of-Sample Zeitraum.\n"
                 "    Die Ergebnisse legen nahe, dass die Strategie nicht overfitted ist und\n"
                 "    auf ungesehenen Daten konsistent performt.")
    elif avg_ratio >= 0.65:
        fazit = ("AKZEPTABEL - Die Strategie zeigt moderate Degradation im OOS Zeitraum.\n"
                 "    Einige Parameter koennten leicht overfitted sein, aber die Kernlogik\n"
                 "    scheint auf realen Marktbedingungen zu funktionieren.")
    else:
        fazit = ("INSTABIL - Die Strategie zeigt signifikante Degradation im OOS Zeitraum.\n"
                 "    Dies deutet auf Overfitting hin. Die Parameter wurden moeglicherweise\n"
                 "    zu stark an die In-Sample Daten angepasst.")

    print(f"\n  FAZIT: {fazit}")

    # Detaillierte Stabilitaetsanalyse
    print(f"""
  DETAIL-ANALYSE:
    In-Sample  ({IS_START} - {IS_END}): {is_metrics['years']:.1f} Jahre
      -> {is_metrics['total_trades']} Trades, {is_metrics['cagr']:.1f}% CAGR, {is_metrics['max_drawdown']:.1f}% Max DD
      -> Endkapital: ${is_metrics['final_capital']:,.0f}

    Out-of-Sample ({OOS_START} - {OOS_END}): {oos_metrics['years']:.1f} Jahre
      -> {oos_metrics['total_trades']} Trades, {oos_metrics['cagr']:.1f}% CAGR, {oos_metrics['max_drawdown']:.1f}% Max DD
      -> Endkapital: ${oos_metrics['final_capital']:,.0f}""")


# ============================================================================
# MAIN
# ============================================================================
def main():
    print("\n" + "=" * 80)
    print("  IN-SAMPLE / OUT-OF-SAMPLE VALIDIERUNG")
    print("  NNFX Strategie: ALMA + Stochastic + WAE")
    print("=" * 80)
    print(f"  In-Sample:      {IS_START} bis {IS_END} (9 Jahre)")
    print(f"  Out-of-Sample:  {OOS_START} bis {OOS_END} (7 Jahre)")
    print(f"  Keine Optimierung - nur bestehende Strategie testen")
    print("=" * 80)

    cfg = STRATEGY_CONFIG

    # [1/5] Daten laden
    print("\n[1/5] Lade Daten...")
    pairs_data = load_all_pairs('data')

    fx_pairs = {k: v for k, v in pairs_data.items()
                if k not in ['BTCUSD', 'ETHUSD', 'BRENTCMDUSD']
                and k not in cfg['excluded_pairs']}

    print(f"  {len(fx_pairs)} Paare geladen")
    print(f"  Paare: {', '.join(sorted(fx_pairs.keys()))}")

    # [2/5] Daten splitten
    print("\n[2/5] Teile Daten in IS und OOS...")

    is_pairs = {}
    oos_pairs = {}
    for pair, df in fx_pairs.items():
        is_df = filter_date_range(df, IS_START, IS_END)
        oos_df = filter_date_range(df, OOS_START, OOS_END)
        if len(is_df) > 50:
            is_pairs[pair] = is_df
        if len(oos_df) > 50:
            oos_pairs[pair] = oos_df

    print(f"  IS Paare:  {len(is_pairs)} ({IS_START} bis {IS_END})")
    print(f"  OOS Paare: {len(oos_pairs)} ({OOS_START} bis {OOS_END})")

    # [3/5] In-Sample Backtest
    print("\n[3/5] Fuehre In-Sample Backtest durch...")
    is_trades, is_equity, is_capital = run_strategy_backtest(is_pairs)
    print(f"  {len(is_trades)} Trades, Endkapital: ${is_capital:,.0f}")

    # [4/5] Out-of-Sample Backtest
    print("\n[4/5] Fuehre Out-of-Sample Backtest durch...")
    oos_trades, oos_equity, oos_capital = run_strategy_backtest(oos_pairs)
    print(f"  {len(oos_trades)} Trades, Endkapital: ${oos_capital:,.0f}")

    # [5/5] Metriken berechnen
    print("\n[5/5] Berechne Metriken...")
    is_metrics = calculate_metrics(is_trades, is_equity, is_capital)
    oos_metrics = calculate_metrics(oos_trades, oos_equity, oos_capital)

    # Vergleichstabelle
    print_comparison_table(is_metrics, oos_metrics)

    # Strategie Zusammenfassung & Fazit
    print_strategy_summary(is_metrics, oos_metrics)

    # Equity Curves plotten
    plot_equity_curves(is_metrics, oos_metrics)

    print("\n" + "=" * 80)
    print("  VALIDIERUNG ABGESCHLOSSEN")
    print("=" * 80)


if __name__ == "__main__":
    main()
