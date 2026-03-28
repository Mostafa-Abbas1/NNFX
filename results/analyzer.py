"""
Results Analyzer and Reporter for NNFX Backtests
Erweitert mit detaillierter Dokumentation
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime
import json


def calculate_detailed_stats(trades_df: pd.DataFrame, equity_curve: pd.DataFrame,
                             initial_capital: float, algorithm_name: str) -> Dict:
    """
    Berechnet alle wichtigen Statistiken für einen Backtest.
    """
    if trades_df.empty:
        return {"error": "Keine Trades"}

    trades_df = trades_df.copy()
    trades_df['entry_date'] = pd.to_datetime(trades_df['entry_date'])
    trades_df['exit_date'] = pd.to_datetime(trades_df['exit_date'])
    trades_df['year'] = trades_df['entry_date'].dt.year

    winners = trades_df[trades_df['pnl_percent'] > 0]
    losers = trades_df[trades_df['pnl_percent'] < 0]

    # Basis-Statistiken
    total_trades = len(trades_df)
    win_rate = len(winners) / total_trades if total_trades > 0 else 0

    # Profit Factor
    gross_profit = winners['pnl_percent'].sum() if len(winners) > 0 else 0
    gross_loss = abs(losers['pnl_percent'].sum()) if len(losers) > 0 else 0.0001
    profit_factor = gross_profit / gross_loss

    # Returns
    final_equity = equity_curve['equity'].iloc[-1] if len(equity_curve) > 0 else initial_capital
    total_return = (final_equity / initial_capital - 1) * 100

    # Drawdown
    peak = equity_curve['equity'].expanding().max()
    drawdown = (equity_curve['equity'] - peak) / peak * 100
    max_drawdown = drawdown.min()

    # Jährliche Statistiken
    years = sorted(trades_df['year'].unique())
    yearly_stats = {}
    for year in years:
        year_trades = trades_df[trades_df['year'] == year]
        year_winners = year_trades[year_trades['pnl_percent'] > 0]
        yearly_stats[int(year)] = {
            'trades': len(year_trades),
            'wins': len(year_winners),
            'win_rate': len(year_winners) / len(year_trades) * 100 if len(year_trades) > 0 else 0,
            'return_pct': year_trades['pnl_percent'].sum() * 100
        }

    # Pair-Statistiken
    pair_stats = {}
    for pair in trades_df['pair'].unique():
        pair_trades = trades_df[trades_df['pair'] == pair]
        pair_winners = pair_trades[pair_trades['pnl_percent'] > 0]

        # Trades pro Jahr für dieses Pair
        pair_yearly = {}
        for year in years:
            year_pair_trades = pair_trades[pair_trades['year'] == year]
            pair_yearly[int(year)] = len(year_pair_trades)

        pair_stats[pair] = {
            'total_trades': len(pair_trades),
            'wins': len(pair_winners),
            'losses': len(pair_trades) - len(pair_winners),
            'win_rate': len(pair_winners) / len(pair_trades) * 100 if len(pair_trades) > 0 else 0,
            'total_return_pct': pair_trades['pnl_percent'].sum() * 100,
            'avg_return_pct': pair_trades['pnl_percent'].mean() * 100,
            'trades_per_year': pair_yearly
        }

    # Exit-Grund Analyse
    exit_stats = {}
    for reason in trades_df['exit_reason'].unique():
        reason_trades = trades_df[trades_df['exit_reason'] == reason]
        exit_stats[reason] = {
            'count': len(reason_trades),
            'percentage': len(reason_trades) / total_trades * 100,
            'avg_return': reason_trades['pnl_percent'].mean() * 100
        }

    return {
        'algorithm': algorithm_name,
        'test_date': datetime.now().isoformat(),

        # Übersicht
        'summary': {
            'total_trades': total_trades,
            'winning_trades': len(winners),
            'losing_trades': len(losers),
            'win_rate_pct': round(win_rate * 100, 2),
            'profit_factor': round(profit_factor, 3),
            'total_return_pct': round(total_return, 2),
            'max_drawdown_pct': round(max_drawdown, 2),
            'avg_win_pct': round(winners['pnl_percent'].mean() * 100, 3) if len(winners) > 0 else 0,
            'avg_loss_pct': round(losers['pnl_percent'].mean() * 100, 3) if len(losers) > 0 else 0,
            'largest_win_pct': round(winners['pnl_percent'].max() * 100, 3) if len(winners) > 0 else 0,
            'largest_loss_pct': round(losers['pnl_percent'].min() * 100, 3) if len(losers) > 0 else 0,
            'avg_trades_per_year': round(total_trades / len(years), 1) if years else 0,
            'avg_trades_per_pair': round(total_trades / len(pair_stats), 1) if pair_stats else 0,
        },

        # Detailliert
        'yearly': yearly_stats,
        'by_pair': pair_stats,
        'by_exit_reason': exit_stats,

        # Rohdaten für weitere Analyse
        'data_range': {
            'start': trades_df['entry_date'].min().isoformat(),
            'end': trades_df['entry_date'].max().isoformat(),
            'years': len(years)
        }
    }


def print_results(stats: Dict):
    """Druckt formatierte Backtest-Ergebnisse in die Console"""

    if 'error' in stats:
        print(f"\nFEHLER: {stats['error']}")
        return

    s = stats['summary']

    print("\n" + "=" * 70)
    print(f"  BACKTEST ERGEBNISSE: {stats['algorithm']}")
    print("=" * 70)

    print(f"\n{'─' * 70}")
    print(f"  ÜBERSICHT")
    print(f"{'─' * 70}")
    print(f"  Total Trades:         {s['total_trades']:>10}")
    print(f"  Winning Trades:       {s['winning_trades']:>10}")
    print(f"  Losing Trades:        {s['losing_trades']:>10}")
    print(f"  Win Rate:             {s['win_rate_pct']:>9.1f}%")
    print(f"  Profit Factor:        {s['profit_factor']:>10.2f}")

    print(f"\n{'─' * 70}")
    print(f"  PERFORMANCE")
    print(f"{'─' * 70}")
    print(f"  Total Return:         {s['total_return_pct']:>9.1f}%")
    print(f"  Max Drawdown:         {s['max_drawdown_pct']:>9.1f}%")
    print(f"  Avg Win:              {s['avg_win_pct']:>9.2f}%")
    print(f"  Avg Loss:             {s['avg_loss_pct']:>9.2f}%")
    print(f"  Largest Win:          {s['largest_win_pct']:>9.2f}%")
    print(f"  Largest Loss:         {s['largest_loss_pct']:>9.2f}%")

    print(f"\n{'─' * 70}")
    print(f"  TRADE-FREQUENZ")
    print(f"{'─' * 70}")
    print(f"  Ø Trades/Jahr:        {s['avg_trades_per_year']:>10.1f}")
    print(f"  Ø Trades/Pair:        {s['avg_trades_per_pair']:>10.1f}")

    # Jährliche Übersicht
    if stats['yearly']:
        print(f"\n{'─' * 70}")
        print(f"  JÄHRLICHE ERGEBNISSE")
        print(f"{'─' * 70}")
        print(f"  {'Jahr':<8} {'Trades':>8} {'Wins':>8} {'Win%':>8} {'Return%':>10}")
        print(f"  {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*10}")
        for year, ys in sorted(stats['yearly'].items()):
            print(f"  {year:<8} {ys['trades']:>8} {ys['wins']:>8} {ys['win_rate']:>7.1f}% {ys['return_pct']:>9.1f}%")

    # Top/Bottom Pairs
    if stats['by_pair']:
        pairs_sorted = sorted(stats['by_pair'].items(),
                              key=lambda x: x[1]['total_return_pct'], reverse=True)

        print(f"\n{'─' * 70}")
        print(f"  TOP 5 PAIRS")
        print(f"{'─' * 70}")
        print(f"  {'Pair':<12} {'Trades':>8} {'Win%':>8} {'Return%':>10}")
        print(f"  {'-'*12} {'-'*8} {'-'*8} {'-'*10}")
        for pair, ps in pairs_sorted[:5]:
            print(f"  {pair:<12} {ps['total_trades']:>8} {ps['win_rate']:>7.1f}% {ps['total_return_pct']:>9.1f}%")

        print(f"\n{'─' * 70}")
        print(f"  BOTTOM 5 PAIRS")
        print(f"{'─' * 70}")
        print(f"  {'Pair':<12} {'Trades':>8} {'Win%':>8} {'Return%':>10}")
        print(f"  {'-'*12} {'-'*8} {'-'*8} {'-'*10}")
        for pair, ps in pairs_sorted[-5:]:
            print(f"  {pair:<12} {ps['total_trades']:>8} {ps['win_rate']:>7.1f}% {ps['total_return_pct']:>9.1f}%")

    # Exit Reasons
    if stats['by_exit_reason']:
        print(f"\n{'─' * 70}")
        print(f"  EXIT-GRÜNDE")
        print(f"{'─' * 70}")
        print(f"  {'Grund':<20} {'Anzahl':>8} {'%':>8} {'Ø Return':>10}")
        print(f"  {'-'*20} {'-'*8} {'-'*8} {'-'*10}")
        for reason, rs in stats['by_exit_reason'].items():
            print(f"  {reason:<20} {rs['count']:>8} {rs['percentage']:>7.1f}% {rs['avg_return']:>9.2f}%")

    print("\n" + "=" * 70)


def save_results(stats: Dict, output_dir: str = "results"):
    """Speichert alle Ergebnisse in Dateien"""

    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    algo_name = stats.get('algorithm', 'unknown').replace(' ', '_').replace('+', '_')

    # JSON mit allen Details
    json_file = output_path / f"{algo_name}_{timestamp}.json"
    with open(json_file, 'w') as f:
        json.dump(stats, f, indent=2, default=str)
    print(f"Details gespeichert: {json_file}")

    # Zusammenfassung als Text
    summary_file = output_path / f"{algo_name}_{timestamp}_summary.txt"
    with open(summary_file, 'w', encoding='utf-8') as f:
        s = stats['summary']
        f.write(f"NNFX Backtest: {stats['algorithm']}\n")
        f.write(f"Datum: {stats['test_date']}\n")
        f.write(f"Zeitraum: {stats['data_range']['start']} bis {stats['data_range']['end']}\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Total Trades:    {s['total_trades']}\n")
        f.write(f"Win Rate:        {s['win_rate_pct']:.1f}%\n")
        f.write(f"Profit Factor:   {s['profit_factor']:.2f}\n")
        f.write(f"Total Return:    {s['total_return_pct']:.1f}%\n")
        f.write(f"Max Drawdown:    {s['max_drawdown_pct']:.1f}%\n")
    print(f"Summary gespeichert: {summary_file}")

    return json_file


def save_comparison(results_list: List[Dict], output_dir: str = "results"):
    """Speichert Vergleich mehrerer Tests als CSV"""

    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)

    comparison = []
    for stats in results_list:
        if 'error' in stats:
            continue
        s = stats['summary']
        comparison.append({
            'Algorithm': stats['algorithm'],
            'Trades': s['total_trades'],
            'Win_Rate_%': s['win_rate_pct'],
            'Profit_Factor': s['profit_factor'],
            'Return_%': s['total_return_pct'],
            'Max_DD_%': s['max_drawdown_pct'],
            'Avg_Win_%': s['avg_win_pct'],
            'Avg_Loss_%': s['avg_loss_pct'],
            'Trades_per_Year': s['avg_trades_per_year']
        })

    df = pd.DataFrame(comparison)
    df = df.sort_values('Return_%', ascending=False)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_file = output_path / f"comparison_{timestamp}.csv"
    df.to_csv(csv_file, index=False)
    print(f"Vergleich gespeichert: {csv_file}")

    return df


def print_comparison(results_list: List[Dict]):
    """Druckt Vergleichstabelle in Console"""

    print("\n" + "=" * 90)
    print("  VERGLEICH ALLER TESTS")
    print("=" * 90)

    # Header
    print(f"\n  {'Algorithm':<25} {'Trades':>7} {'Win%':>7} {'PF':>6} {'Return%':>9} {'MaxDD%':>8}")
    print(f"  {'-'*25} {'-'*7} {'-'*7} {'-'*6} {'-'*9} {'-'*8}")

    # Sortiert nach Return
    sorted_results = sorted(results_list,
                           key=lambda x: x.get('summary', {}).get('total_return_pct', -999),
                           reverse=True)

    for stats in sorted_results:
        if 'error' in stats:
            print(f"  {stats.get('algorithm', 'Unknown'):<25} ERROR")
            continue
        s = stats['summary']
        print(f"  {stats['algorithm']:<25} {s['total_trades']:>7} {s['win_rate_pct']:>6.1f}% "
              f"{s['profit_factor']:>6.2f} {s['total_return_pct']:>8.1f}% {s['max_drawdown_pct']:>7.1f}%")

    print("\n" + "=" * 90)
