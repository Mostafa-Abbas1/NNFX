"""
NNFX Daily Backtesting Runner

Usage:
    python -m daily.main

Runs the standard NNFX algorithm on all 28 daily pairs and prints results.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from data.loader import load_all_pairs, validate_data
from indicators import get_indicator
from daily.config import DailyConfig
from daily.engine import DailyBacktestEngine, Algorithm


def create_algorithm() -> Algorithm:
    """Create the default NNFX algorithm with standard indicators"""
    baseline = get_indicator('baseline', 'kijun_sen', period=26)
    c1 = get_indicator('confirmation', 'macd', fast=12, slow=26, signal=9)
    c2 = get_indicator('confirmation', 'rsi', period=14)
    volume = get_indicator('volume', 'wae')
    exit_ind = get_indicator('exit', 'rex')

    return Algorithm(
        baseline=baseline,
        c1=c1,
        c2=c2,
        volume=volume,
        exit_indicator=exit_ind,
    )


def print_results(results: dict):
    """Print formatted backtest results"""
    if 'error' in results:
        print(f"\nERROR: {results['error']}")
        return

    s = results['summary']

    print("\n" + "=" * 70)
    print("  NNFX DAILY BACKTEST RESULTS")
    print("=" * 70)

    print(f"\n{'-' * 70}")
    print("  OVERVIEW")
    print(f"{'-' * 70}")
    print(f"  Total Trades:         {s['total_trades']:>10}")
    print(f"  Winning Trades:       {s['winning_trades']:>10}")
    print(f"  Losing Trades:        {s['losing_trades']:>10}")
    print(f"  Win Rate:             {s['win_rate_pct']:>9.1f}%")
    print(f"  Profit Factor:        {s['profit_factor']:>10.3f}")
    print(f"  TOJO Score:           {s['tojo_score']:>10.1f}")

    print(f"\n{'-' * 70}")
    print("  PROFIT/LOSS (Pips)")
    print(f"{'-' * 70}")
    print(f"  Gross Profit:         {s['gross_profit_pips']:>10.1f}")
    print(f"  Gross Loss:           {s['gross_loss_pips']:>10.1f}")
    print(f"  Net Profit:           {s['net_profit_pips']:>10.1f}")

    print(f"\n{'-' * 70}")
    print("  PERFORMANCE")
    print(f"{'-' * 70}")
    print(f"  Initial Capital:      {s['initial_capital']:>10}")
    print(f"  Final Capital:        {s['final_capital']:>10.2f}")
    print(f"  Total Return:         {s['total_return_pct']:>9.1f}%")
    print(f"  CAGR:                 {s['cagr_pct']:>9.2f}%")
    print(f"  Max Drawdown:         {s['max_drawdown_pct']:>9.2f}%")
    print(f"  Years:                {s['years']:>10.1f}")
    print(f"  Trades/Year:          {s['trades_per_year']:>10.1f}")

    # Yearly
    if results['yearly']:
        print(f"\n{'-' * 70}")
        print("  YEARLY RESULTS")
        print(f"{'-' * 70}")
        print(f"  {'Year':<8} {'Trades':>8} {'Wins':>8} {'Win%':>8} {'PnL%':>10}")
        print(f"  {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*10}")
        for year, ys in sorted(results['yearly'].items()):
            print(f"  {year:<8} {ys['trades']:>8} {ys['wins']:>8} "
                  f"{ys['win_rate']:>7.1f}% {ys['pnl_pct']:>9.2f}%")

    # Top/Bottom Pairs
    if results['by_pair']:
        pairs_sorted = sorted(results['by_pair'].items(),
                              key=lambda x: x[1]['net_pips'], reverse=True)

        print(f"\n{'-' * 70}")
        print("  TOP 5 PAIRS (by Net Pips)")
        print(f"{'-' * 70}")
        print(f"  {'Pair':<10} {'Trades':>7} {'Win%':>7} {'NetPips':>10} {'PF':>7}")
        print(f"  {'-'*10} {'-'*7} {'-'*7} {'-'*10} {'-'*7}")
        for pair, ps in pairs_sorted[:5]:
            print(f"  {pair:<10} {ps['trades']:>7} {ps['win_rate']:>6.1f}% "
                  f"{ps['net_pips']:>10.1f} {ps['profit_factor']:>7.2f}")

        print(f"\n{'-' * 70}")
        print("  BOTTOM 5 PAIRS (by Net Pips)")
        print(f"{'-' * 70}")
        print(f"  {'Pair':<10} {'Trades':>7} {'Win%':>7} {'NetPips':>10} {'PF':>7}")
        print(f"  {'-'*10} {'-'*7} {'-'*7} {'-'*10} {'-'*7}")
        for pair, ps in pairs_sorted[-5:]:
            print(f"  {pair:<10} {ps['trades']:>7} {ps['win_rate']:>6.1f}% "
                  f"{ps['net_pips']:>10.1f} {ps['profit_factor']:>7.2f}")

    # Exit Reasons
    if results['by_exit_reason']:
        print(f"\n{'-' * 70}")
        print("  EXIT REASONS")
        print(f"{'-' * 70}")
        print(f"  {'Reason':<20} {'Count':>8} {'%':>8} {'Avg PnL%':>10}")
        print(f"  {'-'*20} {'-'*8} {'-'*8} {'-'*10}")
        for reason, rs in sorted(results['by_exit_reason'].items(),
                                  key=lambda x: x[1]['count'], reverse=True):
            print(f"  {reason:<20} {rs['count']:>8} {rs['pct']:>7.1f}% "
                  f"{rs['avg_pnl_pct']:>9.3f}%")

    print("\n" + "=" * 70)


def main():
    print("Loading daily data...")
    pairs_data = load_all_pairs("data")

    # Filter to only 1440 (daily) pairs - exclude subfolders
    # The loader already handles this via glob("*.csv")
    pairs_data = validate_data(pairs_data)

    print(f"\nLoaded {len(pairs_data)} pairs")
    print(f"Pairs: {', '.join(sorted(pairs_data.keys()))}")

    # Create algorithm
    algo = create_algorithm()
    print(f"\nAlgorithm:")
    print(f"  Baseline: {algo.baseline}")
    print(f"  C1:       {algo.c1}")
    print(f"  C2:       {algo.c2}")
    print(f"  Volume:   {algo.volume}")
    print(f"  Exit:     {algo.exit_indicator}")

    # Create engine and run
    config = DailyConfig()
    engine = DailyBacktestEngine(algo, config)

    print(f"\nRunning backtest on {len(pairs_data)} pairs...")
    results = engine.run(pairs_data)

    print_results(results)

    return results


if __name__ == "__main__":
    main()
