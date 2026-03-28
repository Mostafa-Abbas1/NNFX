"""
NNFX Backtesting System - Main Entry Point

Usage:
    python main.py

This script runs a backtest with the configured algorithm and outputs results.
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from data import load_all_pairs, filter_date_range, validate_data
from indicators import get_indicator, list_indicators
from backtest import BacktestEngine, Algorithm
from results import print_results, save_results, analyze_by_pair
import config


def create_algorithm(
    baseline: str = "kijun_sen",
    baseline_params: dict = None,
    c1: str = "macd",
    c1_params: dict = None,
    c2: str = "rsi",
    c2_params: dict = None,
    volume: str = "wae",
    volume_params: dict = None,
    exit_ind: str = "ssl",
    exit_params: dict = None
) -> Algorithm:
    """
    Create an NNFX Algorithm with specified indicators.

    Example:
        algo = create_algorithm(
            baseline="kijun_sen",
            baseline_params={"period": 26},
            c1="macd",
            c2="rsi",
            volume="wae",
            exit_ind="ssl"
        )
    """
    return Algorithm(
        baseline=get_indicator('baseline', baseline, **(baseline_params or {})),
        confirmation_1=get_indicator('confirmation', c1, **(c1_params or {})),
        confirmation_2=get_indicator('confirmation', c2, **(c2_params or {})),
        volume=get_indicator('volume', volume, **(volume_params or {})),
        exit_indicator=get_indicator('exit', exit_ind, **(exit_params or {}))
    )


def run_single_backtest():
    """Run a single backtest with current configuration"""

    print("\n" + "=" * 60)
    print("  NNFX BACKTESTING SYSTEM")
    print("=" * 60)

    # Load data
    print("\n[1/4] Loading data...")
    pairs_data = load_all_pairs("data")

    if not pairs_data:
        print("ERROR: No data files found in 'data' directory!")
        print("Please add CSV files with OHLC data.")
        return None

    # Validate data
    print("\n[2/4] Validating data...")
    pairs_data = validate_data(pairs_data)

    # Filter date range
    print(f"\n[3/4] Filtering to date range: {config.START_DATE} to {config.END_DATE}")
    for pair in pairs_data:
        pairs_data[pair] = filter_date_range(
            pairs_data[pair],
            config.START_DATE,
            config.END_DATE
        )

    # Create algorithm
    print("\n[4/4] Running backtest...")
    algo = create_algorithm(
        baseline=config.ALGORITHM['baseline']['name'],
        baseline_params={'period': config.ALGORITHM['baseline']['period']},
        c1=config.ALGORITHM['confirmation_1']['name'],
        c1_params=config.ALGORITHM['confirmation_1']['params'],
        c2=config.ALGORITHM['confirmation_2']['name'],
        c2_params=config.ALGORITHM['confirmation_2']['params'],
        volume=config.ALGORITHM['volume']['name'],
        exit_ind=config.ALGORITHM['exit']['name']
    )

    # Run backtest
    engine = BacktestEngine(algo)
    results = engine.run(pairs_data)

    # Print results
    print_results(results, "Default NNFX Configuration")

    # Analyze by pair
    if 'trades_df' in results and len(results['trades_df']) > 0:
        print("\n\nPERFORMANCE BY PAIR:")
        print("-" * 60)
        pair_analysis = analyze_by_pair(results['trades_df'])
        print(pair_analysis.to_string())

    # Save results
    if config.SAVE_TRADES:
        save_results(results)

    return results


def run_optimization():
    """
    Run optimization to find best indicator combinations.
    Tests multiple configurations and compares results.
    """
    from results import compare_algorithms

    print("\n" + "=" * 60)
    print("  NNFX OPTIMIZATION")
    print("=" * 60)

    # Load data once
    print("\nLoading data...")
    pairs_data = load_all_pairs("data")
    pairs_data = validate_data(pairs_data)

    for pair in pairs_data:
        pairs_data[pair] = filter_date_range(
            pairs_data[pair],
            config.START_DATE,
            config.END_DATE
        )

    # Define configurations to test
    configurations = [
        {
            "name": "Kijun + MACD + RSI",
            "baseline": "kijun_sen",
            "c1": "macd",
            "c2": "rsi",
            "volume": "wae",
            "exit": "ssl"
        },
        {
            "name": "HMA + CCI + Stoch",
            "baseline": "hma",
            "c1": "cci",
            "c2": "stochastic",
            "volume": "wae",
            "exit": "rex"
        },
        {
            "name": "ALMA + ADX + AO",
            "baseline": "alma",
            "c1": "adx",
            "c2": "ao",
            "volume": "tdfi",
            "exit": "halftrend"
        },
        {
            "name": "McGinley + MACD + CCI",
            "baseline": "mcginley",
            "c1": "macd",
            "c2": "cci",
            "volume": "wae",
            "exit": "ssl"
        },
    ]

    results_list = []
    names = []

    for cfg in configurations:
        print(f"\nTesting: {cfg['name']}...")

        algo = create_algorithm(
            baseline=cfg['baseline'],
            c1=cfg['c1'],
            c2=cfg['c2'],
            volume=cfg['volume'],
            exit_ind=cfg['exit']
        )

        engine = BacktestEngine(algo)
        results = engine.run(pairs_data)

        results_list.append(results)
        names.append(cfg['name'])

        print(f"  -> {results['total_trades']} trades, "
              f"{results['win_rate']*100:.1f}% win rate, "
              f"{results['total_return_pct']:.1f}% return")

    # Compare all
    print("\n\n" + "=" * 60)
    print("  COMPARISON")
    print("=" * 60)

    comparison = compare_algorithms(results_list, names)
    print("\n" + comparison.to_string(index=False))

    return comparison


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="NNFX Backtesting System")
    parser.add_argument('--optimize', action='store_true', help='Run optimization')
    parser.add_argument('--list', action='store_true', help='List available indicators')

    args = parser.parse_args()

    if args.list:
        list_indicators()
    elif args.optimize:
        run_optimization()
    else:
        run_single_backtest()
