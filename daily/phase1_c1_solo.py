"""
Phase 1: C1 Solo Screening - JahidHasan Testing Protocol

Rules:
- ONLY C1 decides entry (signal flip = entry)
- No baseline, no C2, no volume, no exit indicator
- SL = 1.5 x ATR(14), TP = 1.0 x ATR(14)
- Exit ONLY via SL or TP
- KNOCKOUT: Win Rate < 45% -> indicator eliminated

Usage:
    python -m daily.phase1_c1_solo
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pandas as pd
import numpy as np
from typing import List, Dict, Tuple

from indicators.base import Signal, calculate_atr
from indicators.confirmations import CCI
from data.loader import load_all_pairs, validate_data
from daily.config import DailyConfig
from daily.indicators_c1 import (
    UF2018, Metro, Reflex, BHErgodic, KijunSenC1, SSLC1
)


# Benchmark pairs shown individually in output
BENCHMARK_PAIRS = ["EURUSD", "GBPUSD", "AUDUSD", "USDJPY", "USDCHF"]


def run_solo_c1(pairs_data: Dict[str, pd.DataFrame],
                c1_indicator, config: DailyConfig) -> Dict:
    """
    Run solo C1 backtest: only C1 decides entry, exit via SL/TP only.

    Returns per-pair stats and aggregated results.
    """
    all_trades = []
    pair_results = {}

    for pair in config.PAIRS:
        if pair not in pairs_data:
            continue

        df = pairs_data[pair].copy()
        df['atr'] = calculate_atr(df, config.ATR_PERIOD)
        df = c1_indicator.calculate(df)

        trades = _backtest_pair(pair, df, c1_indicator, config)
        all_trades.extend(trades)

        # Per-pair stats
        if trades:
            wins = [t for t in trades if t['pnl'] > 0]
            losses = [t for t in trades if t['pnl'] <= 0]
            years = (df.index[-1] - df.index[0]).days / 365.25
            pair_results[pair] = {
                'trades': len(trades),
                'wins': len(wins),
                'losses': len(losses),
                'win_rate': len(wins) / len(trades) * 100 if trades else 0,
                'trades_per_year': len(trades) / years if years > 0 else 0,
                'gross_profit_pips': sum(t['pnl_pips'] for t in wins),
                'gross_loss_pips': abs(sum(t['pnl_pips'] for t in losses)),
            }

    # Aggregated stats
    if all_trades:
        wins = [t for t in all_trades if t['pnl'] > 0]
        losses = [t for t in all_trades if t['pnl'] <= 0]
        total = len(all_trades)
        win_rate = len(wins) / total * 100

        gp = sum(t['pnl_pips'] for t in wins)
        gl = abs(sum(t['pnl_pips'] for t in losses))

        # Average trades per year across all pairs
        years_list = []
        for pair in pair_results:
            if pair in pairs_data:
                df = pairs_data[pair]
                years_list.append((df.index[-1] - df.index[0]).days / 365.25)
        avg_years = np.mean(years_list) if years_list else 1

        return {
            'total_trades': total,
            'win_rate': win_rate,
            'profit_factor': gp / gl if gl > 0 else float('inf'),
            'gross_profit_pips': gp,
            'gross_loss_pips': gl,
            'net_pips': gp - gl,
            'trades_per_year': total / avg_years if avg_years > 0 else 0,
            'tojo_score': total * (win_rate / 100),
            'by_pair': pair_results,
        }

    return {'total_trades': 0, 'win_rate': 0, 'by_pair': {}}


def _backtest_pair(pair: str, df: pd.DataFrame,
                   c1, config: DailyConfig) -> List[Dict]:
    """Backtest a single pair with solo C1 logic"""
    trades = []
    open_trade = None
    prev_signal = Signal.NEUTRAL

    for i in range(50, len(df)):
        high = df['high'].iloc[i]
        low = df['low'].iloc[i]
        close = df['close'].iloc[i]
        atr = df['atr'].iloc[i]

        # === Manage open trade: check SL/TP ===
        if open_trade is not None:
            hit = _check_sl_tp(open_trade, high, low)
            if hit:
                open_trade['exit_price'] = hit[0]
                open_trade['exit_reason'] = hit[1]
                open_trade['exit_date'] = df.index[i]
                _calc_pnl(open_trade, pair)
                trades.append(open_trade)
                open_trade = None

        # === Check for new entry (signal flip) ===
        if open_trade is None:
            curr_signal = c1.get_signal(df, i)

            if curr_signal != Signal.NEUTRAL and curr_signal != prev_signal:
                if pd.notna(atr) and atr > 0:
                    if curr_signal == Signal.LONG:
                        sl = close - config.SL_ATR * atr
                        tp = close + config.TP_ATR * atr
                    else:
                        sl = close + config.SL_ATR * atr
                        tp = close - config.TP_ATR * atr

                    open_trade = {
                        'pair': pair,
                        'direction': curr_signal,
                        'entry_date': df.index[i],
                        'entry_price': close,
                        'sl': sl,
                        'tp': tp,
                        'atr': atr,
                    }

            # Track last non-NEUTRAL signal
            if curr_signal != Signal.NEUTRAL:
                prev_signal = curr_signal

    # Close remaining at end of data
    if open_trade is not None:
        open_trade['exit_price'] = df['close'].iloc[-1]
        open_trade['exit_reason'] = 'end_of_data'
        open_trade['exit_date'] = df.index[-1]
        _calc_pnl(open_trade, pair)
        trades.append(open_trade)

    return trades


def _check_sl_tp(trade: Dict, high: float, low: float):
    """Check if SL or TP is hit. Returns (price, reason) or None."""
    if trade['direction'] == Signal.LONG:
        if low <= trade['sl']:
            return (trade['sl'], 'stop_loss')
        if high >= trade['tp']:
            return (trade['tp'], 'take_profit')
    else:
        if high >= trade['sl']:
            return (trade['sl'], 'stop_loss')
        if low <= trade['tp']:
            return (trade['tp'], 'take_profit')
    return None


def _calc_pnl(trade: Dict, pair: str):
    """Calculate PnL in pips and as account percent"""
    if trade['direction'] == Signal.LONG:
        move = trade['exit_price'] - trade['entry_price']
    else:
        move = trade['entry_price'] - trade['exit_price']

    if 'JPY' in pair:
        trade['pnl_pips'] = move * 100
    else:
        trade['pnl_pips'] = move * 10000

    sl_dist = abs(trade['entry_price'] - trade['sl'])
    trade['r_multiple'] = move / sl_dist if sl_dist > 0 else 0
    trade['pnl'] = move  # raw price move for win/loss check


def print_comparison(results: List[Tuple[str, Dict]], config: DailyConfig):
    """Print the Phase 1 comparison table"""

    print("\n" + "=" * 130)
    print("  PHASE 1: C1 SOLO SCREENING - JahidHasan Protocol")
    print("  SL=1.5 ATR | TP=1.0 ATR | KNOCKOUT < 45% WR")
    print("=" * 130)

    # Header
    header = f"  {'Indicator':<22}"
    for bp in BENCHMARK_PAIRS:
        header += f" {bp:>8}"
    header += f" {'AvgWR':>8} {'Trades':>7} {'Tr/Yr':>7} {'PF':>7} {'TOJO':>8} {'Status':>10}"
    print(header)
    print("  " + "-" * 126)

    # Sort by TOJO score descending
    sorted_results = sorted(results, key=lambda x: x[1].get('tojo_score', 0), reverse=True)

    for name, res in sorted_results:
        if res['total_trades'] == 0:
            print(f"  {name:<22} {'NO TRADES':>60}")
            continue

        row = f"  {name:<22}"

        # Benchmark pairs WR
        for bp in BENCHMARK_PAIRS:
            if bp in res['by_pair']:
                wr = res['by_pair'][bp]['win_rate']
                row += f" {wr:>7.1f}%"
            else:
                row += f" {'N/A':>8}"

        # Aggregated
        avg_wr = res['win_rate']
        status = "PASS" if avg_wr >= 45 else "KNOCKOUT"

        row += f" {avg_wr:>7.1f}%"
        row += f" {res['total_trades']:>7}"
        row += f" {res['trades_per_year']:>7.1f}"
        row += f" {res['profit_factor']:>7.2f}"
        row += f" {res['tojo_score']:>8.1f}"
        row += f" {status:>10}"

        print(row)

    print("=" * 130)

    # Detailed per-pair breakdown for each indicator
    print("\n\nDETAILED PER-PAIR RESULTS:")
    print("=" * 130)

    for name, res in sorted_results:
        if res['total_trades'] == 0:
            continue

        print(f"\n  {name}")
        print(f"  {'Pair':<10} {'Trades':>7} {'Wins':>6} {'WR%':>7} {'Tr/Yr':>7} "
              f"{'GP_Pips':>10} {'GL_Pips':>10} {'Net_Pips':>10} {'PF':>7}")
        print(f"  {'-'*10} {'-'*7} {'-'*6} {'-'*7} {'-'*7} {'-'*10} {'-'*10} {'-'*10} {'-'*7}")

        pairs_sorted = sorted(res['by_pair'].items(),
                              key=lambda x: x[1]['win_rate'], reverse=True)
        for pair, ps in pairs_sorted:
            gp = ps['gross_profit_pips']
            gl = ps['gross_loss_pips']
            net = gp - gl
            pf = gp / gl if gl > 0 else float('inf')
            print(f"  {pair:<10} {ps['trades']:>7} {ps['wins']:>6} {ps['win_rate']:>6.1f}% "
                  f"{ps['trades_per_year']:>7.1f} {gp:>10.1f} {gl:>10.1f} {net:>10.1f} {pf:>7.2f}")

    print("\n" + "=" * 130)


def main():
    print("Loading daily data...")
    pairs_data = load_all_pairs("data")
    pairs_data = validate_data(pairs_data)
    print(f"Loaded {len(pairs_data)} pairs\n")

    config = DailyConfig()

    # Define all C1 indicators to test
    indicators = [
        ("CCI(20)", CCI(period=20)),
        ("Kijun(24)", KijunSenC1(period=24)),
        ("UF2018(12)", UF2018(period=12)),
        ("Metro(7/14)", Metro(fast_period=7, slow_period=14)),
        ("Reflex(20)", Reflex(period=20)),
        ("BH-Ergodic(25/13/7)", BHErgodic(r=25, s=13, signal_period=7)),
        ("SSL(10)", SSLC1(period=10)),
    ]

    results = []
    for name, indicator in indicators:
        print(f"Testing {name}...")
        res = run_solo_c1(pairs_data, indicator, config)
        results.append((name, res))
        print(f"  -> {res['total_trades']} trades, WR={res['win_rate']:.1f}%, "
              f"PF={res['profit_factor']:.2f}, TOJO={res['tojo_score']:.1f}")

    print_comparison(results, config)

    return results


if __name__ == "__main__":
    main()
