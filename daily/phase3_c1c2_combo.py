"""
Phase 3: C1 + C2 Kombinations-Test (JahidHasan Stage 2)

Rules:
- Entry ONLY when C1 AND C2 agree on direction
- One-Candle-Rule: C1 signals but C2 disagrees -> wait 1 candle
- SL = 1.5 x ATR(14), TP = 1.0 x ATR(14)
- No baseline, no volume, no exit indicator
- 2% risk per trade for equity/CAGR calculation

Key metrics (JahidHasan):
- Gross Profit (PRIMARY metric, not WR)
- C2 should NOT reduce Gross Profit by more than 10-15% vs C1-solo
- CAGR, PF, WR secondary

Usage:
    python -m daily.phase3_c1c2_combo
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional

from indicators.base import Signal, calculate_atr
from indicators.confirmations import CCI, Stochastic
from data.loader import load_all_pairs, validate_data
from daily.config import DailyConfig
from daily.indicators_c1 import UF2018, Metro, KijunSenC1, SSLC1, BHErgodic
from daily.indicators_c2 import Coral, MACD4C, MetroSlow, UF2018Slow

BENCHMARK_PAIRS = ["EURUSD", "GBPUSD", "AUDUSD", "USDJPY", "USDCHF"]


def run_c1c2_combo(pairs_data: Dict[str, pd.DataFrame],
                   c1_indicator, c2_indicator,
                   config: DailyConfig) -> Dict:
    """
    Run C1+C2 combo backtest with One-Candle-Rule and equity tracking.
    """
    all_trades = []
    pair_results = {}
    capital = config.INITIAL_CAPITAL
    equity_curve = []

    # Prepare data for all pairs
    prepared = {}
    for pair in config.PAIRS:
        if pair not in pairs_data:
            continue
        df = pairs_data[pair].copy()
        df['atr'] = calculate_atr(df, config.ATR_PERIOD)
        df = c1_indicator.calculate(df)
        df = c2_indicator.calculate(df)
        if len(df) >= 50:
            prepared[pair] = df

    if not prepared:
        return {'total_trades': 0, 'win_rate': 0, 'by_pair': {},
                'cagr': 0, 'gross_profit_pips': 0}

    # Collect all dates
    all_dates = sorted(set().union(*[set(df.index) for df in prepared.values()]))

    # State
    open_trades = {}      # pair -> trade dict
    pending = {}          # pair -> {direction, candles_left}

    for date in all_dates:

        # === Manage open trades ===
        for pair in list(open_trades.keys()):
            if pair not in prepared or date not in prepared[pair].index:
                continue

            df = prepared[pair]
            idx = df.index.get_loc(date)
            trade = open_trades[pair]
            trade['holding_days'] += 1

            high = df['high'].iloc[idx]
            low = df['low'].iloc[idx]

            hit = _check_sl_tp(trade, high, low)
            if hit:
                trade['exit_price'] = hit[0]
                trade['exit_reason'] = hit[1]
                trade['exit_date'] = date

                # PnL
                _calc_pnl(trade)

                # Apply to capital
                capital *= (1 + trade['pnl_pct'])
                all_trades.append(trade)
                del open_trades[pair]

        # === Check pending signals (One-Candle-Rule) ===
        for pair in list(pending.keys()):
            if pair in open_trades:
                del pending[pair]
                continue

            if pair not in prepared or date not in prepared[pair].index:
                pending[pair]['candles_left'] -= 1
                if pending[pair]['candles_left'] <= 0:
                    del pending[pair]
                continue

            df = prepared[pair]
            idx = df.index.get_loc(date)
            p = pending[pair]
            p['candles_left'] -= 1

            # C1 must still agree
            c1_sig = c1_indicator.get_signal(df, idx)
            c2_sig = c2_indicator.get_signal(df, idx)

            if c1_sig == p['direction'] and c2_sig == p['direction']:
                # Both agree now -> enter
                close = df['close'].iloc[idx]
                atr = df['atr'].iloc[idx]
                if pd.notna(atr) and atr > 0:
                    trade = _create_trade(pair, date, close, atr, p['direction'], config)
                    open_trades[pair] = trade

            del pending[pair]

        # === Look for new entries ===
        for pair in prepared:
            if pair in open_trades or pair in pending:
                continue

            df = prepared[pair]
            if date not in df.index:
                continue

            idx = df.index.get_loc(date)
            if idx < 50:
                continue

            c1_sig = c1_indicator.get_signal(df, idx)
            if c1_sig == Signal.NEUTRAL:
                continue

            c2_sig = c2_indicator.get_signal(df, idx)
            close = df['close'].iloc[idx]
            atr = df['atr'].iloc[idx]

            if pd.isna(atr) or atr <= 0:
                continue

            if c2_sig == c1_sig:
                # Both agree -> immediate entry
                trade = _create_trade(pair, date, close, atr, c1_sig, config)
                open_trades[pair] = trade
            else:
                # C1 signals but C2 doesn't -> One-Candle-Rule
                pending[pair] = {
                    'direction': c1_sig,
                    'candles_left': 1,
                }

        equity_curve.append((date, capital))

    # Close remaining
    for pair, trade in open_trades.items():
        df = prepared[pair]
        trade['exit_price'] = df['close'].iloc[-1]
        trade['exit_reason'] = 'end_of_data'
        trade['exit_date'] = df.index[-1]
        _calc_pnl(trade)
        capital *= (1 + trade['pnl_pct'])
        all_trades.append(trade)

    return _build_results(all_trades, equity_curve, config, capital, prepared)


def _create_trade(pair, date, close, atr, direction, config):
    if direction == Signal.LONG:
        sl = close - config.SL_ATR * atr
        tp = close + config.TP_ATR * atr
    else:
        sl = close + config.SL_ATR * atr
        tp = close - config.TP_ATR * atr

    return {
        'pair': pair,
        'direction': direction,
        'entry_date': date,
        'entry_price': close,
        'sl': sl,
        'tp': tp,
        'atr': atr,
        'holding_days': 0,
        'exit_price': None,
        'exit_reason': None,
        'exit_date': None,
        'pnl_pips': 0,
        'pnl_pct': 0,
        'r_multiple': 0,
    }


def _check_sl_tp(trade, high, low):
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


def _calc_pnl(trade):
    if trade['direction'] == Signal.LONG:
        move = trade['exit_price'] - trade['entry_price']
    else:
        move = trade['entry_price'] - trade['exit_price']

    if 'JPY' in trade['pair']:
        trade['pnl_pips'] = move * 100
    else:
        trade['pnl_pips'] = move * 10000

    sl_dist = abs(trade['entry_price'] - trade['sl'])
    if sl_dist > 0:
        trade['r_multiple'] = move / sl_dist
        trade['pnl_pct'] = 0.02 * trade['r_multiple']  # 2% risk
    else:
        trade['r_multiple'] = 0
        trade['pnl_pct'] = 0


def _build_results(all_trades, equity_curve, config, final_capital, prepared):
    if not all_trades:
        return {'total_trades': 0, 'win_rate': 0, 'by_pair': {},
                'cagr': 0, 'gross_profit_pips': 0}

    wins = [t for t in all_trades if t['pnl_pips'] > 0]
    losses = [t for t in all_trades if t['pnl_pips'] <= 0]
    total = len(all_trades)

    gp_pips = sum(t['pnl_pips'] for t in wins)
    gl_pips = abs(sum(t['pnl_pips'] for t in losses))
    gp_pct = sum(t['pnl_pct'] for t in wins)
    gl_pct = abs(sum(t['pnl_pct'] for t in losses))

    # CAGR
    eq_df = pd.DataFrame(equity_curve, columns=['date', 'equity'])
    if len(eq_df) > 1:
        years = (eq_df['date'].iloc[-1] - eq_df['date'].iloc[0]).days / 365.25
        if years > 0 and final_capital > 0:
            cagr = (final_capital / config.INITIAL_CAPITAL) ** (1 / years) - 1
        else:
            cagr = 0
    else:
        cagr = 0
        years = 1

    # Max DD
    eq_df.set_index('date', inplace=True)
    peak = eq_df['equity'].expanding().max()
    dd = (eq_df['equity'] - peak) / peak
    max_dd = dd.min()

    # Trades per year
    avg_years = years if years > 0 else 1
    tpy = total / avg_years

    # Per pair
    pair_results = {}
    for pair in set(t['pair'] for t in all_trades):
        pt = [t for t in all_trades if t['pair'] == pair]
        pw = [t for t in pt if t['pnl_pips'] > 0]
        pl = [t for t in pt if t['pnl_pips'] <= 0]
        gp = sum(t['pnl_pips'] for t in pw)
        gl = abs(sum(t['pnl_pips'] for t in pl))
        df = prepared.get(pair)
        pair_years = (df.index[-1] - df.index[0]).days / 365.25 if df is not None else years
        pair_results[pair] = {
            'trades': len(pt),
            'wins': len(pw),
            'win_rate': len(pw) / len(pt) * 100 if pt else 0,
            'trades_per_year': len(pt) / pair_years if pair_years > 0 else 0,
            'gross_profit_pips': gp,
            'gross_loss_pips': gl,
            'net_pips': gp - gl,
            'pf': gp / gl if gl > 0 else float('inf'),
        }

    return {
        'total_trades': total,
        'win_rate': len(wins) / total * 100 if total > 0 else 0,
        'gross_profit_pips': gp_pips,
        'gross_loss_pips': gl_pips,
        'net_profit_pips': gp_pips - gl_pips,
        'profit_factor': gp_pct / gl_pct if gl_pct > 0 else float('inf'),
        'cagr': cagr * 100,
        'max_dd': max_dd * 100,
        'total_return': (final_capital / config.INITIAL_CAPITAL - 1) * 100,
        'final_capital': final_capital,
        'trades_per_year': tpy,
        'tojo_score': total * (len(wins) / total) if total > 0 else 0,
        'years': years,
        'by_pair': pair_results,
    }


def print_combo_results(results: List[Tuple[str, Dict]]):
    """Print Phase 3 comparison table"""

    print("\n" + "=" * 140)
    print("  PHASE 3: C1 + C2 KOMBINATIONS-TEST (JahidHasan Stage 2)")
    print("  Entry: C1 AND C2 agree | One-Candle-Rule | SL=1.5 ATR | TP=1.0 ATR | 2% Risk")
    print("  KEY METRIC: Gross Profit (not WR!)")
    print("=" * 140)

    header = (f"  {'Combo':<30} {'WR%':>7} {'GP_Pips':>10} {'GL_Pips':>10} "
              f"{'Net_Pips':>10} {'PF':>7} {'Tr/Yr':>7} {'CAGR%':>8} {'MaxDD%':>8} "
              f"{'Final$':>10} {'Trades':>7}")
    print(header)
    print("  " + "-" * 136)

    # Sort by Gross Profit descending
    sorted_results = sorted(results,
                            key=lambda x: x[1].get('gross_profit_pips', 0),
                            reverse=True)

    for name, res in sorted_results:
        if res['total_trades'] == 0:
            print(f"  {name:<30} NO TRADES")
            continue

        row = (f"  {name:<30} {res['win_rate']:>6.1f}% {res['gross_profit_pips']:>10.0f} "
               f"{res['gross_loss_pips']:>10.0f} {res['net_profit_pips']:>10.0f} "
               f"{res['profit_factor']:>7.2f} {res['trades_per_year']:>7.1f} "
               f"{res['cagr']:>7.2f}% {res['max_dd']:>7.2f}% "
               f"{res['final_capital']:>10.0f} {res['total_trades']:>7}")
        print(row)

    print("=" * 140)

    # Per-pair for top 3
    print("\n  TOP 3 COMBOS - PER-PAIR DETAIL:")
    print("=" * 140)

    for name, res in sorted_results[:3]:
        if res['total_trades'] == 0:
            continue
        print(f"\n  {name}  |  WR={res['win_rate']:.1f}%  PF={res['profit_factor']:.2f}  "
              f"CAGR={res['cagr']:.2f}%  MaxDD={res['max_dd']:.2f}%")
        print(f"  {'Pair':<10} {'Trades':>7} {'WR%':>7} {'GP_Pips':>10} {'GL_Pips':>10} "
              f"{'Net_Pips':>10} {'PF':>7} {'Tr/Yr':>7}")
        print(f"  {'-'*10} {'-'*7} {'-'*7} {'-'*10} {'-'*10} {'-'*10} {'-'*7} {'-'*7}")

        pairs_sorted = sorted(res['by_pair'].items(),
                              key=lambda x: x[1]['net_pips'], reverse=True)
        for pair, ps in pairs_sorted:
            print(f"  {pair:<10} {ps['trades']:>7} {ps['win_rate']:>6.1f}% "
                  f"{ps['gross_profit_pips']:>10.1f} {ps['gross_loss_pips']:>10.1f} "
                  f"{ps['net_pips']:>10.1f} {ps['pf']:>7.2f} {ps['trades_per_year']:>7.1f}")

    print("\n" + "=" * 140)


def main():
    print("Loading daily data...")
    pairs_data = load_all_pairs("data")
    pairs_data = validate_data(pairs_data)
    print(f"Loaded {len(pairs_data)} pairs\n")

    config = DailyConfig()

    # =================================================================
    # Define all C1 + C2 combinations
    # =================================================================
    combos = [
        # --- Gruppe 1: Top C1 + Stochastic ---
        ("SSL + Stoch(14,3,5)",
         SSLC1(period=10), Stochastic(k_period=14, d_period=3, smooth=5)),
        ("BH-Ergo + Stoch(14,3,5)",
         BHErgodic(r=25, s=13, signal_period=7), Stochastic(k_period=14, d_period=3, smooth=5)),
        ("Kijun + Stoch(14,3,5)",
         KijunSenC1(period=24), Stochastic(k_period=14, d_period=3, smooth=5)),

        # --- Gruppe 2: CCI(20) + Top C2 ---
        ("CCI + MACD4C(12/26/9)",
         CCI(period=20), MACD4C(fast=12, slow=26, signal=9)),
        ("CCI + MACD4C(19/39/9)",
         CCI(period=20), MACD4C(fast=19, slow=39, signal=9)),
        ("CCI + UF2018-Slow(30)",
         CCI(period=20), UF2018Slow(period=30)),

        # --- Gruppe 3: Community Combos ---
        ("UF2018 + Coral(21)",
         UF2018(period=12), Coral(period=21, cd=0.4)),
        ("Metro + Stoch(14,3,5)",
         Metro(fast_period=7, slow_period=14), Stochastic(k_period=14, d_period=3, smooth=5)),
        ("CCI + UF2018-Slow(20)",
         CCI(period=20), UF2018Slow(period=20)),
        ("SSL + MetroSlow(21/42)",
         SSLC1(period=10), MetroSlow(fast_period=21, slow_period=42)),

        # --- Extras: cross-family combos ---
        ("SSL + MACD4C(12/26/9)",
         SSLC1(period=10), MACD4C(fast=12, slow=26, signal=9)),
        ("BH-Ergo + MACD4C(12/26/9)",
         BHErgodic(r=25, s=13, signal_period=7), MACD4C(fast=12, slow=26, signal=9)),
        ("Kijun + MACD4C(12/26/9)",
         KijunSenC1(period=24), MACD4C(fast=12, slow=26, signal=9)),
    ]

    results = []
    for name, c1, c2 in combos:
        print(f"Testing {name}...")
        res = run_c1c2_combo(pairs_data, c1, c2, config)
        results.append((name, res))
        if res['total_trades'] > 0:
            print(f"  -> {res['total_trades']} trades, WR={res['win_rate']:.1f}%, "
                  f"GP={res['gross_profit_pips']:.0f} pips, "
                  f"PF={res['profit_factor']:.2f}, CAGR={res['cagr']:.2f}%")

    print_combo_results(results)

    return results


if __name__ == "__main__":
    main()
