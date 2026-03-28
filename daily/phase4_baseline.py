"""
Phase 4: Baseline Test with best C1+C2 Combo

Best Combo from Phase 3: Metro(7/14) + Stochastic(14,3,5)

Testing:
- Each baseline individually with the combo
- Without baseline as reference
- ATR-Distance-Rule ON/OFF
- Baseline cross as exit signal

Baselines to test:
- ALMA(50,60,70,80,100)
- Ehlers 2-Pole Super Smoother(50,70,100)
- KAMA(10), KAMA(20)
- Kijun-Sen(26,52)
- No Baseline (reference)

Usage:
    python -m daily.phase4_baseline
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional

from indicators.base import Signal, BaselineIndicator, calculate_atr
from indicators.baselines import ALMA, EhlersSuperSmoother, KAMA, KijunSen
from indicators.confirmations import Stochastic
from data.loader import load_all_pairs, validate_data
from daily.config import DailyConfig
from daily.indicators_c1 import Metro

BENCHMARK_PAIRS = ["EURUSD", "GBPUSD", "AUDUSD", "USDJPY", "USDCHF"]


def run_baseline_test(pairs_data: Dict[str, pd.DataFrame],
                      c1, c2,
                      baseline: Optional[BaselineIndicator],
                      config: DailyConfig,
                      use_atr_distance: bool = True,
                      max_atr_distance: float = 1.0) -> Dict:
    """
    Run full baseline + C1 + C2 backtest.

    Entry rules:
    1. Baseline cross signal (or C1 signal if no baseline)
    2. C1 must agree
    3. C2 must agree (One-Candle-Rule)
    4. Price not more than max_atr_distance from baseline (if enabled)

    Exit rules:
    - SL = 1.5 ATR
    - TP = 1.0 ATR (partial close 50%, SL -> break-even)
    - Trailing stop after 2x ATR
    - Baseline cross against position
    """
    capital = config.INITIAL_CAPITAL
    equity_curve = []
    all_trades = []

    # Prepare data
    prepared = {}
    for pair in config.PAIRS:
        if pair not in pairs_data:
            continue
        df = pairs_data[pair].copy()
        df['atr'] = calculate_atr(df, config.ATR_PERIOD)
        df = c1.calculate(df)
        df = c2.calculate(df)
        if baseline is not None:
            df = baseline.calculate(df)
        if len(df) >= 50:
            prepared[pair] = df

    if not prepared:
        return _empty_result()

    all_dates = sorted(set().union(*[set(df.index) for df in prepared.values()]))

    # State
    open_trades = {}   # pair -> trade
    pending = {}       # pair -> {direction, candles_left}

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
            close = df['close'].iloc[idx]
            atr = df['atr'].iloc[idx]

            # --- Check SL ---
            if trade['state'] == 'open':
                sl_hit = _check_sl(trade, high, low)
                if sl_hit:
                    _close_full(trade, date, sl_hit, 'stop_loss', config)
                    capital *= (1 + trade['pnl_pct'])
                    all_trades.append(trade)
                    del open_trades[pair]
                    continue

                # --- Check TP (partial close) ---
                tp_hit = _check_tp(trade, high, low)
                if tp_hit:
                    _partial_close(trade, config)
                    # trade transitions to 'partial', don't delete

                # --- Baseline cross exit (only if state still open) ---
                if trade['state'] == 'open' and baseline is not None:
                    bl_sig = baseline.get_signal(df, idx)
                    if bl_sig != Signal.NEUTRAL and bl_sig != trade['direction']:
                        _close_full(trade, date, close, 'baseline_cross', config)
                        capital *= (1 + trade['pnl_pct'])
                        all_trades.append(trade)
                        del open_trades[pair]
                        continue

            elif trade['state'] == 'partial':
                # Check trailing SL
                sl_hit = _check_sl(trade, high, low)
                if sl_hit:
                    _close_remaining(trade, date, trade['current_sl'], config)
                    capital *= (1 + trade['pnl_pct'])
                    all_trades.append(trade)
                    del open_trades[pair]
                    continue

                # Update trailing SL
                if pd.notna(atr) and atr > 0:
                    if trade['direction'] == Signal.LONG:
                        new_sl = close - atr * config.TRAILING_ACTIVATE_ATR
                        if new_sl > trade['current_sl']:
                            trade['current_sl'] = new_sl
                    else:
                        new_sl = close + atr * config.TRAILING_ACTIVATE_ATR
                        if new_sl < trade['current_sl']:
                            trade['current_sl'] = new_sl

                # Baseline cross exit for partial too
                if baseline is not None:
                    bl_sig = baseline.get_signal(df, idx)
                    if bl_sig != Signal.NEUTRAL and bl_sig != trade['direction']:
                        _close_remaining(trade, date, close, config)
                        capital *= (1 + trade['pnl_pct'])
                        all_trades.append(trade)
                        del open_trades[pair]
                        continue

        # === Check pending (One-Candle-Rule) ===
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

            close = df['close'].iloc[idx]
            atr = df['atr'].iloc[idx]

            if pd.isna(atr) or atr <= 0:
                del pending[pair]
                continue

            # C1 + C2 must agree now
            c1_sig = c1.get_signal(df, idx)
            c2_sig = c2.get_signal(df, idx)

            if c1_sig == p['direction'] and c2_sig == p['direction']:
                # ATR distance check
                if baseline is not None and use_atr_distance:
                    bl_val = baseline.get_baseline_value(df, idx)
                    if pd.notna(bl_val) and abs(close - bl_val) > max_atr_distance * atr:
                        del pending[pair]
                        continue

                # Baseline trend must still agree
                if baseline is not None:
                    trend = baseline.get_trend(df, idx)
                    if trend != p['direction']:
                        del pending[pair]
                        continue

                trade = _create_trade(pair, date, close, atr, p['direction'], config)
                open_trades[pair] = trade

            del pending[pair]

        # === New entries ===
        for pair in prepared:
            if pair in open_trades or pair in pending:
                continue

            df = prepared[pair]
            if date not in df.index:
                continue

            idx = df.index.get_loc(date)
            if idx < 50:
                continue

            close = df['close'].iloc[idx]
            atr = df['atr'].iloc[idx]
            if pd.isna(atr) or atr <= 0:
                continue

            # Determine entry direction
            if baseline is not None:
                # Baseline cross = entry trigger
                bl_sig = baseline.get_signal(df, idx)
                if bl_sig == Signal.NEUTRAL:
                    continue
                direction = bl_sig

                # ATR distance check
                if use_atr_distance:
                    bl_val = baseline.get_baseline_value(df, idx)
                    if pd.notna(bl_val) and abs(close - bl_val) > max_atr_distance * atr:
                        continue
            else:
                # No baseline: C1 signal flip = trigger
                c1_sig = c1.get_signal(df, idx)
                if c1_sig == Signal.NEUTRAL:
                    continue
                # Only enter on C1 flip
                if idx > 0:
                    prev_c1 = c1.get_signal(df, idx - 1)
                    if prev_c1 == c1_sig:
                        continue
                direction = c1_sig

            # C1 must agree
            c1_sig = c1.get_signal(df, idx)
            if c1_sig != direction:
                continue

            # C2 check
            c2_sig = c2.get_signal(df, idx)
            if c2_sig == direction:
                # All agree -> enter
                trade = _create_trade(pair, date, close, atr, direction, config)
                open_trades[pair] = trade
            else:
                # One-Candle-Rule
                pending[pair] = {'direction': direction, 'candles_left': 1}

        equity_curve.append((date, capital))

    # Close remaining
    for pair, trade in open_trades.items():
        df = prepared[pair]
        trade['exit_date'] = df.index[-1]
        trade['exit_price'] = df['close'].iloc[-1]
        trade['exit_reason'] = 'end_of_data'
        _finalize_eod(trade, config)
        capital *= (1 + trade['pnl_pct'])
        all_trades.append(trade)

    return _build_results(all_trades, equity_curve, config, capital, prepared)


# =========================================================================
# Trade helpers
# =========================================================================

def _create_trade(pair, date, close, atr, direction, config):
    if direction == Signal.LONG:
        sl = close - config.SL_ATR * atr
        tp = close + config.TP_ATR * atr
    else:
        sl = close + config.SL_ATR * atr
        tp = close - config.TP_ATR * atr

    return {
        'pair': pair, 'direction': direction,
        'entry_date': date, 'entry_price': close,
        'sl': sl, 'tp': tp, 'initial_sl': sl,
        'current_sl': sl, 'atr': atr,
        'state': 'open',  # open -> partial -> closed
        'holding_days': 0,
        'exit_price': None, 'exit_reason': None, 'exit_date': None,
        'partial_pnl_pct': 0, 'pnl_pct': 0, 'pnl_pips': 0,
    }


def _check_sl(trade, high, low):
    if trade['direction'] == Signal.LONG:
        if low <= trade['current_sl']:
            return trade['current_sl']
    else:
        if high >= trade['current_sl']:
            return trade['current_sl']
    return None


def _check_tp(trade, high, low):
    if trade['direction'] == Signal.LONG:
        if high >= trade['tp']:
            return trade['tp']
    else:
        if low <= trade['tp']:
            return trade['tp']
    return None


def _close_full(trade, date, exit_price, reason, config):
    trade['exit_date'] = date
    trade['exit_price'] = exit_price
    trade['exit_reason'] = reason
    trade['state'] = 'closed'

    sl_dist = abs(trade['entry_price'] - trade['initial_sl'])
    if sl_dist > 0:
        if trade['direction'] == Signal.LONG:
            move = exit_price - trade['entry_price']
        else:
            move = trade['entry_price'] - exit_price
        r = move / sl_dist
        trade['pnl_pct'] = config.RISK_PER_TRADE * r
    trade['pnl_pips'] = _to_pips(trade)


def _partial_close(trade, config):
    """Close 50% at TP, move SL to break-even"""
    sl_dist = abs(trade['entry_price'] - trade['initial_sl'])
    if sl_dist <= 0:
        return

    if trade['direction'] == Signal.LONG:
        move = trade['tp'] - trade['entry_price']
    else:
        move = trade['entry_price'] - trade['tp']

    r_at_tp = move / sl_dist
    trade['partial_pnl_pct'] = config.RISK_PER_TRADE * r_at_tp * config.PARTIAL_CLOSE_PCT

    # Move SL to break-even
    trade['current_sl'] = trade['entry_price']
    trade['state'] = 'partial'


def _close_remaining(trade, date, exit_price, config):
    trade['exit_date'] = date
    trade['exit_price'] = exit_price
    trade['exit_reason'] = 'trailing_stop' if exit_price == trade['current_sl'] else 'baseline_cross'
    trade['state'] = 'closed'

    sl_dist = abs(trade['entry_price'] - trade['initial_sl'])
    if sl_dist > 0:
        if trade['direction'] == Signal.LONG:
            remaining_move = exit_price - trade['entry_price']
        else:
            remaining_move = trade['entry_price'] - exit_price
        remaining_r = remaining_move / sl_dist
        remaining_pnl = config.RISK_PER_TRADE * remaining_r * (1 - config.PARTIAL_CLOSE_PCT)
        trade['pnl_pct'] = trade['partial_pnl_pct'] + remaining_pnl
    else:
        trade['pnl_pct'] = trade['partial_pnl_pct']

    trade['pnl_pips'] = _to_pips(trade)


def _finalize_eod(trade, config):
    """Finalize end-of-data trade"""
    sl_dist = abs(trade['entry_price'] - trade['initial_sl'])
    if sl_dist <= 0:
        return

    if trade['direction'] == Signal.LONG:
        move = trade['exit_price'] - trade['entry_price']
    else:
        move = trade['entry_price'] - trade['exit_price']

    if trade['state'] == 'partial':
        remaining_r = move / sl_dist
        remaining_pnl = config.RISK_PER_TRADE * remaining_r * (1 - config.PARTIAL_CLOSE_PCT)
        trade['pnl_pct'] = trade['partial_pnl_pct'] + remaining_pnl
    else:
        r = move / sl_dist
        trade['pnl_pct'] = config.RISK_PER_TRADE * r

    trade['pnl_pips'] = _to_pips(trade)


def _to_pips(trade):
    if trade['exit_price'] is None:
        return 0
    if trade['direction'] == Signal.LONG:
        move = trade['exit_price'] - trade['entry_price']
    else:
        move = trade['entry_price'] - trade['exit_price']
    return move * 100 if 'JPY' in trade['pair'] else move * 10000


def _empty_result():
    return {'total_trades': 0, 'win_rate': 0, 'by_pair': {},
            'cagr': 0, 'gross_profit_pips': 0, 'net_profit_pips': 0,
            'profit_factor': 0, 'max_dd': 0, 'trades_per_year': 0,
            'final_capital': 0, 'total_return': 0}


def _build_results(all_trades, equity_curve, config, final_capital, prepared):
    if not all_trades:
        return _empty_result()

    wins = [t for t in all_trades if t['pnl_pct'] > 0]
    losses = [t for t in all_trades if t['pnl_pct'] <= 0]
    total = len(all_trades)

    gp_pips = sum(t['pnl_pips'] for t in wins)
    gl_pips = abs(sum(t['pnl_pips'] for t in losses))
    gp_pct = sum(t['pnl_pct'] for t in wins)
    gl_pct = abs(sum(t['pnl_pct'] for t in losses))

    eq_df = pd.DataFrame(equity_curve, columns=['date', 'equity'])
    years = (eq_df['date'].iloc[-1] - eq_df['date'].iloc[0]).days / 365.25 if len(eq_df) > 1 else 1
    cagr = ((final_capital / config.INITIAL_CAPITAL) ** (1 / years) - 1) if years > 0 and final_capital > 0 else 0

    eq_df.set_index('date', inplace=True)
    peak = eq_df['equity'].expanding().max()
    dd = (eq_df['equity'] - peak) / peak
    max_dd = dd.min()

    # Exit reason breakdown
    exit_stats = {}
    for t in all_trades:
        r = t.get('exit_reason', 'unknown')
        if r not in exit_stats:
            exit_stats[r] = {'count': 0, 'pnl_sum': 0}
        exit_stats[r]['count'] += 1
        exit_stats[r]['pnl_sum'] += t['pnl_pct']

    # Per pair
    pair_results = {}
    for pair in set(t['pair'] for t in all_trades):
        pt = [t for t in all_trades if t['pair'] == pair]
        pw = [t for t in pt if t['pnl_pct'] > 0]
        gp = sum(t['pnl_pips'] for t in pw)
        gl = abs(sum(t['pnl_pips'] for t in pt if t['pnl_pct'] <= 0))
        pair_results[pair] = {
            'trades': len(pt), 'wins': len(pw),
            'win_rate': len(pw) / len(pt) * 100 if pt else 0,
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
        'final_capital': round(final_capital, 2),
        'trades_per_year': total / years if years > 0 else 0,
        'years': years,
        'by_pair': pair_results,
        'by_exit_reason': exit_stats,
    }


def main():
    print("Loading daily data...")
    pairs_data = load_all_pairs("data")
    pairs_data = validate_data(pairs_data)
    print(f"Loaded {len(pairs_data)} pairs\n")

    config = DailyConfig()

    # Best C1+C2 from Phase 3
    c1 = Metro(fast_period=7, slow_period=14)
    c2 = Stochastic(k_period=14, d_period=3, smooth=5)

    print("C1: Metro(7/14)")
    print("C2: Stochastic(14,3,5)")
    print()

    # Define baseline tests
    tests = [
        # Reference: no baseline
        ("NO BASELINE", None, True),

        # ALMA variants
        ("ALMA(50)", ALMA(period=50), True),
        ("ALMA(60)", ALMA(period=60), True),
        ("ALMA(70)", ALMA(period=70), True),
        ("ALMA(80)", ALMA(period=80), True),
        ("ALMA(100)", ALMA(period=100), True),

        # Ehlers Super Smoother
        ("Ehlers-SS(50)", EhlersSuperSmoother(period=50), True),
        ("Ehlers-SS(70)", EhlersSuperSmoother(period=70), True),
        ("Ehlers-SS(100)", EhlersSuperSmoother(period=100), True),

        # KAMA
        ("KAMA(10)", KAMA(period=10), True),
        ("KAMA(20)", KAMA(period=20), True),

        # Kijun-Sen
        ("Kijun(26)", KijunSen(period=26), True),
        ("Kijun(52)", KijunSen(period=52), True),

        # ATR Distance OFF tests for top baselines
        ("ALMA(70) no-dist", ALMA(period=70), False),
        ("Ehlers-SS(70) no-dist", EhlersSuperSmoother(period=70), False),
        ("Kijun(26) no-dist", KijunSen(period=26), False),
    ]

    results = []
    for name, baseline, use_dist in tests:
        dist_label = "" if use_dist or baseline is None else " [no ATR-dist]"
        print(f"Testing {name}{dist_label}...")
        res = run_baseline_test(pairs_data, c1, c2, baseline, config,
                                use_atr_distance=use_dist)
        results.append((name, res))
        if res['total_trades'] > 0:
            print(f"  -> {res['total_trades']} trades, WR={res['win_rate']:.1f}%, "
                  f"PF={res['profit_factor']:.2f}, CAGR={res['cagr']:.2f}%, "
                  f"MaxDD={res['max_dd']:.1f}%")

    # Print results
    print("\n" + "=" * 145)
    print("  PHASE 4: BASELINE TEST | C1=Metro(7/14) + C2=Stoch(14,3,5)")
    print("  Partial Close 50% at TP | Trailing SL 2xATR | Baseline Cross Exit")
    print("=" * 145)

    header = (f"  {'Baseline':<25} {'WR%':>7} {'NetPips':>10} {'GP_Pips':>10} "
              f"{'GL_Pips':>10} {'PF':>7} {'Tr/Yr':>7} {'CAGR%':>8} {'MaxDD%':>8} "
              f"{'Final$':>10} {'Trades':>7}")
    print(header)
    print("  " + "-" * 141)

    # Sort by CAGR
    sorted_results = sorted(results, key=lambda x: x[1].get('cagr', -999), reverse=True)

    for name, res in sorted_results:
        if res['total_trades'] == 0:
            print(f"  {name:<25} NO TRADES")
            continue

        row = (f"  {name:<25} {res['win_rate']:>6.1f}% {res['net_profit_pips']:>10.0f} "
               f"{res['gross_profit_pips']:>10.0f} {res['gross_loss_pips']:>10.0f} "
               f"{res['profit_factor']:>7.2f} {res['trades_per_year']:>7.1f} "
               f"{res['cagr']:>7.2f}% {res['max_dd']:>7.1f}% "
               f"{res['final_capital']:>10.0f} {res['total_trades']:>7}")
        print(row)

    print("=" * 145)

    # Exit reason for top 3
    print("\n  EXIT REASONS (Top 3 by CAGR):")
    for name, res in sorted_results[:3]:
        if not res.get('by_exit_reason'):
            continue
        print(f"\n  {name}:")
        for reason, stats in sorted(res['by_exit_reason'].items(),
                                     key=lambda x: x[1]['count'], reverse=True):
            avg = stats['pnl_sum'] / stats['count'] * 100 if stats['count'] > 0 else 0
            print(f"    {reason:<20} {stats['count']:>6} trades  avg={avg:>7.2f}%")

    # Per-pair for best
    if sorted_results:
        best_name, best_res = sorted_results[0]
        if best_res.get('by_pair'):
            print(f"\n  BEST BASELINE: {best_name} - PER PAIR:")
            print(f"  {'Pair':<10} {'Trades':>7} {'WR%':>7} {'NetPips':>10} {'PF':>7}")
            print(f"  {'-'*10} {'-'*7} {'-'*7} {'-'*10} {'-'*7}")
            for pair, ps in sorted(best_res['by_pair'].items(),
                                    key=lambda x: x[1]['net_pips'], reverse=True):
                print(f"  {pair:<10} {ps['trades']:>7} {ps['win_rate']:>6.1f}% "
                      f"{ps['net_pips']:>10.1f} {ps['pf']:>7.2f}")

    print("\n" + "=" * 145)
    return results


if __name__ == "__main__":
    main()
