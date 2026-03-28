"""
Phase 4 PURE SL/TP - No Partial, No Trailing
Fair comparison to Phase 3 baseline.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pandas as pd
import numpy as np

from indicators.base import Signal, calculate_atr
from indicators.baselines import ALMA, EhlersSuperSmoother, KAMA, KijunSen
from indicators.confirmations import Stochastic
from data.loader import load_all_pairs, validate_data
from daily.config import DailyConfig
from daily.indicators_c1 import Metro


def run_baseline_pure_sltp(pairs_data, c1, c2, baseline, config,
                           use_atr_distance=True):
    """Baseline + C1 + C2, exit only via SL/TP/baseline-cross. No partial, no trailing."""
    capital = config.INITIAL_CAPITAL
    equity_curve = []
    all_trades = []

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
        return None

    all_dates = sorted(set().union(*[set(df.index) for df in prepared.values()]))
    open_trades = {}
    pending = {}

    for date in all_dates:
        # === Manage open trades ===
        for pair in list(open_trades.keys()):
            if pair not in prepared or date not in prepared[pair].index:
                continue
            df = prepared[pair]
            idx = df.index.get_loc(date)
            trade = open_trades[pair]
            high = df['high'].iloc[idx]
            low = df['low'].iloc[idx]
            close = df['close'].iloc[idx]

            hit = None
            if trade['direction'] == Signal.LONG:
                if low <= trade['sl']:
                    hit = (trade['sl'], 'stop_loss')
                elif high >= trade['tp']:
                    hit = (trade['tp'], 'take_profit')
            else:
                if high >= trade['sl']:
                    hit = (trade['sl'], 'stop_loss')
                elif low <= trade['tp']:
                    hit = (trade['tp'], 'take_profit')

            # Baseline cross exit
            if hit is None and baseline is not None:
                bl_sig = baseline.get_signal(df, idx)
                if bl_sig != Signal.NEUTRAL and bl_sig != trade['direction']:
                    hit = (close, 'baseline_cross')

            if hit:
                trade['exit_price'] = hit[0]
                trade['exit_reason'] = hit[1]
                if trade['direction'] == Signal.LONG:
                    move = trade['exit_price'] - trade['entry_price']
                else:
                    move = trade['entry_price'] - trade['exit_price']
                sl_dist = abs(trade['entry_price'] - trade['sl'])
                if sl_dist > 0:
                    trade['pnl_pct'] = 0.02 * move / sl_dist
                trade['pnl_pips'] = move * 100 if 'JPY' in pair else move * 10000
                capital *= (1 + trade['pnl_pct'])
                all_trades.append(trade)
                del open_trades[pair]

        # === Pending (One-Candle-Rule) ===
        for pair in list(pending.keys()):
            if pair in open_trades:
                del pending[pair]
                continue
            if pair not in prepared or date not in prepared[pair].index:
                pending[pair]['cl'] -= 1
                if pending[pair]['cl'] <= 0:
                    del pending[pair]
                continue

            df = prepared[pair]
            idx = df.index.get_loc(date)
            p = pending[pair]
            p['cl'] -= 1

            close = df['close'].iloc[idx]
            atr = df['atr'].iloc[idx]
            if pd.isna(atr) or atr <= 0:
                del pending[pair]
                continue

            c1s = c1.get_signal(df, idx)
            c2s = c2.get_signal(df, idx)

            if c1s == p['dir'] and c2s == p['dir']:
                if baseline is not None and use_atr_distance:
                    bl_val = baseline.get_baseline_value(df, idx)
                    if pd.notna(bl_val) and abs(close - bl_val) > 1.0 * atr:
                        del pending[pair]
                        continue
                if baseline is not None:
                    trend = baseline.get_trend(df, idx)
                    if trend != p['dir']:
                        del pending[pair]
                        continue

                d = p['dir']
                sl = close - config.SL_ATR * atr if d == Signal.LONG else close + config.SL_ATR * atr
                tp = close + config.TP_ATR * atr if d == Signal.LONG else close - config.TP_ATR * atr
                open_trades[pair] = {
                    'pair': pair, 'direction': d, 'entry_price': close,
                    'sl': sl, 'tp': tp, 'pnl_pct': 0, 'pnl_pips': 0,
                    'exit_price': None, 'exit_reason': None,
                }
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

            if baseline is not None:
                bl_sig = baseline.get_signal(df, idx)
                if bl_sig == Signal.NEUTRAL:
                    continue
                direction = bl_sig
                if use_atr_distance:
                    bl_val = baseline.get_baseline_value(df, idx)
                    if pd.notna(bl_val) and abs(close - bl_val) > 1.0 * atr:
                        continue
            else:
                c1s = c1.get_signal(df, idx)
                if c1s == Signal.NEUTRAL:
                    continue
                if idx > 0:
                    prev = c1.get_signal(df, idx - 1)
                    if prev == c1s:
                        continue
                direction = c1s

            c1s = c1.get_signal(df, idx)
            if c1s != direction:
                continue

            c2s = c2.get_signal(df, idx)
            if c2s == direction:
                sl = close - config.SL_ATR * atr if direction == Signal.LONG else close + config.SL_ATR * atr
                tp = close + config.TP_ATR * atr if direction == Signal.LONG else close - config.TP_ATR * atr
                open_trades[pair] = {
                    'pair': pair, 'direction': direction, 'entry_price': close,
                    'sl': sl, 'tp': tp, 'pnl_pct': 0, 'pnl_pips': 0,
                    'exit_price': None, 'exit_reason': None,
                }
            else:
                pending[pair] = {'dir': direction, 'cl': 1}

        equity_curve.append((date, capital))

    # Close remaining
    for pair, trade in open_trades.items():
        df = prepared[pair]
        trade['exit_price'] = df['close'].iloc[-1]
        trade['exit_reason'] = 'end_of_data'
        if trade['direction'] == Signal.LONG:
            move = trade['exit_price'] - trade['entry_price']
        else:
            move = trade['entry_price'] - trade['exit_price']
        sl_dist = abs(trade['entry_price'] - trade['sl'])
        if sl_dist > 0:
            trade['pnl_pct'] = 0.02 * move / sl_dist
        trade['pnl_pips'] = move * 100 if 'JPY' in pair else move * 10000
        capital *= (1 + trade['pnl_pct'])
        all_trades.append(trade)

    # Results
    wins = [t for t in all_trades if t['pnl_pct'] > 0]
    losses = [t for t in all_trades if t['pnl_pct'] <= 0]
    total = len(all_trades)
    gp = sum(t['pnl_pips'] for t in wins)
    gl = abs(sum(t['pnl_pips'] for t in losses))
    gp_pct = sum(t['pnl_pct'] for t in wins)
    gl_pct = abs(sum(t['pnl_pct'] for t in losses))

    eq_df = pd.DataFrame(equity_curve, columns=['date', 'equity'])
    years = (eq_df['date'].iloc[-1] - eq_df['date'].iloc[0]).days / 365.25
    cagr = ((capital / config.INITIAL_CAPITAL) ** (1 / years) - 1) * 100 if years > 0 and capital > 0 else 0
    eq_df.set_index('date', inplace=True)
    peak = eq_df['equity'].expanding().max()
    dd = ((eq_df['equity'] - peak) / peak).min() * 100

    exit_counts = {}
    for t in all_trades:
        r = t['exit_reason']
        exit_counts[r] = exit_counts.get(r, 0) + 1

    return {
        'trades': total,
        'wr': len(wins) / total * 100 if total > 0 else 0,
        'gp': gp, 'gl': gl, 'net': gp - gl,
        'pf': gp_pct / gl_pct if gl_pct > 0 else 0,
        'cagr': cagr, 'dd': dd, 'final': round(capital, 0),
        'tpy': total / years if years > 0 else 0,
        'exits': exit_counts,
    }


def main():
    print("Loading daily data...")
    pairs_data = load_all_pairs("data")
    pairs_data = validate_data(pairs_data)
    print(f"Loaded {len(pairs_data)} pairs\n")

    config = DailyConfig()

    tests = [
        ('NO BASELINE',          None,                     True),
        ('ALMA(50)',              ALMA(period=50),          True),
        ('ALMA(60)',              ALMA(period=60),          True),
        ('ALMA(70)',              ALMA(period=70),          True),
        ('ALMA(80)',              ALMA(period=80),          True),
        ('ALMA(100)',             ALMA(period=100),         True),
        ('Ehlers-SS(50)',         EhlersSuperSmoother(50),  True),
        ('Ehlers-SS(70)',         EhlersSuperSmoother(70),  True),
        ('Ehlers-SS(100)',        EhlersSuperSmoother(100), True),
        ('KAMA(10)',              KAMA(period=10),          True),
        ('KAMA(20)',              KAMA(period=20),          True),
        ('Kijun(26)',             KijunSen(period=26),      True),
        ('Kijun(52)',             KijunSen(period=52),      True),
        ('ALMA(70) no-dist',      ALMA(period=70),          False),
        ('Ehlers-SS(70) no-dist', EhlersSuperSmoother(70),  False),
        ('Kijun(26) no-dist',     KijunSen(period=26),      False),
    ]

    results = []
    for name, bl, dist in tests:
        c1 = Metro(fast_period=7, slow_period=14)
        c2 = Stochastic(k_period=14, d_period=3, smooth=5)
        print(f"Testing {name}...")
        r = run_baseline_pure_sltp(pairs_data, c1, c2, bl, config, use_atr_distance=dist)
        results.append((name, r))
        if r and r['trades'] > 0:
            print(f"  -> {r['trades']} trades, WR={r['wr']:.1f}%, "
                  f"PF={r['pf']:.2f}, CAGR={r['cagr']:.2f}%, MaxDD={r['dd']:.1f}%")

    results.sort(key=lambda x: x[1]['cagr'] if x[1] else -999, reverse=True)

    print()
    print("=" * 140)
    print("  PHASE 4 (PURE SL/TP) | C1=Metro(7/14) + C2=Stoch(14,3,5)")
    print("  SL=1.5 ATR | TP=1.0 ATR | NO Partial | NO Trailing | Baseline Cross Exit | 2% Risk")
    print("=" * 140)
    hdr = (f"  {'Baseline':<25} {'WR%':>7} {'NetPips':>10} {'GP_Pips':>10} "
           f"{'GL_Pips':>10} {'PF':>7} {'Tr/Yr':>7} {'CAGR%':>8} {'MaxDD%':>8} "
           f"{'Final$':>10} {'Trades':>7}")
    print(hdr)
    print("  " + "-" * 136)

    for name, r in results:
        if r is None or r['trades'] == 0:
            print(f"  {name:<25} NO TRADES")
            continue
        print(f"  {name:<25} {r['wr']:>6.1f}% {r['net']:>10.0f} {r['gp']:>10.0f} "
              f"{r['gl']:>10.0f} {r['pf']:>7.2f} {r['tpy']:>7.1f} "
              f"{r['cagr']:>7.2f}% {r['dd']:>7.1f}% "
              f"{r['final']:>10.0f} {r['trades']:>7}")

    print("=" * 140)

    # Exit reasons top 3
    print("\n  EXIT REASONS (Top 3 by CAGR):")
    for name, r in results[:3]:
        if r is None:
            continue
        print(f"  {name}: {r['exits']}")

    print()


if __name__ == "__main__":
    main()
