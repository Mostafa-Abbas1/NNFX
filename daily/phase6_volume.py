"""
Phase 6: Volume Indicator Test

Base system: Metro(7/14) + Stoch(14,3,5) + Kijun(26) no-dist + Chandelier(22,2.0)
Testing each volume filter on top of this.

Volume acts as a FILTER: no trade if volume insufficient.
One-Candle-Rule applies to volume too.

Usage:
    python -m daily.phase6_volume
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pandas as pd
import numpy as np

from indicators.base import Signal, calculate_atr
from indicators.baselines import KijunSen
from indicators.confirmations import Stochastic
from indicators.volume import WAE, TDFI, NormalizedVolume, ATRVolatility
from data.loader import load_all_pairs, validate_data
from daily.config import DailyConfig
from daily.indicators_c1 import Metro
from daily.indicators_exit import ChandelierExit


def run_volume_test(pairs_data, c1, c2, baseline, exit_ind, volume_ind,
                    config):
    """
    Full backtest with volume filter.
    Entry: baseline cross + C1 + C2 + volume must all agree.
    One-Candle-Rule: if C2 or volume missing, wait 1 candle.
    Exit: SL, exit indicator, baseline cross, TP (priority order).
    """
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
        df = baseline.calculate(df)
        df = exit_ind.calculate(df)
        if volume_ind is not None:
            df = volume_ind.calculate(df)
        if len(df) >= 50:
            prepared[pair] = df

    if not prepared:
        return _empty()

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
            # 1. SL
            if trade['direction'] == Signal.LONG:
                if low <= trade['sl']:
                    hit = (trade['sl'], 'stop_loss')
            else:
                if high >= trade['sl']:
                    hit = (trade['sl'], 'stop_loss')

            # 2. Exit indicator
            if hit is None:
                if exit_ind.should_exit(df, idx, trade['direction']):
                    hit = (close, 'exit_indicator')

            # 3. Baseline cross
            if hit is None:
                bl_sig = baseline.get_signal(df, idx)
                if bl_sig != Signal.NEUTRAL and bl_sig != trade['direction']:
                    hit = (close, 'baseline_cross')

            # 4. TP
            if hit is None:
                if trade['direction'] == Signal.LONG:
                    if high >= trade['tp']:
                        hit = (trade['tp'], 'take_profit')
                else:
                    if low <= trade['tp']:
                        hit = (trade['tp'], 'take_profit')

            if hit:
                trade['exit_price'] = hit[0]
                trade['exit_reason'] = hit[1]
                _calc_pnl(trade)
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
            trend = baseline.get_trend(df, idx)

            vol_ok = True
            if volume_ind is not None:
                vol_ok = volume_ind.has_volume(df, idx)

            if c1s == p['dir'] and c2s == p['dir'] and trend == p['dir'] and vol_ok:
                trade = _make_trade(pair, close, atr, p['dir'], config)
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

            # Baseline cross = entry trigger
            bl_sig = baseline.get_signal(df, idx)
            if bl_sig == Signal.NEUTRAL:
                continue

            # C1 must agree
            c1s = c1.get_signal(df, idx)
            if c1s != bl_sig:
                continue

            # C2 check
            c2s = c2.get_signal(df, idx)
            c2_ok = (c2s == bl_sig)

            # Volume check
            vol_ok = True
            if volume_ind is not None:
                vol_ok = volume_ind.has_volume(df, idx)

            if c2_ok and vol_ok:
                trade = _make_trade(pair, close, atr, bl_sig, config)
                open_trades[pair] = trade
            else:
                # One-Candle-Rule: C1+baseline agree but C2 or volume missing
                pending[pair] = {'dir': bl_sig, 'cl': 1}

        equity_curve.append((date, capital))

    # Close remaining
    for pair, trade in open_trades.items():
        df = prepared[pair]
        trade['exit_price'] = df['close'].iloc[-1]
        trade['exit_reason'] = 'end_of_data'
        _calc_pnl(trade)
        capital *= (1 + trade['pnl_pct'])
        all_trades.append(trade)

    return _build(all_trades, equity_curve, config, capital)


def _make_trade(pair, close, atr, direction, config):
    if direction == Signal.LONG:
        sl = close - config.SL_ATR * atr
        tp = close + config.TP_ATR * atr
    else:
        sl = close + config.SL_ATR * atr
        tp = close - config.TP_ATR * atr
    return {
        'pair': pair, 'direction': direction,
        'entry_price': close, 'sl': sl, 'tp': tp,
        'initial_sl': sl, 'atr': atr,
        'exit_price': None, 'exit_reason': None,
        'pnl_pct': 0, 'pnl_pips': 0,
    }


def _calc_pnl(trade):
    if trade['direction'] == Signal.LONG:
        move = trade['exit_price'] - trade['entry_price']
    else:
        move = trade['entry_price'] - trade['exit_price']
    sl_dist = abs(trade['entry_price'] - trade['initial_sl'])
    if sl_dist > 0:
        trade['pnl_pct'] = 0.02 * move / sl_dist
    trade['pnl_pips'] = move * 100 if 'JPY' in trade['pair'] else move * 10000


def _empty():
    return {'trades': 0, 'wr': 0, 'cagr': 0, 'pf': 0, 'dd': 0,
            'gp': 0, 'gl': 0, 'net': 0, 'final': 0, 'tpy': 0, 'exits': {},
            'filtered_pct': 0}


def _build(all_trades, equity_curve, config, capital):
    if not all_trades:
        return _empty()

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

    exits = {}
    for t in all_trades:
        r = t['exit_reason']
        if r not in exits:
            exits[r] = {'count': 0, 'pnl_sum': 0}
        exits[r]['count'] += 1
        exits[r]['pnl_sum'] += t['pnl_pct']

    return {
        'trades': total,
        'wr': len(wins) / total * 100 if total > 0 else 0,
        'gp': gp, 'gl': gl, 'net': gp - gl,
        'pf': gp_pct / gl_pct if gl_pct > 0 else 0,
        'cagr': cagr, 'dd': dd,
        'final': round(capital, 0),
        'tpy': total / years if years > 0 else 0,
        'exits': exits,
    }


def main():
    print("Loading daily data...")
    pairs_data = load_all_pairs("data")
    pairs_data = validate_data(pairs_data)
    print(f"Loaded {len(pairs_data)} pairs\n")

    config = DailyConfig()

    print("Base: Metro(7/14) + Stoch(14,3,5) + Kijun(26) no-dist + Chandelier(22,2.0)")
    print()

    # First get baseline trade count (no volume)
    tests = [
        # Benchmark: no volume filter
        ("NO VOLUME (baseline)", None),

        # WAE variants
        ("WAE(20,40,20,2.0,150)", WAE(fast=20, slow=40, bb_period=20, bb_mult=2.0, sensitivity=150)),
        ("WAE(20,40,20,2.0,100)", WAE(fast=20, slow=40, bb_period=20, bb_mult=2.0, sensitivity=100)),
        ("WAE(10,30,20,2.0,150)", WAE(fast=10, slow=30, bb_period=20, bb_mult=2.0, sensitivity=150)),

        # TDFI
        ("TDFI(13,0.05)", TDFI(period=13, threshold=0.05)),
        ("TDFI(13,0.10)", TDFI(period=13, threshold=0.10)),

        # Normalized Volume
        ("NormVol(20,1.0)", NormalizedVolume(period=20, threshold=1.0)),
        ("NormVol(20,1.5)", NormalizedVolume(period=20, threshold=1.5)),
        ("NormVol(20,0.8)", NormalizedVolume(period=20, threshold=0.8)),

        # ATR Volatility
        ("ATRVol(14,0.5)", ATRVolatility(period=14, threshold_mult=0.5)),
        ("ATRVol(14,0.75)", ATRVolatility(period=14, threshold_mult=0.75)),
        ("ATRVol(14,1.0)", ATRVolatility(period=14, threshold_mult=1.0)),
    ]

    results = []
    baseline_trades = 0

    for name, vol_ind in tests:
        c1 = Metro(fast_period=7, slow_period=14)
        c2 = Stochastic(k_period=14, d_period=3, smooth=5)
        bl = KijunSen(period=26)
        ex = ChandelierExit(period=22, atr_mult=2.0)

        print(f"Testing {name}...")
        r = run_volume_test(pairs_data, c1, c2, bl, ex, vol_ind, config)
        results.append((name, r))

        if name == "NO VOLUME (baseline)":
            baseline_trades = r['trades']

        if r['trades'] > 0:
            filtered = (1 - r['trades'] / baseline_trades) * 100 if baseline_trades > 0 else 0
            print(f"  -> {r['trades']} trades ({filtered:.0f}% filtered), WR={r['wr']:.1f}%, "
                  f"PF={r['pf']:.2f}, CAGR={r['cagr']:.2f}%")

    results.sort(key=lambda x: x[1]['cagr'], reverse=True)

    print()
    print("=" * 150)
    print("  PHASE 6: VOLUME FILTER TEST | Metro + Stoch + Kijun(26) + Chandelier(22,2.0)")
    print("  Volume = Entry filter only | One-Candle-Rule applies | 2% Risk")
    print("=" * 150)

    hdr = (f"  {'Volume Filter':<28} {'WR%':>7} {'NetPips':>10} {'GP_Pips':>10} "
           f"{'GL_Pips':>10} {'PF':>7} {'Tr/Yr':>7} {'CAGR%':>8} {'MaxDD%':>8} "
           f"{'Final$':>10} {'Trades':>7} {'Filt%':>7}")
    print(hdr)
    print("  " + "-" * 146)

    for name, r in results:
        if r['trades'] == 0:
            print(f"  {name:<28} NO TRADES")
            continue
        filtered = (1 - r['trades'] / baseline_trades) * 100 if baseline_trades > 0 else 0
        print(f"  {name:<28} {r['wr']:>6.1f}% {r['net']:>10.0f} {r['gp']:>10.0f} "
              f"{r['gl']:>10.0f} {r['pf']:>7.2f} {r['tpy']:>7.1f} "
              f"{r['cagr']:>7.2f}% {r['dd']:>7.1f}% "
              f"{r['final']:>10.0f} {r['trades']:>7} {filtered:>6.1f}%")

    print("=" * 150)

    # Analysis
    print("\n  ANALYSIS: Volume filter effect on trade quality")
    print("  " + "-" * 80)
    no_vol = next((r for n, r in results if 'NO VOLUME' in n), None)
    if no_vol and no_vol['trades'] > 0:
        no_vol_loss_rate = (no_vol['trades'] - int(no_vol['wr'] * no_vol['trades'] / 100)) / no_vol['trades'] * 100
        print(f"  Baseline (no filter): {no_vol['trades']} trades, "
              f"WR={no_vol['wr']:.1f}%, PF={no_vol['pf']:.2f}, CAGR={no_vol['cagr']:.2f}%")
        print()
        for name, r in results:
            if 'NO VOLUME' in name or r['trades'] == 0:
                continue
            filtered = (1 - r['trades'] / no_vol['trades']) * 100
            wr_delta = r['wr'] - no_vol['wr']
            cagr_delta = r['cagr'] - no_vol['cagr']
            verdict = "BETTER" if r['cagr'] > no_vol['cagr'] else "WORSE"
            print(f"  {name:<28} Filt={filtered:>5.1f}%  WR={wr_delta:>+5.1f}%  "
                  f"CAGR={cagr_delta:>+6.2f}%  -> {verdict}")

    print("\n" + "=" * 150)


if __name__ == "__main__":
    main()
