"""
Phase 7c: Stepped SL (Gestaffelter Trailing Stop)

When price moves X ATR in our direction, SL moves up by the same step.
Example with step=0.50:
  Price +0.50 ATR -> SL to entry (BE)
  Price +1.00 ATR -> SL to +0.50 ATR
  Price +1.50 ATR -> SL to +1.00 ATR (TP hit, partial close)
  Price +2.00 ATR -> SL to +1.50 ATR
  etc.

Tests:
- Different step sizes (0.25, 0.50, 0.75, 1.00 ATR)
- Different start triggers (immediate, after 0.25 ATR, after 0.50 ATR)
- With and without partial close at TP

Base: Metro + Stoch + Kijun(26) + Chandelier + ATRVol, SL=1.5, TP=1.5

Usage:
    python -u -m daily.phase7_stepped_sl
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pandas as pd
import numpy as np

from indicators.base import Signal, calculate_atr
from indicators.baselines import KijunSen
from indicators.confirmations import Stochastic
from indicators.volume import ATRVolatility
from data.loader import load_all_pairs, validate_data
from daily.config import DailyConfig
from daily.indicators_c1 import Metro
from daily.indicators_exit import ChandelierExit


def run_stepped_sl(pairs_data, config, step_size, start_trigger,
                   use_partial=True):
    """
    Full system with stepped SL.

    step_size: ATR multiple for each step (e.g. 0.50)
    start_trigger: ATR profit before first SL move (e.g. 0.50)

    SL moves: when price reaches start_trigger + N*step_size,
    SL moves to start_trigger + (N-1)*step_size from entry.
    The SL always trails one step behind the highest reached level.
    """
    c1 = Metro(fast_period=7, slow_period=14)
    c2 = Stochastic(k_period=14, d_period=3, smooth=5)
    baseline = KijunSen(period=26)
    exit_ind = ChandelierExit(period=22, atr_mult=2.0)
    volume = ATRVolatility(period=14, threshold_mult=1.0)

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
        df = volume.calculate(df)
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

            # Update stepped SL based on max favorable excursion
            atr_entry = trade['atr']
            if atr_entry > 0:
                if trade['direction'] == Signal.LONG:
                    max_profit_atr = (high - trade['entry_price']) / atr_entry
                else:
                    max_profit_atr = (trade['entry_price'] - low) / atr_entry

                if max_profit_atr > trade['max_profit_atr']:
                    trade['max_profit_atr'] = max_profit_atr

                # Calculate stepped SL level
                if trade['max_profit_atr'] >= start_trigger:
                    # How many full steps above start_trigger?
                    steps_above = int((trade['max_profit_atr'] - start_trigger) / step_size)
                    # SL trails one step behind
                    sl_atr_level = start_trigger + (steps_above - 1) * step_size if steps_above > 0 else 0.0
                    sl_atr_level = max(sl_atr_level, 0.0)  # minimum at break-even

                    if trade['direction'] == Signal.LONG:
                        new_sl = trade['entry_price'] + sl_atr_level * atr_entry
                    else:
                        new_sl = trade['entry_price'] - sl_atr_level * atr_entry

                    # Only move SL in favorable direction
                    if trade['direction'] == Signal.LONG:
                        if new_sl > trade['current_sl']:
                            trade['current_sl'] = new_sl
                    else:
                        if new_sl < trade['current_sl']:
                            trade['current_sl'] = new_sl

            # Check partial close at TP
            if use_partial and trade['state'] == 'open':
                if trade['direction'] == Signal.LONG and high >= trade['tp']:
                    sl_dist = abs(trade['entry_price'] - trade['initial_sl'])
                    if sl_dist > 0:
                        move = trade['tp'] - trade['entry_price']
                        r_at_tp = move / sl_dist
                        trade['partial_pnl'] = trade['risk_pct'] * r_at_tp * 0.5
                    trade['state'] = 'partial'
                elif trade['direction'] == Signal.SHORT and low <= trade['tp']:
                    sl_dist = abs(trade['entry_price'] - trade['initial_sl'])
                    if sl_dist > 0:
                        move = trade['entry_price'] - trade['tp']
                        r_at_tp = move / sl_dist
                        trade['partial_pnl'] = trade['risk_pct'] * r_at_tp * 0.5
                    trade['state'] = 'partial'

            # Check SL hit
            hit = None
            if trade['direction'] == Signal.LONG and low <= trade['current_sl']:
                hit = (trade['current_sl'], 'stepped_sl')
            elif trade['direction'] == Signal.SHORT and high >= trade['current_sl']:
                hit = (trade['current_sl'], 'stepped_sl')

            # Exit indicator
            if hit is None and exit_ind.should_exit(df, idx, trade['direction']):
                hit = (close, 'exit_indicator')

            # Baseline cross
            if hit is None:
                bl_sig = baseline.get_signal(df, idx)
                if bl_sig != Signal.NEUTRAL and bl_sig != trade['direction']:
                    hit = (close, 'baseline_cross')

            # TP full close (only if no partial)
            if hit is None and not use_partial:
                if trade['direction'] == Signal.LONG and high >= trade['tp']:
                    hit = (trade['tp'], 'take_profit')
                elif trade['direction'] == Signal.SHORT and low <= trade['tp']:
                    hit = (trade['tp'], 'take_profit')

            if hit:
                trade['exit_price'] = hit[0]
                trade['exit_reason'] = hit[1]
                _calc_pnl(trade, use_partial)
                capital *= (1 + trade['pnl_pct'])
                all_trades.append(trade)
                del open_trades[pair]

        # === Pending ===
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
            vol_ok = volume.has_volume(df, idx)
            if c1s == p['dir'] and c2s == p['dir'] and trend == p['dir'] and vol_ok:
                risk = _get_risk(pair, open_trades, config)
                trade = _make_trade(pair, date, close, atr, p['dir'], config, risk)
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
            bl_sig = baseline.get_signal(df, idx)
            if bl_sig == Signal.NEUTRAL:
                continue
            c1s = c1.get_signal(df, idx)
            if c1s != bl_sig:
                continue
            c2s = c2.get_signal(df, idx)
            vol_ok = volume.has_volume(df, idx)
            if c2s == bl_sig and vol_ok:
                risk = _get_risk(pair, open_trades, config)
                trade = _make_trade(pair, date, close, atr, bl_sig, config, risk)
                open_trades[pair] = trade
            else:
                pending[pair] = {'dir': bl_sig, 'cl': 1}

        equity_curve.append((date, capital))

    # Close remaining
    for pair, trade in open_trades.items():
        df = prepared[pair]
        trade['exit_price'] = df['close'].iloc[-1]
        trade['exit_reason'] = 'end_of_data'
        _calc_pnl(trade, use_partial)
        capital *= (1 + trade['pnl_pct'])
        all_trades.append(trade)

    return _build(all_trades, equity_curve, config, capital)


def _get_risk(pair, open_trades, config):
    for op in open_trades:
        if config.are_correlated(pair, op):
            return config.RISK_CORRELATED
    return config.RISK_PER_TRADE


def _make_trade(pair, date, close, atr, direction, config, risk):
    if direction == Signal.LONG:
        sl = close - config.SL_ATR * atr
        tp = close + config.TP_ATR * atr
    else:
        sl = close + config.SL_ATR * atr
        tp = close - config.TP_ATR * atr
    return {
        'pair': pair, 'direction': direction,
        'entry_date': date, 'entry_price': close,
        'sl': sl, 'tp': tp, 'initial_sl': sl, 'current_sl': sl,
        'atr': atr, 'risk_pct': risk,
        'state': 'open', 'max_profit_atr': 0.0,
        'partial_pnl': 0.0,
        'exit_price': None, 'exit_reason': None,
        'pnl_pct': 0, 'pnl_pips': 0,
    }


def _calc_pnl(trade, use_partial):
    if trade['direction'] == Signal.LONG:
        move = trade['exit_price'] - trade['entry_price']
    else:
        move = trade['entry_price'] - trade['exit_price']
    sl_dist = abs(trade['entry_price'] - trade['initial_sl'])
    if sl_dist > 0:
        r = move / sl_dist
        if use_partial and trade['state'] == 'partial':
            remaining_pnl = trade['risk_pct'] * r * 0.5
            trade['pnl_pct'] = trade['partial_pnl'] + remaining_pnl
        else:
            trade['pnl_pct'] = trade['risk_pct'] * r
    trade['pnl_pips'] = move * 100 if 'JPY' in trade['pair'] else move * 10000


def _empty():
    return {'trades': 0, 'wr': 0, 'cagr': 0, 'pf': 0, 'dd': 0,
            'final': 0, 'tpy': 0, 'net': 0, 'gp': 0, 'gl': 0}


def _build(all_trades, equity_curve, config, capital):
    if not all_trades:
        return _empty()
    wins = [t for t in all_trades if t['pnl_pct'] > 0]
    losses = [t for t in all_trades if t['pnl_pct'] <= 0]
    total = len(all_trades)
    gp_pct = sum(t['pnl_pct'] for t in wins)
    gl_pct = abs(sum(t['pnl_pct'] for t in losses))
    gp_pips = sum(t['pnl_pips'] for t in wins)
    gl_pips = abs(sum(t['pnl_pips'] for t in losses))

    eq_df = pd.DataFrame(equity_curve, columns=['date', 'equity'])
    years = (eq_df['date'].iloc[-1] - eq_df['date'].iloc[0]).days / 365.25
    cagr = ((capital / config.INITIAL_CAPITAL) ** (1 / years) - 1) * 100 if years > 0 and capital > 0 else 0
    eq_df.set_index('date', inplace=True)
    peak = eq_df['equity'].expanding().max()
    dd = ((eq_df['equity'] - peak) / peak).min() * 100

    exits = {}
    for t in all_trades:
        r = t['exit_reason']
        exits[r] = exits.get(r, 0) + 1

    return {
        'trades': total, 'wins': len(wins),
        'wr': len(wins) / total * 100,
        'gp': gp_pips, 'gl': gl_pips, 'net': gp_pips - gl_pips,
        'pf': gp_pct / gl_pct if gl_pct > 0 else 0,
        'cagr': cagr, 'dd': dd,
        'final': round(capital, 0),
        'tpy': total / years if years > 0 else 0,
        'exits': exits,
    }


def main():
    print("Loading daily data...", flush=True)
    pairs_data = load_all_pairs("data")
    pairs_data = validate_data(pairs_data)
    print(f"Loaded {len(pairs_data)} pairs\n", flush=True)

    config = DailyConfig()
    config.SL_ATR = 1.50
    config.TP_ATR = 1.50

    tests = [
        # (name, step_size, start_trigger, use_partial)
        # Reference: Phase 7 system (no stepped SL, standard trailing)
        # We already know: CAGR=+11.29%, DD=-36.85%

        # Step=0.25 ATR
        ("Step=0.25 Start=0.25 +Partial", 0.25, 0.25, True),
        ("Step=0.25 Start=0.50 +Partial", 0.25, 0.50, True),
        ("Step=0.25 Start=0.25 NoPart",   0.25, 0.25, False),

        # Step=0.50 ATR
        ("Step=0.50 Start=0.50 +Partial", 0.50, 0.50, True),
        ("Step=0.50 Start=0.75 +Partial", 0.50, 0.75, True),
        ("Step=0.50 Start=1.00 +Partial", 0.50, 1.00, True),
        ("Step=0.50 Start=0.50 NoPart",   0.50, 0.50, False),
        ("Step=0.50 Start=1.00 NoPart",   0.50, 1.00, False),

        # Step=0.75 ATR
        ("Step=0.75 Start=0.75 +Partial", 0.75, 0.75, True),
        ("Step=0.75 Start=1.00 +Partial", 0.75, 1.00, True),
        ("Step=0.75 Start=0.75 NoPart",   0.75, 0.75, False),

        # Step=1.00 ATR
        ("Step=1.00 Start=1.00 +Partial", 1.00, 1.00, True),
        ("Step=1.00 Start=1.50 +Partial", 1.00, 1.50, True),
        ("Step=1.00 Start=1.00 NoPart",   1.00, 1.00, False),

        # Aggressive: small steps, early start
        ("Step=0.25 Start=0.10 +Partial", 0.25, 0.10, True),
        ("Step=0.50 Start=0.25 +Partial", 0.50, 0.25, True),

        # Conservative: large steps, late start
        ("Step=1.50 Start=1.50 +Partial", 1.50, 1.50, True),
        ("Step=2.00 Start=1.50 +Partial", 2.00, 1.50, True),
    ]

    results = []
    for i, (name, step, start, partial) in enumerate(tests, 1):
        print(f"[{i}/{len(tests)}] {name}...", flush=True)
        r = run_stepped_sl(pairs_data, config, step, start, partial)
        results.append((name, r))
        if r['trades'] > 0:
            print(f"  -> Trades={r['trades']} WR={r['wr']:.1f}% PF={r['pf']:.3f} "
                  f"CAGR={r['cagr']:+.2f}% MaxDD={r['dd']:.2f}%", flush=True)

    results.sort(key=lambda x: x[1]['cagr'], reverse=True)

    print("\n" + "=" * 145)
    print("  STEPPED SL OPTIMIZATION | SL=1.5 TP=1.5 | Metro + Stoch + Kijun(26) + Chandelier + ATRVol")
    print("  Reference: Standard Trailing (Phase 7) -> CAGR=+11.29%, MaxDD=-36.85%, PF=1.137")
    print("=" * 145)
    print(f"  {'Config':<35} {'WR%':>7} {'PF':>7} {'CAGR%':>8} {'MaxDD%':>8} "
          f"{'C/D':>6} {'Final$':>10} {'Trades':>7} {'Exits':>30}")
    print("  " + "-" * 141)

    for name, r in results:
        if r['trades'] == 0:
            continue
        cd = abs(r['cagr'] / r['dd']) if r['dd'] != 0 else 0
        exits_str = " ".join(f"{k}={v}" for k, v in sorted(r['exits'].items(), key=lambda x: x[1], reverse=True)[:3])
        print(f"  {name:<35} {r['wr']:>6.1f}% {r['pf']:>7.3f} {r['cagr']:>+7.2f}% "
              f"{r['dd']:>7.2f}% {cd:>6.2f} {r['final']:>10,.0f} {r['trades']:>7} {exits_str:>30}")

    print("=" * 145)


if __name__ == "__main__":
    main()
