"""
Phase 7e: Break-Even with Session Filter + 1H Verification

Rule: When price reaches +0.10 ATR profit, move SL to Entry - 0.05 ATR buffer.
Only between 06:00-24:00 UTC (avoid night spikes).
Verified using 1H candles for correct intraday sequence.

This is ON TOP of the existing system (partial close, trailing, chandelier exit).

Usage:
    python -u -m daily.phase7_be_session
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pandas as pd
import numpy as np
from pathlib import Path

from indicators.base import Signal, calculate_atr
from indicators.baselines import KijunSen
from indicators.confirmations import Stochastic
from indicators.volume import ATRVolatility
from data.loader import load_pair, load_all_pairs, validate_data
from daily.config import DailyConfig
from daily.indicators_c1 import Metro
from daily.indicators_exit import ChandelierExit


def load_1h_data(data_dir="data/1HCSV"):
    pairs_1h = {}
    data_path = Path(data_dir)
    import re
    for csv_file in data_path.glob("*.csv"):
        pair_name = csv_file.stem.upper()
        pair_name = re.sub(r'\d+', '', pair_name)
        try:
            df = load_pair(str(csv_file))
            pairs_1h[pair_name] = df
        except:
            pass
    return pairs_1h


def run_be_session(pairs_data, pairs_1h, config, be_trigger_atr=0.10,
                   be_buffer_atr=0.05, session_start=6, session_end=24,
                   use_be=True):
    """
    Full system with break-even session filter verified on 1H data.

    BE rule: when price reaches entry + be_trigger_atr * ATR (checked on 1H bars
    between session_start and session_end UTC), move SL to entry - be_buffer_atr * ATR.

    This is applied BEFORE the normal SL check, so BE-adjusted SL takes precedence.
    The rest of the system (partial close, trailing, chandelier exit) works normally.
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
            atr = df['atr'].iloc[idx]

            # === 1H Break-Even Check (session-filtered) ===
            if use_be and not trade['be_triggered'] and pair in pairs_1h:
                be_hit = _check_be_1h(
                    trade, pairs_1h[pair], date,
                    be_trigger_atr, be_buffer_atr,
                    session_start, session_end
                )
                if be_hit:
                    trade['be_triggered'] = True
                    # Move SL to entry - buffer
                    if trade['direction'] == Signal.LONG:
                        be_sl = trade['entry_price'] - be_buffer_atr * trade['atr']
                    else:
                        be_sl = trade['entry_price'] + be_buffer_atr * trade['atr']

                    # Only move SL if it improves (closer to price)
                    if trade['direction'] == Signal.LONG:
                        if be_sl > trade['current_sl']:
                            trade['current_sl'] = be_sl
                    else:
                        if be_sl < trade['current_sl']:
                            trade['current_sl'] = be_sl

            hit = None
            closed = False

            if trade['state'] == 'open':
                # 1. SL
                if trade['direction'] == Signal.LONG and low <= trade['current_sl']:
                    reason = 'break_even' if trade['be_triggered'] and trade['current_sl'] > trade['initial_sl'] else 'stop_loss'
                    hit = (trade['current_sl'], reason)
                elif trade['direction'] == Signal.SHORT and high >= trade['current_sl']:
                    reason = 'break_even' if trade['be_triggered'] and trade['current_sl'] < trade['initial_sl'] else 'stop_loss'
                    hit = (trade['current_sl'], reason)

                # 2. Exit indicator
                if hit is None and exit_ind.should_exit(df, idx, trade['direction']):
                    hit = (close, 'exit_indicator')

                # 3. Baseline cross
                if hit is None:
                    bl_sig = baseline.get_signal(df, idx)
                    if bl_sig != Signal.NEUTRAL and bl_sig != trade['direction']:
                        hit = (close, 'baseline_cross')

                # 4. TP -> partial
                if hit is None:
                    if trade['direction'] == Signal.LONG and high >= trade['tp']:
                        sl_dist = abs(trade['entry_price'] - trade['initial_sl'])
                        if sl_dist > 0:
                            move = trade['tp'] - trade['entry_price']
                            trade['partial_pnl'] = trade['risk_pct'] * (move / sl_dist) * 0.5
                        trade['current_sl'] = trade['entry_price']  # BE at TP
                        trade['state'] = 'partial'
                    elif trade['direction'] == Signal.SHORT and low <= trade['tp']:
                        sl_dist = abs(trade['entry_price'] - trade['initial_sl'])
                        if sl_dist > 0:
                            move = trade['entry_price'] - trade['tp']
                            trade['partial_pnl'] = trade['risk_pct'] * (move / sl_dist) * 0.5
                        trade['current_sl'] = trade['entry_price']
                        trade['state'] = 'partial'

            elif trade['state'] == 'partial':
                # Trailing SL
                if trade['direction'] == Signal.LONG and low <= trade['current_sl']:
                    hit = (trade['current_sl'], 'trailing_stop')
                elif trade['direction'] == Signal.SHORT and high >= trade['current_sl']:
                    hit = (trade['current_sl'], 'trailing_stop')

                # Exit indicator
                if hit is None and exit_ind.should_exit(df, idx, trade['direction']):
                    hit = (close, 'exit_indicator')

                # Baseline cross
                if hit is None:
                    bl_sig = baseline.get_signal(df, idx)
                    if bl_sig != Signal.NEUTRAL and bl_sig != trade['direction']:
                        hit = (close, 'baseline_cross')

                # Update trailing
                if hit is None and pd.notna(atr) and atr > 0:
                    if trade['direction'] == Signal.LONG:
                        new_sl = close - atr * config.TRAILING_ACTIVATE_ATR
                        if new_sl > trade['current_sl']:
                            trade['current_sl'] = new_sl
                    else:
                        new_sl = close + atr * config.TRAILING_ACTIVATE_ATR
                        if new_sl < trade['current_sl']:
                            trade['current_sl'] = new_sl

            if hit:
                trade['exit_price'] = hit[0]
                trade['exit_reason'] = hit[1]
                _calc_pnl(trade)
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
            if (c1.get_signal(df, idx) == p['dir'] and
                c2.get_signal(df, idx) == p['dir'] and
                baseline.get_trend(df, idx) == p['dir'] and
                volume.has_volume(df, idx)):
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
            if c1.get_signal(df, idx) != bl_sig:
                continue
            c2_ok = c2.get_signal(df, idx) == bl_sig
            vol_ok = volume.has_volume(df, idx)
            if c2_ok and vol_ok:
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
        _calc_pnl(trade)
        capital *= (1 + trade['pnl_pct'])
        all_trades.append(trade)

    return _build(all_trades, equity_curve, config, capital)


def _check_be_1h(trade, df_1h, date, trigger_atr, buffer_atr,
                 session_start, session_end):
    """
    Check if BE trigger is hit on 1H bars within session hours.
    Returns True if price reached entry + trigger_atr * ATR during session.
    """
    day_start = pd.Timestamp(date)
    day_end = day_start + pd.Timedelta(days=1)
    day_bars = df_1h[(df_1h.index >= day_start) & (df_1h.index < day_end)]

    if len(day_bars) == 0:
        return False

    atr = trade['atr']
    trigger_price_long = trade['entry_price'] + trigger_atr * atr
    trigger_price_short = trade['entry_price'] - trigger_atr * atr

    for i in range(len(day_bars)):
        bar_hour = day_bars.index[i].hour

        # Only check during session hours
        if session_end == 24:
            in_session = bar_hour >= session_start
        else:
            in_session = session_start <= bar_hour < session_end

        if not in_session:
            continue

        if trade['direction'] == Signal.LONG:
            if day_bars['high'].iloc[i] >= trigger_price_long:
                return True
        else:
            if day_bars['low'].iloc[i] <= trigger_price_short:
                return True

    return False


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
        'atr': atr, 'risk_pct': risk, 'state': 'open',
        'partial_pnl': 0, 'pnl_pct': 0, 'pnl_pips': 0,
        'exit_price': None, 'exit_reason': None,
        'be_triggered': False,
    }


def _calc_pnl(trade):
    if trade['direction'] == Signal.LONG:
        move = trade['exit_price'] - trade['entry_price']
    else:
        move = trade['entry_price'] - trade['exit_price']
    sl_dist = abs(trade['entry_price'] - trade['initial_sl'])
    if sl_dist > 0:
        r = move / sl_dist
        if trade['state'] == 'partial':
            trade['pnl_pct'] = trade.get('partial_pnl', 0) + trade['risk_pct'] * r * 0.5
        else:
            trade['pnl_pct'] = trade['risk_pct'] * r
    trade['pnl_pips'] = move * 100 if 'JPY' in trade['pair'] else move * 10000


def _empty():
    return {'trades': 0, 'wr': 0, 'cagr': 0, 'pf': 0, 'dd': 0,
            'final': 0, 'tpy': 0, 'exits': {}}


def _build(all_trades, equity_curve, config, capital):
    if not all_trades:
        return _empty()
    wins = [t for t in all_trades if t['pnl_pct'] > 0]
    losses = [t for t in all_trades if t['pnl_pct'] <= 0]
    total = len(all_trades)
    gp_pct = sum(t['pnl_pct'] for t in wins)
    gl_pct = abs(sum(t['pnl_pct'] for t in losses))
    eq_df = pd.DataFrame(equity_curve, columns=['date', 'equity'])
    years = (eq_df['date'].iloc[-1] - eq_df['date'].iloc[0]).days / 365.25
    cagr = ((capital / config.INITIAL_CAPITAL) ** (1 / years) - 1) * 100 if years > 0 and capital > 0 else 0
    eq_df.set_index('date', inplace=True)
    peak = eq_df['equity'].expanding().max()
    dd = ((eq_df['equity'] - peak) / peak).min() * 100
    exits = {}
    be_count = 0
    for t in all_trades:
        r = t['exit_reason']
        exits[r] = exits.get(r, 0) + 1
        if t['be_triggered']:
            be_count += 1
    return {
        'trades': total, 'wins': len(wins),
        'wr': len(wins) / total * 100,
        'pf': gp_pct / gl_pct if gl_pct > 0 else 0,
        'cagr': cagr, 'dd': dd,
        'final': round(capital, 0),
        'tpy': total / years if years > 0 else 0,
        'exits': exits,
        'be_triggered': be_count,
    }


def main():
    print("Loading daily data...", flush=True)
    pairs_data = load_all_pairs("data")
    pairs_data = validate_data(pairs_data)

    print("Loading 1H data...", flush=True)
    pairs_1h = load_1h_data("data/1HCSV")
    print(f"Daily: {len(pairs_data)}, 1H: {len(pairs_1h)}\n", flush=True)

    # Use 21 pairs (eliminated 7)
    eliminated = ['NZDCHF', 'EURGBP', 'AUDCHF', 'GBPCAD', 'GBPUSD', 'NZDCAD', 'USDCAD']
    config = DailyConfig()
    config.SL_ATR = 1.50
    config.TP_ATR = 1.50
    config.PAIRS = [p for p in config.PAIRS if p not in eliminated]

    tests = [
        ("NO BE (reference)",           False, 0, 0, 0, 24),
        ("BE 0.10/0.05 06-24 UTC",      True, 0.10, 0.05, 6, 24),
        ("BE 0.10/0.05 00-24 UTC",      True, 0.10, 0.05, 0, 24),
        ("BE 0.10/0.00 06-24 UTC",      True, 0.10, 0.00, 6, 24),
        ("BE 0.15/0.05 06-24 UTC",      True, 0.15, 0.05, 6, 24),
        ("BE 0.20/0.05 06-24 UTC",      True, 0.20, 0.05, 6, 24),
        ("BE 0.25/0.05 06-24 UTC",      True, 0.25, 0.05, 6, 24),
        ("BE 0.10/0.10 06-24 UTC",      True, 0.10, 0.10, 6, 24),
        ("BE 0.10/0.05 08-20 UTC",      True, 0.10, 0.05, 8, 20),
    ]

    results = []
    for name, use_be, trig, buf, s_start, s_end in tests:
        print(f"Testing {name}...", flush=True)
        r = run_be_session(pairs_data, pairs_1h, config,
                           be_trigger_atr=trig, be_buffer_atr=buf,
                           session_start=s_start, session_end=s_end,
                           use_be=use_be)
        results.append((name, r))
        if r['trades'] > 0:
            be_pct = r['be_triggered'] / r['trades'] * 100
            print(f"  -> Trades={r['trades']} WR={r['wr']:.1f}% PF={r['pf']:.3f} "
                  f"CAGR={r['cagr']:+.2f}% MaxDD={r['dd']:.2f}% "
                  f"BE_triggered={r['be_triggered']} ({be_pct:.0f}%)", flush=True)

    results.sort(key=lambda x: x[1]['cagr'], reverse=True)

    print("\n" + "=" * 130)
    print("  BREAK-EVEN SESSION TEST | 21 Paare | SL=1.5 TP=1.5 | 1H Verified")
    print("  BE = move SL to entry-buffer when price reaches trigger ATR (during session only)")
    print("=" * 130)
    print(f"  {'Config':<30} {'WR%':>7} {'PF':>7} {'CAGR%':>8} {'MaxDD%':>8} "
          f"{'C/D':>6} {'Final$':>12} {'BE_Trig':>8} {'Trades':>7}")
    print("  " + "-" * 126)

    for name, r in results:
        if r['trades'] == 0:
            continue
        cd = abs(r['cagr'] / r['dd']) if r['dd'] != 0 else 0
        print(f"  {name:<30} {r['wr']:>6.1f}% {r['pf']:>7.3f} {r['cagr']:>+7.2f}% "
              f"{r['dd']:>7.2f}% {cd:>6.2f} {r['final']:>12,.0f} "
              f"{r['be_triggered']:>8} {r['trades']:>7}")

    print("=" * 130)

    # Exit breakdown for top 2
    print("\n  EXIT BREAKDOWN:")
    for name, r in results[:2]:
        print(f"\n  {name}: {r['exits']}")


if __name__ == "__main__":
    main()
