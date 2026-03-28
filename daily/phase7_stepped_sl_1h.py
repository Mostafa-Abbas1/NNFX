"""
Phase 7d: Stepped SL with 1H Intraday Verification

Entry signals on Daily candles, but trade management (SL movement + SL hits)
verified using 1H candles for correct intraday sequence.

This solves the "same-candle problem": we know exactly whether the
SL trigger or the SL hit came first.

Usage:
    python -u -m daily.phase7_stepped_sl_1h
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
from data.loader import load_pair
from daily.config import DailyConfig
from daily.indicators_c1 import Metro
from daily.indicators_exit import ChandelierExit


def load_1h_data(data_dir="data/1HCSV"):
    """Load all 1H CSV files."""
    pairs_1h = {}
    data_path = Path(data_dir)
    import re
    for csv_file in data_path.glob("*.csv"):
        pair_name = csv_file.stem.upper()
        pair_name = re.sub(r'\d+', '', pair_name)
        try:
            df = load_pair(str(csv_file))
            pairs_1h[pair_name] = df
        except Exception as e:
            print(f"Error loading 1H {csv_file.name}: {e}")
    return pairs_1h


def resample_to_daily(df_1h):
    """Resample 1H data to daily OHLCV."""
    daily = df_1h.resample('D').agg({
        'open': 'first',
        'high': 'max',
        'low': 'min',
        'close': 'last',
        'volume': 'sum'
    }).dropna()
    # Remove weekends
    daily = daily[daily.index.dayofweek < 5]
    return daily


def manage_trade_1h(trade, df_1h, date, step_size, start_trigger, config):
    """
    Manage trade using 1H candles for the given day.
    Returns (exit_price, exit_reason) or None if trade survives the day.

    This checks each 1H bar in sequence, updating SL BEFORE checking if hit.
    """
    # Get 1H candles for this day
    day_start = pd.Timestamp(date)
    day_end = day_start + pd.Timedelta(days=1)
    day_bars = df_1h[(df_1h.index >= day_start) & (df_1h.index < day_end)]

    if len(day_bars) == 0:
        return None

    atr_entry = trade['atr']
    if atr_entry <= 0:
        return None

    for bar_idx in range(len(day_bars)):
        bar_high = day_bars['high'].iloc[bar_idx]
        bar_low = day_bars['low'].iloc[bar_idx]
        bar_close = day_bars['close'].iloc[bar_idx]

        # === Update max profit using this 1H bar ===
        if trade['direction'] == Signal.LONG:
            profit_atr = (bar_high - trade['entry_price']) / atr_entry
        else:
            profit_atr = (trade['entry_price'] - bar_low) / atr_entry

        if profit_atr > trade['max_profit_atr']:
            trade['max_profit_atr'] = profit_atr

        # === Update stepped SL ===
        if trade['max_profit_atr'] >= start_trigger:
            steps_above = int((trade['max_profit_atr'] - start_trigger) / step_size)
            sl_atr_level = start_trigger + (steps_above - 1) * step_size if steps_above > 0 else 0.0
            sl_atr_level = max(sl_atr_level, 0.0)

            if trade['direction'] == Signal.LONG:
                new_sl = trade['entry_price'] + sl_atr_level * atr_entry
                if new_sl > trade['current_sl']:
                    trade['current_sl'] = new_sl
            else:
                new_sl = trade['entry_price'] - sl_atr_level * atr_entry
                if new_sl < trade['current_sl']:
                    trade['current_sl'] = new_sl

        # === Check partial close at TP ===
        if trade['state'] == 'open':
            if trade['direction'] == Signal.LONG and bar_high >= trade['tp']:
                sl_dist = abs(trade['entry_price'] - trade['initial_sl'])
                if sl_dist > 0:
                    move = trade['tp'] - trade['entry_price']
                    trade['partial_pnl'] = trade['risk_pct'] * (move / sl_dist) * 0.5
                trade['state'] = 'partial'
            elif trade['direction'] == Signal.SHORT and bar_low <= trade['tp']:
                sl_dist = abs(trade['entry_price'] - trade['initial_sl'])
                if sl_dist > 0:
                    move = trade['entry_price'] - trade['tp']
                    trade['partial_pnl'] = trade['risk_pct'] * (move / sl_dist) * 0.5
                trade['state'] = 'partial'

        # === NOW check if SL is hit (AFTER updating SL) ===
        if trade['direction'] == Signal.LONG and bar_low <= trade['current_sl']:
            return (trade['current_sl'], 'stepped_sl')
        elif trade['direction'] == Signal.SHORT and bar_high >= trade['current_sl']:
            return (trade['current_sl'], 'stepped_sl')

    return None


def run_stepped_sl_1h(pairs_data_daily, pairs_data_1h, config,
                      step_size, start_trigger):
    """
    Full system: daily signals, 1H trade management for stepped SL.
    """
    c1 = Metro(fast_period=7, slow_period=14)
    c2 = Stochastic(k_period=14, d_period=3, smooth=5)
    baseline = KijunSen(period=26)
    exit_ind = ChandelierExit(period=22, atr_mult=2.0)
    volume = ATRVolatility(period=14, threshold_mult=1.0)

    capital = config.INITIAL_CAPITAL
    equity_curve = []
    all_trades = []

    # Prepare daily data with indicators
    prepared = {}
    for pair in config.PAIRS:
        if pair not in pairs_data_daily or pair not in pairs_data_1h:
            continue
        df = pairs_data_daily[pair].copy()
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
        # === Manage open trades using 1H data ===
        for pair in list(open_trades.keys()):
            if pair not in prepared or date not in prepared[pair].index:
                continue

            df = prepared[pair]
            idx = df.index.get_loc(date)
            trade = open_trades[pair]
            close = df['close'].iloc[idx]

            # Use 1H candles for stepped SL management
            hit_1h = None
            if pair in pairs_data_1h:
                hit_1h = manage_trade_1h(
                    trade, pairs_data_1h[pair], date,
                    step_size, start_trigger, config
                )

            if hit_1h:
                trade['exit_price'] = hit_1h[0]
                trade['exit_reason'] = hit_1h[1]
                _calc_pnl(trade)
                capital *= (1 + trade['pnl_pct'])
                all_trades.append(trade)
                del open_trades[pair]
                continue

            # Exit indicator (checked on daily)
            if exit_ind.should_exit(df, idx, trade['direction']):
                trade['exit_price'] = close
                trade['exit_reason'] = 'exit_indicator'
                _calc_pnl(trade)
                capital *= (1 + trade['pnl_pct'])
                all_trades.append(trade)
                del open_trades[pair]
                continue

            # Baseline cross (checked on daily)
            bl_sig = baseline.get_signal(df, idx)
            if bl_sig != Signal.NEUTRAL and bl_sig != trade['direction']:
                trade['exit_price'] = close
                trade['exit_reason'] = 'baseline_cross'
                _calc_pnl(trade)
                capital *= (1 + trade['pnl_pct'])
                all_trades.append(trade)
                del open_trades[pair]
                continue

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
        _calc_pnl(trade)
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
        'state': 'open', 'max_profit_atr': 0.0, 'partial_pnl': 0.0,
        'exit_price': None, 'exit_reason': None, 'pnl_pct': 0, 'pnl_pips': 0,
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
            trade['pnl_pct'] = trade['partial_pnl'] + trade['risk_pct'] * r * 0.5
        else:
            trade['pnl_pct'] = trade['risk_pct'] * r
    trade['pnl_pips'] = move * 100 if 'JPY' in trade['pair'] else move * 10000


def _empty():
    return {'trades': 0, 'wr': 0, 'cagr': 0, 'pf': 0, 'dd': 0,
            'final': 0, 'tpy': 0, 'net': 0, 'gp': 0, 'gl': 0, 'exits': {}}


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
    from data.loader import load_all_pairs, validate_data
    pairs_daily = load_all_pairs("data")
    pairs_daily = validate_data(pairs_daily)
    print(f"Daily: {len(pairs_daily)} pairs", flush=True)

    print("Loading 1H data...", flush=True)
    pairs_1h = load_1h_data("data/1HCSV")
    print(f"1H: {len(pairs_1h)} pairs", flush=True)

    # Check overlap
    common = set(pairs_daily.keys()) & set(pairs_1h.keys())
    print(f"Common pairs: {len(common)}\n", flush=True)

    config = DailyConfig()
    config.SL_ATR = 1.50
    config.TP_ATR = 1.50

    tests = [
        # The top configs from daily-only test
        ("Step=0.25 Start=0.10", 0.25, 0.10),
        ("Step=0.25 Start=0.25", 0.25, 0.25),
        ("Step=0.25 Start=0.50", 0.25, 0.50),
        ("Step=0.50 Start=0.50", 0.50, 0.50),
        ("Step=0.50 Start=1.00", 0.50, 1.00),
    ]

    results = []
    for i, (name, step, start) in enumerate(tests, 1):
        print(f"[{i}/{len(tests)}] 1H: {name}...", flush=True)
        r = run_stepped_sl_1h(pairs_daily, pairs_1h, config, step, start)
        results.append((name, r))
        if r['trades'] > 0:
            print(f"  -> Trades={r['trades']} WR={r['wr']:.1f}% PF={r['pf']:.3f} "
                  f"CAGR={r['cagr']:+.2f}% MaxDD={r['dd']:.2f}% Exits={r['exits']}",
                  flush=True)

    results.sort(key=lambda x: x[1]['cagr'], reverse=True)

    print("\n" + "=" * 130)
    print("  STEPPED SL: 1H INTRADAY VERIFICATION vs DAILY-ONLY")
    print("  Entry on Daily | SL management on 1H bars | Correct intraday sequence")
    print("=" * 130)
    print(f"  {'Config':<25} {'WR%':>7} {'PF':>7} {'CAGR%':>8} {'MaxDD%':>8} "
          f"{'C/D':>6} {'Final$':>12} {'Trades':>7}")
    print("  " + "-" * 126)

    # Daily-only reference values (from phase7_stepped_sl)
    daily_ref = {
        "Step=0.25 Start=0.10": "+49.70% / -8.59%",
        "Step=0.25 Start=0.25": "+21.02% / -12.38%",
        "Step=0.25 Start=0.50": "-2.68% / -57.31%",
        "Step=0.50 Start=0.50": "-27.30% / -99.41%",
        "Step=0.50 Start=1.00": "-16.44% / -94.84%",
    }

    for name, r in results:
        if r['trades'] == 0:
            print(f"  {name:<25} NO TRADES")
            continue
        cd = abs(r['cagr'] / r['dd']) if r['dd'] != 0 else 0
        ref = daily_ref.get(name, "N/A")
        print(f"  {name:<25} {r['wr']:>6.1f}% {r['pf']:>7.3f} {r['cagr']:>+7.2f}% "
              f"{r['dd']:>7.2f}% {cd:>6.2f} {r['final']:>12,.0f} {r['trades']:>7}"
              f"    Daily-only: {ref}")

    print("=" * 130)
    print("\n  Reference (no stepped SL, standard trailing): CAGR=+11.29%, MaxDD=-36.85%")
    print()


if __name__ == "__main__":
    main()
