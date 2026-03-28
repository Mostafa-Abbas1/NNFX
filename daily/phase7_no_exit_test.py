"""Quick test: with vs without Chandelier exit indicator."""

import sys, os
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
from daily.phase7_full_system import run_full_system


def run_no_exit_ind(pairs_data, config):
    """Full system WITHOUT exit indicator. Only SL/TP/baseline-cross + trailing."""
    c1 = Metro(fast_period=7, slow_period=14)
    c2 = Stochastic(k_period=14, d_period=3, smooth=5)
    baseline = KijunSen(period=26)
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
        df = volume.calculate(df)
        if len(df) >= 50:
            prepared[pair] = df

    all_dates = sorted(set().union(*[set(df.index) for df in prepared.values()]))
    open_trades = {}
    pending = {}

    for date in all_dates:
        # Manage open trades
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
            hit = None

            if trade['state'] == 'open':
                # SL
                if trade['direction'] == Signal.LONG and low <= trade['current_sl']:
                    hit = (trade['current_sl'], 'stop_loss')
                elif trade['direction'] == Signal.SHORT and high >= trade['current_sl']:
                    hit = (trade['current_sl'], 'stop_loss')

                # NO EXIT INDICATOR

                # Baseline cross
                if hit is None:
                    bl_sig = baseline.get_signal(df, idx)
                    if bl_sig != Signal.NEUTRAL and bl_sig != trade['direction']:
                        hit = (close, 'baseline_cross')

                # TP -> partial
                if hit is None:
                    if trade['direction'] == Signal.LONG and high >= trade['tp']:
                        sl_dist = abs(trade['entry_price'] - trade['initial_sl'])
                        if sl_dist > 0:
                            move = trade['tp'] - trade['entry_price']
                            trade['partial_pnl'] = trade['risk_pct'] * (move / sl_dist) * 0.5
                        trade['current_sl'] = trade['entry_price']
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
                move = (trade['exit_price'] - trade['entry_price']) if trade['direction'] == Signal.LONG else (trade['entry_price'] - trade['exit_price'])
                sl_dist = abs(trade['entry_price'] - trade['initial_sl'])
                if sl_dist > 0:
                    r = move / sl_dist
                    if trade['state'] == 'partial':
                        trade['pnl_pct'] = trade.get('partial_pnl', 0) + trade['risk_pct'] * r * 0.5
                    else:
                        trade['pnl_pct'] = trade['risk_pct'] * r
                capital *= (1 + trade['pnl_pct'])
                all_trades.append(trade)
                del open_trades[pair]

        # Pending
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
                risk = config.RISK_PER_TRADE
                for op in open_trades:
                    if config.are_correlated(pair, op):
                        risk = config.RISK_CORRELATED
                        break
                d = p['dir']
                sl = close - config.SL_ATR * atr if d == Signal.LONG else close + config.SL_ATR * atr
                tp = close + config.TP_ATR * atr if d == Signal.LONG else close - config.TP_ATR * atr
                open_trades[pair] = {
                    'pair': pair, 'direction': d, 'entry_price': close,
                    'sl': sl, 'tp': tp, 'initial_sl': sl, 'current_sl': sl,
                    'atr': atr, 'risk_pct': risk, 'state': 'open',
                    'partial_pnl': 0, 'pnl_pct': 0,
                    'exit_price': None, 'exit_reason': None,
                }
            del pending[pair]

        # New entries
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
                risk = config.RISK_PER_TRADE
                for op in open_trades:
                    if config.are_correlated(pair, op):
                        risk = config.RISK_CORRELATED
                        break
                d = bl_sig
                sl = close - config.SL_ATR * atr if d == Signal.LONG else close + config.SL_ATR * atr
                tp = close + config.TP_ATR * atr if d == Signal.LONG else close - config.TP_ATR * atr
                open_trades[pair] = {
                    'pair': pair, 'direction': d, 'entry_price': close,
                    'sl': sl, 'tp': tp, 'initial_sl': sl, 'current_sl': sl,
                    'atr': atr, 'risk_pct': risk, 'state': 'open',
                    'partial_pnl': 0, 'pnl_pct': 0,
                    'exit_price': None, 'exit_reason': None,
                }
            else:
                pending[pair] = {'dir': bl_sig, 'cl': 1}

        equity_curve.append((date, capital))

    # Close remaining
    for pair, trade in open_trades.items():
        df = prepared[pair]
        trade['exit_price'] = df['close'].iloc[-1]
        trade['exit_reason'] = 'end_of_data'
        move = (trade['exit_price'] - trade['entry_price']) if trade['direction'] == Signal.LONG else (trade['entry_price'] - trade['exit_price'])
        sl_dist = abs(trade['entry_price'] - trade['initial_sl'])
        if sl_dist > 0:
            r = move / sl_dist
            if trade['state'] == 'partial':
                trade['pnl_pct'] = trade.get('partial_pnl', 0) + trade['risk_pct'] * r * 0.5
            else:
                trade['pnl_pct'] = trade['risk_pct'] * r
        capital *= (1 + trade['pnl_pct'])
        all_trades.append(trade)

    wins = [t for t in all_trades if t['pnl_pct'] > 0]
    total = len(all_trades)
    gp_pct = sum(t['pnl_pct'] for t in wins)
    gl_pct = abs(sum(t['pnl_pct'] for t in all_trades if t['pnl_pct'] <= 0))
    eq_df = pd.DataFrame(equity_curve, columns=['date', 'equity'])
    years = (eq_df['date'].iloc[-1] - eq_df['date'].iloc[0]).days / 365.25
    cagr = ((capital / config.INITIAL_CAPITAL) ** (1 / years) - 1) * 100
    eq_df.set_index('date', inplace=True)
    peak = eq_df['equity'].expanding().max()
    dd = ((eq_df['equity'] - peak) / peak).min() * 100
    exits = {}
    for t in all_trades:
        exits[t['exit_reason']] = exits.get(t['exit_reason'], 0) + 1

    return {
        'trades': total, 'wr': len(wins) / total * 100,
        'pf': gp_pct / gl_pct if gl_pct > 0 else 0,
        'cagr': cagr, 'dd': dd, 'final': round(capital, 2),
        'exits': exits,
    }


def main():
    print("Loading daily data...", flush=True)
    pairs_data = load_all_pairs("data")
    pairs_data = validate_data(pairs_data)

    config = DailyConfig()
    config.SL_ATR = 1.50
    config.TP_ATR = 1.50

    print("\nWith Chandelier Exit...", flush=True)
    r_with = run_full_system(pairs_data, config, use_correlation=True, use_partial=True, use_trailing=True)

    print("Without Exit Indicator...", flush=True)
    r_no = run_no_exit_ind(pairs_data, config)

    print()
    print("=" * 80)
    fmt = f"  {'Metric':<20} {'With Chandelier':>15} {'No Exit Ind':>15} {'Diff':>12}"
    print(fmt)
    print("  " + "-" * 76)
    print(f"  {'CAGR':<20} {r_with['cagr']:>+14.2f}% {r_no['cagr']:>+14.2f}% {r_no['cagr']-r_with['cagr']:>+11.2f}%")
    print(f"  {'MaxDD':<20} {r_with['max_dd']:>14.2f}% {r_no['dd']:>14.2f}% {r_no['dd']-r_with['max_dd']:>+11.2f}%")
    print(f"  {'PF':<20} {r_with['pf']:>15.3f} {r_no['pf']:>15.3f} {r_no['pf']-r_with['pf']:>+12.3f}")
    print(f"  {'WR':<20} {r_with['wr']:>14.1f}% {r_no['wr']:>14.1f}%")
    print(f"  {'Trades':<20} {r_with['trades']:>15} {r_no['trades']:>15}")
    print(f"  {'Final Capital':<20} ${r_with['final_capital']:>14,.2f} ${r_no['final']:>14,.2f}")
    cd_w = abs(r_with['cagr'] / r_with['max_dd']) if r_with['max_dd'] != 0 else 0
    cd_n = abs(r_no['cagr'] / r_no['dd']) if r_no['dd'] != 0 else 0
    print(f"  {'CAGR/MaxDD':<20} {cd_w:>15.2f} {cd_n:>15.2f}")
    print("=" * 80)

    print(f"\n  Exits WITH Chandelier: {r_with['exits']}")
    print(f"  Exits NO Exit Ind:     {r_no['exits']}")


if __name__ == "__main__":
    main()
