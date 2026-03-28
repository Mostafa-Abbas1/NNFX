"""
Phase 7: Full NNFX System with Complete Money Management

Best components from all phases:
- C1: Metro(7/14)
- C2: Stochastic(14,3,5)
- Baseline: Kijun-Sen(26) no ATR-distance
- Exit: Chandelier(22, 2.0)
- Volume: ATRVol(14, 1.0)

Full money management:
- 2% risk per trade (1% if correlated pair open)
- Partial close 50% at 1x ATR TP, SL -> break-even
- Trailing stop after 2x ATR
- Correlation filter: shared currency = reduced risk

Usage:
    python -m daily.phase7_full_system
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


def run_full_system(pairs_data, config, use_correlation=True,
                    use_partial=True, use_trailing=True):
    """Full NNFX system with all money management rules."""

    c1 = Metro(fast_period=7, slow_period=14)
    c2 = Stochastic(k_period=14, d_period=3, smooth=5)
    baseline = KijunSen(period=26)
    exit_ind = ChandelierExit(period=22, atr_mult=2.0)
    volume = ATRVolatility(period=14, threshold_mult=1.0)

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
        df = baseline.calculate(df)
        df = exit_ind.calculate(df)
        df = volume.calculate(df)
        if len(df) >= 50:
            prepared[pair] = df

    if not prepared:
        return _empty()

    all_dates = sorted(set().union(*[set(df.index) for df in prepared.values()]))
    open_trades = {}  # pair -> trade
    pending = {}      # pair -> {dir, cl}

    for date in all_dates:

        # === STEP 1: Manage open trades ===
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

            closed = False

            if trade['state'] == 'open':
                # 1. SL
                if trade['direction'] == Signal.LONG and low <= trade['current_sl']:
                    _close_full(trade, date, trade['current_sl'], 'stop_loss')
                    closed = True
                elif trade['direction'] == Signal.SHORT and high >= trade['current_sl']:
                    _close_full(trade, date, trade['current_sl'], 'stop_loss')
                    closed = True

                # 2. Exit indicator
                if not closed and exit_ind.should_exit(df, idx, trade['direction']):
                    _close_full(trade, date, close, 'exit_indicator')
                    closed = True

                # 3. Baseline cross
                if not closed:
                    bl_sig = baseline.get_signal(df, idx)
                    if bl_sig != Signal.NEUTRAL and bl_sig != trade['direction']:
                        _close_full(trade, date, close, 'baseline_cross')
                        closed = True

                # 4. TP -> partial close
                if not closed and use_partial:
                    if trade['direction'] == Signal.LONG and high >= trade['tp']:
                        _partial_close(trade, config)
                    elif trade['direction'] == Signal.SHORT and low <= trade['tp']:
                        _partial_close(trade, config)

                # 4b. TP -> full close (no partial mode)
                if not closed and not use_partial:
                    if trade['direction'] == Signal.LONG and high >= trade['tp']:
                        _close_full(trade, date, trade['tp'], 'take_profit')
                        closed = True
                    elif trade['direction'] == Signal.SHORT and low <= trade['tp']:
                        _close_full(trade, date, trade['tp'], 'take_profit')
                        closed = True

            elif trade['state'] == 'partial':
                # Trailing SL check
                if trade['direction'] == Signal.LONG and low <= trade['current_sl']:
                    _close_remaining(trade, date, trade['current_sl'], 'trailing_stop', config)
                    closed = True
                elif trade['direction'] == Signal.SHORT and high >= trade['current_sl']:
                    _close_remaining(trade, date, trade['current_sl'], 'trailing_stop', config)
                    closed = True

                # Exit indicator on partial
                if not closed and exit_ind.should_exit(df, idx, trade['direction']):
                    _close_remaining(trade, date, close, 'exit_indicator', config)
                    closed = True

                # Baseline cross on partial
                if not closed:
                    bl_sig = baseline.get_signal(df, idx)
                    if bl_sig != Signal.NEUTRAL and bl_sig != trade['direction']:
                        _close_remaining(trade, date, close, 'baseline_cross', config)
                        closed = True

                # Update trailing SL
                if not closed and use_trailing and pd.notna(atr) and atr > 0:
                    if trade['direction'] == Signal.LONG:
                        new_sl = close - atr * config.TRAILING_ACTIVATE_ATR
                        if new_sl > trade['current_sl']:
                            trade['current_sl'] = new_sl
                    else:
                        new_sl = close + atr * config.TRAILING_ACTIVATE_ATR
                        if new_sl < trade['current_sl']:
                            trade['current_sl'] = new_sl

            if closed:
                # Apply PnL
                pnl_dollar = capital * trade['pnl_pct']
                capital += pnl_dollar
                trade['pnl_dollar'] = pnl_dollar
                trade['capital_after'] = capital
                all_trades.append(trade)
                del open_trades[pair]

        # === STEP 2: Pending (One-Candle-Rule) ===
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
                risk = _get_risk(pair, open_trades, config, use_correlation)
                trade = _make_trade(pair, date, close, atr, p['dir'], config, risk, capital)
                open_trades[pair] = trade

            del pending[pair]

        # === STEP 3: New entries ===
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

            # Baseline cross
            bl_sig = baseline.get_signal(df, idx)
            if bl_sig == Signal.NEUTRAL:
                continue

            # C1
            c1s = c1.get_signal(df, idx)
            if c1s != bl_sig:
                continue

            # C2
            c2s = c2.get_signal(df, idx)
            c2_ok = (c2s == bl_sig)

            # Volume
            vol_ok = volume.has_volume(df, idx)

            if c2_ok and vol_ok:
                risk = _get_risk(pair, open_trades, config, use_correlation)
                trade = _make_trade(pair, date, close, atr, bl_sig, config, risk, capital)
                open_trades[pair] = trade
            else:
                pending[pair] = {'dir': bl_sig, 'cl': 1}

        equity_curve.append((date, capital))

    # Close remaining
    for pair, trade in open_trades.items():
        df = prepared[pair]
        trade['exit_date'] = df.index[-1]
        trade['exit_price'] = df['close'].iloc[-1]
        trade['exit_reason'] = 'end_of_data'
        _finalize_eod(trade, config)
        pnl_dollar = capital * trade['pnl_pct']
        capital += pnl_dollar
        trade['pnl_dollar'] = pnl_dollar
        trade['capital_after'] = capital
        all_trades.append(trade)

    return _build_full(all_trades, equity_curve, config, capital, prepared)


# =========================================================================
# Trade helpers
# =========================================================================

def _get_risk(pair, open_trades, config, use_correlation):
    """Get risk % considering correlation."""
    if not use_correlation:
        return config.RISK_PER_TRADE

    for open_pair in open_trades:
        if config.are_correlated(pair, open_pair):
            return config.RISK_CORRELATED
    return config.RISK_PER_TRADE


def _make_trade(pair, date, close, atr, direction, config, risk, capital):
    if direction == Signal.LONG:
        sl = close - config.SL_ATR * atr
        tp = close + config.TP_ATR * atr
    else:
        sl = close + config.SL_ATR * atr
        tp = close - config.TP_ATR * atr

    sl_pips = abs(close - sl)
    if 'JPY' in pair:
        sl_pips *= 100
    else:
        sl_pips *= 10000

    risk_dollar = capital * risk
    dollar_per_pip = risk_dollar / sl_pips if sl_pips > 0 else 0

    return {
        'pair': pair, 'direction': direction,
        'entry_date': date, 'entry_price': close,
        'sl': sl, 'tp': tp, 'initial_sl': sl, 'current_sl': sl,
        'atr': atr, 'risk_pct': risk, 'risk_dollar': risk_dollar,
        'lot_size': dollar_per_pip,
        'state': 'open',  # open -> partial
        'holding_days': 0,
        'exit_price': None, 'exit_reason': None, 'exit_date': None,
        'partial_pnl_pct': 0, 'pnl_pct': 0, 'pnl_pips': 0, 'pnl_dollar': 0,
        'capital_after': 0,
    }


def _close_full(trade, date, exit_price, reason):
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
        trade['pnl_pct'] = trade['risk_pct'] * r

    trade['pnl_pips'] = _to_pips(trade)


def _partial_close(trade, config):
    """Close 50% at TP, move SL to break-even."""
    sl_dist = abs(trade['entry_price'] - trade['initial_sl'])
    if sl_dist <= 0:
        return

    if trade['direction'] == Signal.LONG:
        move = trade['tp'] - trade['entry_price']
    else:
        move = trade['entry_price'] - trade['tp']

    r_at_tp = move / sl_dist
    trade['partial_pnl_pct'] = trade['risk_pct'] * r_at_tp * config.PARTIAL_CLOSE_PCT
    trade['current_sl'] = trade['entry_price']
    trade['state'] = 'partial'


def _close_remaining(trade, date, exit_price, reason, config):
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
        remaining_r = move / sl_dist
        remaining_pnl = trade['risk_pct'] * remaining_r * 0.5
        trade['pnl_pct'] = trade['partial_pnl_pct'] + remaining_pnl
    else:
        trade['pnl_pct'] = trade['partial_pnl_pct']

    trade['pnl_pips'] = _to_pips(trade)


def _finalize_eod(trade, config):
    sl_dist = abs(trade['entry_price'] - trade['initial_sl'])
    if sl_dist <= 0:
        return

    if trade['direction'] == Signal.LONG:
        move = trade['exit_price'] - trade['entry_price']
    else:
        move = trade['entry_price'] - trade['exit_price']

    if trade['state'] == 'partial':
        remaining_r = move / sl_dist
        remaining_pnl = trade['risk_pct'] * remaining_r * 0.5
        trade['pnl_pct'] = trade['partial_pnl_pct'] + remaining_pnl
    else:
        trade['pnl_pct'] = trade['risk_pct'] * move / sl_dist

    trade['pnl_pips'] = _to_pips(trade)


def _to_pips(trade):
    if trade['exit_price'] is None:
        return 0
    if trade['direction'] == Signal.LONG:
        move = trade['exit_price'] - trade['entry_price']
    else:
        move = trade['entry_price'] - trade['exit_price']
    return move * 100 if 'JPY' in trade['pair'] else move * 10000


def _empty():
    return {'trades': 0}


def _build_full(all_trades, equity_curve, config, capital, prepared):
    if not all_trades:
        return _empty()

    wins = [t for t in all_trades if t['pnl_pct'] > 0]
    losses = [t for t in all_trades if t['pnl_pct'] <= 0]
    total = len(all_trades)

    gp_pips = sum(t['pnl_pips'] for t in wins)
    gl_pips = abs(sum(t['pnl_pips'] for t in losses))
    gp_pct = sum(t['pnl_pct'] for t in wins)
    gl_pct = abs(sum(t['pnl_pct'] for t in losses))

    eq_df = pd.DataFrame(equity_curve, columns=['date', 'equity'])
    years = (eq_df['date'].iloc[-1] - eq_df['date'].iloc[0]).days / 365.25
    cagr = ((capital / config.INITIAL_CAPITAL) ** (1 / years) - 1) * 100 if years > 0 and capital > 0 else 0
    eq_df.set_index('date', inplace=True)
    peak = eq_df['equity'].expanding().max()
    dd = (eq_df['equity'] - peak) / peak
    max_dd = dd.min() * 100

    # Yearly stats
    yearly = {}
    for t in all_trades:
        if t.get('entry_date') is None:
            continue
        y = t['entry_date'].year if hasattr(t['entry_date'], 'year') else pd.Timestamp(t['entry_date']).year
        if y not in yearly:
            yearly[y] = {'trades': 0, 'wins': 0, 'pnl_sum': 0}
        yearly[y]['trades'] += 1
        if t['pnl_pct'] > 0:
            yearly[y]['wins'] += 1
        yearly[y]['pnl_sum'] += t['pnl_pct']

    # Per pair
    pair_stats = {}
    for t in all_trades:
        p = t['pair']
        if p not in pair_stats:
            pair_stats[p] = {'trades': 0, 'wins': 0, 'gp_pips': 0, 'gl_pips': 0, 'pnl_sum': 0}
        pair_stats[p]['trades'] += 1
        if t['pnl_pct'] > 0:
            pair_stats[p]['wins'] += 1
            pair_stats[p]['gp_pips'] += t['pnl_pips']
        else:
            pair_stats[p]['gl_pips'] += abs(t['pnl_pips'])
        pair_stats[p]['pnl_sum'] += t['pnl_pct']

    # Exit reasons
    exits = {}
    for t in all_trades:
        r = t['exit_reason']
        if r not in exits:
            exits[r] = {'count': 0, 'pnl_sum': 0}
        exits[r]['count'] += 1
        exits[r]['pnl_sum'] += t['pnl_pct']

    # Correlation stats
    corr_trades = len([t for t in all_trades if t['risk_pct'] < config.RISK_PER_TRADE])

    return {
        'trades': total,
        'wins': len(wins),
        'losses': len(losses),
        'wr': len(wins) / total * 100 if total > 0 else 0,
        'gp_pips': gp_pips, 'gl_pips': gl_pips,
        'net_pips': gp_pips - gl_pips,
        'pf': gp_pct / gl_pct if gl_pct > 0 else 0,
        'cagr': cagr, 'max_dd': max_dd,
        'total_return': (capital / config.INITIAL_CAPITAL - 1) * 100,
        'final_capital': round(capital, 2),
        'tpy': total / years if years > 0 else 0,
        'tojo': total * (len(wins) / total) if total > 0 else 0,
        'years': years,
        'yearly': yearly,
        'by_pair': pair_stats,
        'exits': exits,
        'corr_trades': corr_trades,
        'equity_df': eq_df,
    }


def print_full_results(res, label=""):
    if res['trades'] == 0:
        print("  NO TRADES")
        return

    print()
    print("=" * 80)
    print(f"  FULL NNFX SYSTEM{' - ' + label if label else ''}")
    print("=" * 80)

    print(f"""
  Components:
    C1:       Metro(7/14)
    C2:       Stochastic(14,3,5)
    Baseline: Kijun-Sen(26) no ATR-distance
    Exit:     Chandelier(22, 2.0)
    Volume:   ATRVol(14, 1.0)

  Money Management:
    Risk:     2% (1% if correlated)
    SL:       1.5 x ATR
    TP:       1.0 x ATR (50% partial close)
    Trailing: 2.0 x ATR (after partial)
    BE:       SL -> entry price after TP hit
""")

    print(f"  {'='*60}")
    print(f"  PERFORMANCE")
    print(f"  {'='*60}")
    print(f"  Initial Capital:     ${res.get('initial_cap', 10000):>12,.2f}")
    print(f"  Final Capital:       ${res['final_capital']:>12,.2f}")
    print(f"  Total Return:        {res['total_return']:>11.1f}%")
    print(f"  CAGR:                {res['cagr']:>11.2f}%")
    print(f"  Max Drawdown:        {res['max_dd']:>11.2f}%")
    print(f"  Profit Factor:       {res['pf']:>11.3f}")
    print(f"  CAGR/MaxDD:          {abs(res['cagr']/res['max_dd']) if res['max_dd'] != 0 else 0:>11.2f}")
    print(f"  Years:               {res['years']:>11.1f}")

    print(f"\n  {'='*60}")
    print(f"  TRADE STATISTICS")
    print(f"  {'='*60}")
    print(f"  Total Trades:        {res['trades']:>11}")
    print(f"  Winning:             {res['wins']:>11}")
    print(f"  Losing:              {res['losses']:>11}")
    print(f"  Win Rate:            {res['wr']:>10.1f}%")
    print(f"  Trades/Year:         {res['tpy']:>11.1f}")
    print(f"  TOJO Score:          {res['tojo']:>11.1f}")
    print(f"  Correlated (1%):     {res['corr_trades']:>11}")

    print(f"\n  {'='*60}")
    print(f"  PIPS")
    print(f"  {'='*60}")
    print(f"  Gross Profit:        {res['gp_pips']:>11.0f}")
    print(f"  Gross Loss:          {res['gl_pips']:>11.0f}")
    print(f"  Net Profit:          {res['net_pips']:>11.0f}")

    # Exit reasons
    print(f"\n  {'='*60}")
    print(f"  EXIT REASONS")
    print(f"  {'='*60}")
    print(f"  {'Reason':<20} {'Count':>7} {'%':>7} {'Avg PnL%':>10}")
    print(f"  {'-'*20} {'-'*7} {'-'*7} {'-'*10}")
    for reason, stats in sorted(res['exits'].items(), key=lambda x: x[1]['count'], reverse=True):
        avg = stats['pnl_sum'] / stats['count'] * 100 if stats['count'] > 0 else 0
        pct = stats['count'] / res['trades'] * 100
        print(f"  {reason:<20} {stats['count']:>7} {pct:>6.1f}% {avg:>9.2f}%")

    # Yearly
    print(f"\n  {'='*60}")
    print(f"  YEARLY RESULTS")
    print(f"  {'='*60}")
    print(f"  {'Year':<8} {'Trades':>8} {'Wins':>8} {'WR%':>8} {'PnL%':>10}")
    print(f"  {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*10}")
    for y in sorted(res['yearly'].keys()):
        ys = res['yearly'][y]
        wr = ys['wins'] / ys['trades'] * 100 if ys['trades'] > 0 else 0
        print(f"  {y:<8} {ys['trades']:>8} {ys['wins']:>8} {wr:>7.1f}% {ys['pnl_sum']*100:>9.2f}%")

    # Per pair
    print(f"\n  {'='*60}")
    print(f"  PER PAIR (sorted by Net Pips)")
    print(f"  {'='*60}")
    print(f"  {'Pair':<10} {'Trades':>7} {'WR%':>7} {'GP_Pips':>10} {'GL_Pips':>10} {'Net':>10} {'PF':>7}")
    print(f"  {'-'*10} {'-'*7} {'-'*7} {'-'*10} {'-'*10} {'-'*10} {'-'*7}")

    pairs_sorted = sorted(res['by_pair'].items(),
                          key=lambda x: x[1]['gp_pips'] - x[1]['gl_pips'], reverse=True)
    for pair, ps in pairs_sorted:
        wr = ps['wins'] / ps['trades'] * 100 if ps['trades'] > 0 else 0
        net = ps['gp_pips'] - ps['gl_pips']
        pf = ps['gp_pips'] / ps['gl_pips'] if ps['gl_pips'] > 0 else float('inf')
        print(f"  {pair:<10} {ps['trades']:>7} {wr:>6.1f}% {ps['gp_pips']:>10.1f} "
              f"{ps['gl_pips']:>10.1f} {net:>10.1f} {pf:>7.2f}")

    print("\n" + "=" * 80)


def main():
    print("Loading daily data...")
    pairs_data = load_all_pairs("data")
    pairs_data = validate_data(pairs_data)
    print(f"Loaded {len(pairs_data)} pairs\n")

    config = DailyConfig()

    # === Full system with all features ===
    print("Running FULL SYSTEM (Partial + Trailing + Correlation)...")
    res_full = run_full_system(pairs_data, config,
                                use_correlation=True, use_partial=True, use_trailing=True)
    res_full['initial_cap'] = config.INITIAL_CAPITAL
    print_full_results(res_full, "Partial + Trailing + Correlation")

    # === Comparison: without partial/trailing ===
    print("\n\nRunning PURE SL/TP (no partial, no trailing)...")
    res_pure = run_full_system(pairs_data, config,
                                use_correlation=True, use_partial=False, use_trailing=False)
    res_pure['initial_cap'] = config.INITIAL_CAPITAL

    # === Comparison: without correlation ===
    print("Running NO CORRELATION FILTER...")
    res_nocorr = run_full_system(pairs_data, config,
                                  use_correlation=False, use_partial=True, use_trailing=True)
    res_nocorr['initial_cap'] = config.INITIAL_CAPITAL

    # === Summary comparison ===
    print("\n\n" + "=" * 100)
    print("  VARIANT COMPARISON")
    print("=" * 100)
    print(f"  {'Variant':<40} {'WR%':>7} {'PF':>7} {'CAGR%':>8} {'MaxDD%':>8} "
          f"{'Final$':>12} {'Trades':>7}")
    print("  " + "-" * 96)

    for name, r in [
        ("Full (Partial+Trail+Corr)", res_full),
        ("No Correlation", res_nocorr),
        ("Pure SL/TP (no partial/trail)", res_pure),
    ]:
        if r['trades'] == 0:
            continue
        print(f"  {name:<40} {r['wr']:>6.1f}% {r['pf']:>7.3f} {r['cagr']:>7.2f}% "
              f"{r['max_dd']:>7.2f}% {r['final_capital']:>12,.2f} {r['trades']:>7}")

    print("=" * 100)


if __name__ == "__main__":
    main()
