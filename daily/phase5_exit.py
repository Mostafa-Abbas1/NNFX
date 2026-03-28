"""
Phase 5: Exit Indicator Test

Base system: Metro(7/14) + Stoch(14,3,5) + Kijun(26) no-dist
Testing each exit indicator on top of this.

Exit logic priority:
1. SL hit -> close at SL
2. Exit indicator fires -> close at close
3. Baseline cross -> close at close
4. TP hit -> close at TP (no partial/trailing in pure test)

Benchmarks:
- No exit (only SL/TP + baseline cross)
- C1 flip as exit (Metro flips direction)

Usage:
    python -m daily.phase5_exit
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pandas as pd
import numpy as np

from indicators.base import Signal, ExitIndicator, calculate_atr
from indicators.baselines import KijunSen
from indicators.confirmations import Stochastic
from indicators.exits import RexOscillator, ASH, SSL, HalfTrend
from data.loader import load_all_pairs, validate_data
from daily.config import DailyConfig
from daily.indicators_c1 import Metro
from daily.indicators_exit import TSI_MA, QQE, ChandelierExit, HeikenAshiExit


class C1FlipExit(ExitIndicator):
    """Use C1 (Metro) flip as exit signal."""

    def __init__(self, fast_period=7, slow_period=14):
        super().__init__("C1-Flip")
        self.metro = Metro(fast_period=fast_period, slow_period=slow_period)
        self._calculated = False

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self._calculated:
            # Metro may already be calculated, check columns
            if 'metro_fast' not in df.columns:
                df = self.metro.calculate(df)
            self._calculated = True
        return df

    def get_signal(self, df: pd.DataFrame, index: int) -> Signal:
        return self.metro.get_signal(df, index)

    def should_exit(self, df: pd.DataFrame, index: int, position: Signal) -> bool:
        if index < 1:
            return False
        sig = self.metro.get_signal(df, index)
        if sig == Signal.NEUTRAL:
            return False
        return sig != position


def run_exit_test(pairs_data, c1, c2, baseline, exit_ind, config,
                  use_breakeven=False, be_trigger_atr=0.10):
    """
    Full backtest with exit indicator.
    Pure SL/TP (no partial/trailing) + exit indicator + baseline cross.
    Optionally: break-even SL at be_trigger_atr profit.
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
        if exit_ind is not None:
            df = exit_ind.calculate(df)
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

            # Break-even logic
            if use_breakeven and trade['be_active'] == False:
                if trade['direction'] == Signal.LONG:
                    if high >= trade['entry_price'] + be_trigger_atr * trade['atr']:
                        trade['current_sl'] = trade['entry_price']
                        trade['be_active'] = True
                else:
                    if low <= trade['entry_price'] - be_trigger_atr * trade['atr']:
                        trade['current_sl'] = trade['entry_price']
                        trade['be_active'] = True

            # 1. SL
            hit = None
            sl = trade['current_sl']
            if trade['direction'] == Signal.LONG:
                if low <= sl:
                    hit = (sl, 'stop_loss' if not trade.get('be_active') else 'break_even')
            else:
                if high >= sl:
                    hit = (sl, 'stop_loss' if not trade.get('be_active') else 'break_even')

            # 2. Exit indicator
            if hit is None and exit_ind is not None:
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

            if c1s == p['dir'] and c2s == p['dir'] and trend == p['dir']:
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

            bl_sig = baseline.get_signal(df, idx)
            if bl_sig == Signal.NEUTRAL:
                continue

            c1s = c1.get_signal(df, idx)
            if c1s != bl_sig:
                continue

            c2s = c2.get_signal(df, idx)
            if c2s == bl_sig:
                trade = _make_trade(pair, close, atr, bl_sig, config)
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
        'initial_sl': sl, 'current_sl': sl, 'atr': atr,
        'exit_price': None, 'exit_reason': None,
        'pnl_pct': 0, 'pnl_pips': 0,
        'be_active': False,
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
            'gp': 0, 'gl': 0, 'net': 0, 'final': 0, 'tpy': 0, 'exits': {}}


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

    print("Base system: Metro(7/14) + Stoch(14,3,5) + Kijun(26) no-dist")
    print()

    tests = [
        # Benchmarks
        ("NO EXIT (SL/TP+BL only)",      None,                           False, 0),
        ("C1-Flip (Metro)",              C1FlipExit(7, 14),              False, 0),

        # New exit indicators
        ("TSI-MA(25,13,3)",              TSI_MA(r=25, s=13, ma_period=3), False, 0),
        ("TSI-MA(25,13,5)",              TSI_MA(r=25, s=13, ma_period=5), False, 0),
        ("TSI-MA(25,13,7)",              TSI_MA(r=25, s=13, ma_period=7), False, 0),
        ("QQE(14,5,4.236)",              QQE(rsi_period=14, smooth=5, factor=4.236), False, 0),
        ("QQE(14,5,3.0)",               QQE(rsi_period=14, smooth=5, factor=3.0), False, 0),
        ("Chandelier(22,3.0)",           ChandelierExit(period=22, atr_mult=3.0), False, 0),
        ("Chandelier(22,2.0)",           ChandelierExit(period=22, atr_mult=2.0), False, 0),
        ("HeikenAshi(2)",                HeikenAshiExit(consecutive=2),  False, 0),
        ("HeikenAshi(3)",                HeikenAshiExit(consecutive=3),  False, 0),

        # Existing exit indicators
        ("Rex(14,14)",                   RexOscillator(period=14, signal_period=14), False, 0),
        ("ASH(9,2)",                     ASH(period=9, smooth=2),        False, 0),
        ("SSL(10)",                      SSL(period=10),                  False, 0),
        ("HalfTrend(2)",                 HalfTrend(amplitude=2),         False, 0),

        # Break-even strategies
        ("BE(0.10 ATR) no exit",         None,                           True, 0.10),
        ("BE(0.10) + TSI-MA(25,13,5)",   TSI_MA(r=25, s=13, ma_period=5), True, 0.10),
        ("BE(0.10) + HeikenAshi(2)",     HeikenAshiExit(consecutive=2),  True, 0.10),
    ]

    results = []
    for name, exit_ind, use_be, be_trigger in tests:
        c1 = Metro(fast_period=7, slow_period=14)
        c2 = Stochastic(k_period=14, d_period=3, smooth=5)
        bl = KijunSen(period=26)

        print(f"Testing {name}...")
        r = run_exit_test(pairs_data, c1, c2, bl, exit_ind, config,
                          use_breakeven=use_be, be_trigger_atr=be_trigger)
        results.append((name, r))
        if r['trades'] > 0:
            print(f"  -> {r['trades']} trades, WR={r['wr']:.1f}%, "
                  f"PF={r['pf']:.2f}, CAGR={r['cagr']:.2f}%, MaxDD={r['dd']:.1f}%")

    results.sort(key=lambda x: x[1]['cagr'], reverse=True)

    print()
    print("=" * 145)
    print("  PHASE 5: EXIT INDICATOR TEST | Metro(7/14) + Stoch(14,3,5) + Kijun(26) no-dist")
    print("  SL=1.5 ATR | TP=1.0 ATR | Baseline Cross Exit | 2% Risk | No Partial/Trailing")
    print("=" * 145)

    hdr = (f"  {'Exit Indicator':<28} {'WR%':>7} {'NetPips':>10} {'GP_Pips':>10} "
           f"{'GL_Pips':>10} {'PF':>7} {'Tr/Yr':>7} {'CAGR%':>8} {'MaxDD%':>8} "
           f"{'Final$':>10} {'Trades':>7}")
    print(hdr)
    print("  " + "-" * 141)

    for name, r in results:
        if r['trades'] == 0:
            print(f"  {name:<28} NO TRADES")
            continue
        print(f"  {name:<28} {r['wr']:>6.1f}% {r['net']:>10.0f} {r['gp']:>10.0f} "
              f"{r['gl']:>10.0f} {r['pf']:>7.2f} {r['tpy']:>7.1f} "
              f"{r['cagr']:>7.2f}% {r['dd']:>7.1f}% "
              f"{r['final']:>10.0f} {r['trades']:>7}")

    print("=" * 145)

    # Exit reason breakdown
    print("\n  EXIT REASON BREAKDOWN (Top 5 by CAGR):")
    print("  " + "-" * 100)
    for name, r in results[:5]:
        if r['trades'] == 0:
            continue
        print(f"\n  {name}:")
        for reason, stats in sorted(r['exits'].items(),
                                     key=lambda x: x[1]['count'], reverse=True):
            avg = stats['pnl_sum'] / stats['count'] * 100 if stats['count'] > 0 else 0
            pct = stats['count'] / r['trades'] * 100
            print(f"    {reason:<20} {stats['count']:>6} ({pct:>5.1f}%)  avg_pnl={avg:>7.2f}%")

    print("\n" + "=" * 145)


if __name__ == "__main__":
    main()
