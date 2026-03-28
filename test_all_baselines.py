"""
TEST ALL BASELINES
==================
Test alle verfuegbaren Baselines mit der aktuellen Strategie-Logik:
- C1: Stochastic Overbought/Oversold (K < 40 = LONG, K > 60 = SHORT)
- Volume: WAE
- Baseline Distance Filter: 2.5 ATR
- Risk: 1.5%, SL: 1.5 ATR, Partial TP: 2.0 ATR, Trailing: 2.0 ATR
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from dataclasses import dataclass
from enum import Enum

from data.loader import load_all_pairs, filter_date_range
from indicators.base import Signal, calculate_atr
from indicators.baselines import BASELINES
from indicators.confirmations import CONFIRMATIONS
from indicators.volume import VOLUME_INDICATORS
import config


class TradeState(Enum):
    OPEN = 1
    PARTIAL = 2
    CLOSED = 3


@dataclass
class Trade:
    pair: str
    entry_date: pd.Timestamp
    entry_price: float
    direction: Signal
    initial_sl: float
    atr_at_entry: float
    state: TradeState = TradeState.OPEN
    current_sl: float = 0.0
    exit_date: Optional[pd.Timestamp] = None
    exit_price: Optional[float] = None
    exit_reason: Optional[str] = None
    partial_pnl_percent: float = 0.0
    total_pnl_percent: float = 0.0

    def __post_init__(self):
        self.current_sl = self.initial_sl


# Strategy config
RISK_PER_TRADE = 0.015
SL_ATR = 1.5
PARTIAL_TP_ATR = 2.0
TRAILING_SL_ATR = 2.0
MAX_BASELINE_DISTANCE_ATR = 2.5
PARTIAL_CLOSE_PCT = 0.5

EXCLUDED_PAIRS = [
    'USDJPY', 'USDCAD', 'GBPUSD', 'EURCAD', 'AUDCAD',
    'EURUSD', 'GBPCAD', 'CHFJPY', 'EURGBP'
]


def run_baseline_test(baseline_name: str, baseline_params: dict, pairs_data: Dict[str, pd.DataFrame]) -> dict:
    """Run backtest with specific baseline"""

    # Create indicators
    baseline_class = BASELINES[baseline_name]
    baseline = baseline_class(**baseline_params)

    c1 = CONFIRMATIONS['stochastic'](k_period=14, d_period=3)
    volume = VOLUME_INDICATORS['wae']()

    # Prepare data
    prepared_data = {}
    for pair, df in pairs_data.items():
        df = df.copy()
        df['atr'] = calculate_atr(df, config.ATR_PERIOD)
        df = baseline.calculate(df)
        df = c1.calculate(df)
        df = volume.calculate(df)
        prepared_data[pair] = df

    trades: List[Trade] = []
    equity_curve = []
    capital = config.INITIAL_CAPITAL
    initial_capital = capital

    all_dates = sorted(set().union(*[set(df.index.tolist()) for df in prepared_data.values()]))
    open_trades: Dict[str, Trade] = {}

    for date in all_dates:
        # Process open trades
        for pair in list(open_trades.keys()):
            if pair not in prepared_data:
                continue
            df = prepared_data[pair]
            if date not in df.index:
                continue

            idx = df.index.get_loc(date)
            trade = open_trades[pair]
            high = df['high'].iloc[idx]
            low = df['low'].iloc[idx]
            close = df['close'].iloc[idx]
            current_atr = df['atr'].iloc[idx] if not pd.isna(df['atr'].iloc[idx]) else trade.atr_at_entry

            if trade.state == TradeState.OPEN:
                if trade.direction == Signal.LONG:
                    if low <= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, "stop_loss")
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue

                    tp_level = trade.entry_price + (trade.atr_at_entry * PARTIAL_TP_ATR)
                    if high >= tp_level:
                        sl_dist = abs(trade.entry_price - trade.initial_sl)
                        profit_dist = tp_level - trade.entry_price
                        r_mult = profit_dist / sl_dist if sl_dist > 0 else 0
                        trade.partial_pnl_percent = (RISK_PER_TRADE * r_mult) * PARTIAL_CLOSE_PCT
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL

                        new_trailing_sl = close - (current_atr * TRAILING_SL_ATR)
                        if new_trailing_sl > trade.current_sl:
                            trade.current_sl = new_trailing_sl

                else:  # SHORT
                    if high >= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, "stop_loss")
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue

                    tp_level = trade.entry_price - (trade.atr_at_entry * PARTIAL_TP_ATR)
                    if low <= tp_level:
                        sl_dist = abs(trade.entry_price - trade.initial_sl)
                        profit_dist = trade.entry_price - tp_level
                        r_mult = profit_dist / sl_dist if sl_dist > 0 else 0
                        trade.partial_pnl_percent = (RISK_PER_TRADE * r_mult) * PARTIAL_CLOSE_PCT
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL

                        new_trailing_sl = close + (current_atr * TRAILING_SL_ATR)
                        if new_trailing_sl < trade.current_sl:
                            trade.current_sl = new_trailing_sl

            elif trade.state == TradeState.PARTIAL:
                if trade.direction == Signal.LONG:
                    if low <= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, "trailing_stop")
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue

                    new_trailing_sl = close - (current_atr * TRAILING_SL_ATR)
                    if new_trailing_sl > trade.current_sl:
                        trade.current_sl = new_trailing_sl

                else:  # SHORT
                    if high >= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, "trailing_stop")
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue

                    new_trailing_sl = close + (current_atr * TRAILING_SL_ATR)
                    if new_trailing_sl < trade.current_sl:
                        trade.current_sl = new_trailing_sl

        # Check for new signals
        for pair, df in prepared_data.items():
            if pair in open_trades:
                continue
            if date not in df.index:
                continue

            idx = df.index.get_loc(date)
            if idx < 50:
                continue

            # Get signals
            baseline_signal = baseline.get_signal(df, idx)
            if baseline_signal == Signal.NEUTRAL:
                continue

            c1_signal = c1.get_signal(df, idx)
            if c1_signal != baseline_signal:
                continue

            if not volume.has_volume(df, idx):
                continue

            close_price = df['close'].iloc[idx]
            atr = df['atr'].iloc[idx]
            if pd.isna(atr) or atr <= 0:
                continue

            baseline_value = baseline.get_baseline_value(df, idx)
            if pd.isna(baseline_value):
                continue

            distance = abs(close_price - baseline_value)
            distance_atr = distance / atr

            if distance_atr > MAX_BASELINE_DISTANCE_ATR:
                continue

            if baseline_signal == Signal.LONG:
                sl = close_price - (atr * SL_ATR)
            else:
                sl = close_price + (atr * SL_ATR)

            open_trades[pair] = Trade(
                pair=pair,
                entry_date=date,
                entry_price=close_price,
                direction=baseline_signal,
                initial_sl=sl,
                atr_at_entry=atr
            )

        equity_curve.append({'date': date, 'equity': capital})

    # Close remaining trades
    for pair, trade in open_trades.items():
        df = prepared_data[pair]
        final_price = df['close'].iloc[-1]
        final_date = df.index[-1]
        if trade.state == TradeState.OPEN:
            _close_trade(trade, final_date, final_price, "end_of_data")
        else:
            _close_remaining(trade, final_date, final_price, "end_of_data")
        capital += capital * trade.total_pnl_percent
        trades.append(trade)

    # Calculate stats
    if len(trades) == 0:
        return {
            'baseline': baseline_name,
            'params': baseline_params,
            'trades': 0,
            'return_pct': 0,
            'cagr': 0,
            'max_dd': 0,
            'win_rate': 0,
            'profit_factor': 0
        }

    trades_df = pd.DataFrame([{
        'pnl': t.total_pnl_percent * 100
    } for t in trades])

    equity_df = pd.DataFrame(equity_curve)

    total_return = (capital - initial_capital) / initial_capital * 100
    years = (equity_df['date'].iloc[-1] - equity_df['date'].iloc[0]).days / 365.25
    cagr = ((capital / initial_capital) ** (1 / years) - 1) * 100 if years > 0 else 0

    equity_df['peak'] = equity_df['equity'].cummax()
    equity_df['dd'] = (equity_df['equity'] - equity_df['peak']) / equity_df['peak'] * 100
    max_dd = equity_df['dd'].min()

    wins = len(trades_df[trades_df['pnl'] > 0])
    win_rate = wins / len(trades_df) * 100

    gross_profit = trades_df[trades_df['pnl'] > 0]['pnl'].sum()
    gross_loss = abs(trades_df[trades_df['pnl'] < 0]['pnl'].sum())
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')

    return {
        'baseline': baseline_name,
        'params': baseline_params,
        'trades': len(trades),
        'return_pct': round(total_return, 1),
        'cagr': round(cagr, 1),
        'max_dd': round(max_dd, 1),
        'win_rate': round(win_rate, 1),
        'profit_factor': round(profit_factor, 2)
    }


def _close_trade(trade, date, price, reason):
    trade.exit_date = date
    trade.exit_price = price
    trade.exit_reason = reason
    trade.state = TradeState.CLOSED
    sl_dist = abs(trade.entry_price - trade.initial_sl)
    price_dist = (price - trade.entry_price) if trade.direction == Signal.LONG else (trade.entry_price - price)
    r_mult = price_dist / sl_dist if sl_dist > 0 else 0
    trade.total_pnl_percent = RISK_PER_TRADE * r_mult


def _close_remaining(trade, date, price, reason):
    trade.exit_date = date
    trade.exit_price = price
    trade.exit_reason = reason
    trade.state = TradeState.CLOSED
    sl_dist = abs(trade.entry_price - trade.initial_sl)
    price_dist = (price - trade.entry_price) if trade.direction == Signal.LONG else (trade.entry_price - price)
    r_mult = price_dist / sl_dist if sl_dist > 0 else 0
    remaining_risk = RISK_PER_TRADE * (1 - PARTIAL_CLOSE_PCT)
    remaining_pnl = remaining_risk * r_mult
    trade.total_pnl_percent = trade.partial_pnl_percent + remaining_pnl


def main():
    print("=" * 90)
    print("  TEST ALLE BASELINES")
    print("=" * 90)
    print("\n  Strategie-Logik:")
    print("    - C1: Stochastic (K < 40 = LONG, K > 60 = SHORT)")
    print("    - Volume: WAE")
    print("    - Baseline Distance: max 2.5 ATR")
    print("    - Risk: 1.5%, SL: 1.5 ATR, Partial TP: 2.0 ATR, Trailing: 2.0 ATR")

    # Load data
    print("\n  Lade Daten...")
    pairs_data = load_all_pairs('data')

    fx_pairs = {k: v for k, v in pairs_data.items()
                if k not in ['BTCUSD', 'ETHUSD', 'BRENTCMDUSD']
                and k not in EXCLUDED_PAIRS}

    for pair in fx_pairs:
        fx_pairs[pair] = filter_date_range(fx_pairs[pair], '2010-01-01', '2025-12-31')

    print(f"  {len(fx_pairs)} Paare geladen")

    # Define baselines to test
    baselines_to_test = [
        ('alma', {'period': 50}),
        ('ema', {'period': 50}),
        ('sma', {'period': 50}),
        ('hma', {'period': 50}),
        ('kijun_sen', {'period': 26}),
        ('kijun_sen', {'period': 50}),
        ('mcginley', {'period': 14}),
        ('mcginley', {'period': 50}),
    ]

    results = []

    print("\n  Teste Baselines...")
    print("-" * 90)

    for baseline_name, params in baselines_to_test:
        print(f"  Testing: {baseline_name.upper()} (Period: {params.get('period', 'default')})...", end=" ", flush=True)
        result = run_baseline_test(baseline_name, params, fx_pairs)
        results.append(result)
        print(f"Return: {result['return_pct']}%, Trades: {result['trades']}")

    # Sort by return
    results.sort(key=lambda x: x['return_pct'], reverse=True)

    # Print results table
    print("\n" + "=" * 90)
    print("  ERGEBNISSE (sortiert nach Return)")
    print("=" * 90)
    print(f"\n  {'Baseline':<20} {'Period':>8} {'Trades':>8} {'Return%':>10} {'CAGR%':>8} {'MaxDD%':>10} {'WinRate%':>10} {'PF':>8}")
    print(f"  {'-'*20} {'-'*8} {'-'*8} {'-'*10} {'-'*8} {'-'*10} {'-'*10} {'-'*8}")

    for r in results:
        period = r['params'].get('period', '-')
        print(f"  {r['baseline'].upper():<20} {period:>8} {r['trades']:>8} {r['return_pct']:>10.1f} {r['cagr']:>8.1f} {r['max_dd']:>10.1f} {r['win_rate']:>10.1f} {r['profit_factor']:>8.2f}")

    # Save to CSV
    results_df = pd.DataFrame(results)
    results_path = Path(__file__).parent / 'results' / 'baseline_comparison.csv'
    results_df.to_csv(results_path, index=False)
    print(f"\n  Ergebnisse gespeichert: {results_path}")

    print("\n" + "=" * 90)
    print(f"  BESTE BASELINE: {results[0]['baseline'].upper()} (Period: {results[0]['params'].get('period', '-')})")
    print(f"  Return: {results[0]['return_pct']}%, CAGR: {results[0]['cagr']}%, Max DD: {results[0]['max_dd']}%")
    print("=" * 90)


if __name__ == "__main__":
    main()
