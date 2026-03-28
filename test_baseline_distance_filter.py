"""
STRATEGIE TEST MIT BASELINE-DISTANZ-FILTER
===========================================
Neue Bedingung: Distanz Close zu Baseline <= 1.5 ATR
Wenn Distanz > 1.5 ATR -> kein Trade
"""

import sys
import time
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from dataclasses import dataclass
from enum import Enum
import statistics

from data.loader import load_all_pairs, filter_date_range
from indicators.base import Signal, calculate_atr
from indicators.baselines import BASELINES
from indicators.confirmations import CONFIRMATIONS
from indicators.volume import VOLUME_INDICATORS
import config


# Verlust-Paare die entfernt werden
EXCLUDED_PAIRS = [
    'USDJPY', 'USDCAD', 'GBPUSD', 'EURCAD', 'AUDCAD',
    'EURUSD', 'GBPCAD', 'CHFJPY', 'EURGBP'
]

# Risiko pro Trade
RISK_PER_TRADE = 0.015  # 1.5%

# NEUER FILTER: Max Distanz zur Baseline
MAX_BASELINE_DISTANCE_ATR = 1.5


class TradeState(Enum):
    OPEN = 1
    PARTIAL_TODAY = 2
    PARTIAL = 3
    CLOSED = 4


@dataclass
class Trade:
    pair: str
    entry_date: pd.Timestamp
    entry_price: float
    direction: Signal
    initial_sl: float
    atr_at_entry: float
    baseline_distance_atr: float = 0.0  # Distanz zur Baseline in ATR
    state: TradeState = TradeState.OPEN
    current_sl: float = 0.0
    highest_price: float = 0.0
    lowest_price: float = float('inf')
    partial_close_date: Optional[pd.Timestamp] = None
    partial_pnl_percent: float = 0.0
    exit_date: Optional[pd.Timestamp] = None
    exit_price: Optional[float] = None
    exit_reason: Optional[str] = None
    remaining_pnl_percent: float = 0.0
    total_pnl_percent: float = 0.0
    r_multiple: float = 0.0
    holding_days: int = 0

    def __post_init__(self):
        self.current_sl = self.initial_sl
        self.highest_price = self.entry_price
        self.lowest_price = self.entry_price


def run_backtest_with_filter(pairs_data: Dict[str, pd.DataFrame], max_distance_atr: float) -> tuple:
    """Backtest mit Baseline-Distanz-Filter"""

    sl_atr_mult = 1.5
    partial_trigger_atr = 2.0
    trailing_atr_mult = 2.5
    partial_close_pct = 0.5
    risk_per_trade = RISK_PER_TRADE
    initial_capital = config.INITIAL_CAPITAL

    baseline = BASELINES['alma'](period=50)
    c1 = CONFIRMATIONS['stochastic'](k_period=14, d_period=3)
    volume = VOLUME_INDICATORS['wae']()

    trades: List[Trade] = []
    equity_curve = []
    capital = initial_capital

    # Stats for filter
    signals_total = 0
    signals_filtered = 0

    prepared_data = {}
    for pair, df in pairs_data.items():
        df = df.copy()
        df['atr'] = calculate_atr(df, config.ATR_PERIOD)
        df = baseline.calculate(df)
        df = c1.calculate(df)
        df = volume.calculate(df)
        prepared_data[pair] = df

    all_dates = sorted(set().union(*[set(df.index.tolist()) for df in prepared_data.values()]))
    open_trades: Dict[str, Trade] = {}

    for date in all_dates:
        # Update partial trades state
        for pair, trade in open_trades.items():
            if trade.state == TradeState.PARTIAL_TODAY:
                trade.state = TradeState.PARTIAL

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
                        _close_trade(trade, date, trade.current_sl, "stop_loss", risk_per_trade)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue

                    tp_level = trade.entry_price + (trade.atr_at_entry * partial_trigger_atr)
                    if high >= tp_level:
                        trade.state = TradeState.PARTIAL_TODAY
                        trade.partial_close_date = date
                        trade.highest_price = high
                        sl_dist = abs(trade.entry_price - trade.initial_sl)
                        profit_dist = tp_level - trade.entry_price
                        r_mult = profit_dist / sl_dist if sl_dist > 0 else 0
                        trade.partial_pnl_percent = (risk_per_trade * r_mult) * partial_close_pct
                        trade.current_sl = trade.entry_price

                else:
                    if high >= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, "stop_loss", risk_per_trade)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue

                    tp_level = trade.entry_price - (trade.atr_at_entry * partial_trigger_atr)
                    if low <= tp_level:
                        trade.state = TradeState.PARTIAL_TODAY
                        trade.partial_close_date = date
                        trade.lowest_price = low
                        sl_dist = abs(trade.entry_price - trade.initial_sl)
                        profit_dist = trade.entry_price - tp_level
                        r_mult = profit_dist / sl_dist if sl_dist > 0 else 0
                        trade.partial_pnl_percent = (risk_per_trade * r_mult) * partial_close_pct
                        trade.current_sl = trade.entry_price

            elif trade.state == TradeState.PARTIAL:
                if trade.direction == Signal.LONG:
                    if high > trade.highest_price:
                        trade.highest_price = high
                    new_trailing_sl = trade.highest_price - (current_atr * trailing_atr_mult)
                    if new_trailing_sl > trade.current_sl:
                        trade.current_sl = new_trailing_sl

                    if low <= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, "trailing_stop", risk_per_trade, partial_close_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue
                else:
                    if low < trade.lowest_price:
                        trade.lowest_price = low
                    new_trailing_sl = trade.lowest_price + (current_atr * trailing_atr_mult)
                    if new_trailing_sl < trade.current_sl:
                        trade.current_sl = new_trailing_sl

                    if high >= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, "trailing_stop", risk_per_trade, partial_close_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue

        # Check for new signals
        for pair, df in prepared_data.items():
            if pair in open_trades:
                continue
            if date not in df.index:
                continue

            idx = df.index.get_loc(date)
            if idx < 50:
                continue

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

            # Get baseline value using the indicator's method
            baseline_value = baseline.get_baseline_value(df, idx)
            if pd.isna(baseline_value):
                continue

            # Calculate distance to baseline in ATR
            distance = abs(close_price - baseline_value)
            distance_atr = distance / atr

            signals_total += 1

            # FILTER: Check if distance is within limit
            if distance_atr > max_distance_atr:
                signals_filtered += 1
                continue

            if baseline_signal == Signal.LONG:
                sl = close_price - (atr * sl_atr_mult)
            else:
                sl = close_price + (atr * sl_atr_mult)

            open_trades[pair] = Trade(
                pair=pair,
                entry_date=date,
                entry_price=close_price,
                direction=baseline_signal,
                initial_sl=sl,
                atr_at_entry=atr,
                baseline_distance_atr=distance_atr
            )

        equity_curve.append({'date': date, 'equity': capital})

    # Close remaining trades
    for pair, trade in open_trades.items():
        df = prepared_data[pair]
        final_price = df['close'].iloc[-1]
        final_date = df.index[-1]
        if trade.state == TradeState.OPEN:
            _close_trade(trade, final_date, final_price, "end_of_data", risk_per_trade)
        else:
            _close_remaining(trade, final_date, final_price, "end_of_data", risk_per_trade, partial_close_pct)
        capital += capital * trade.total_pnl_percent
        trades.append(trade)

    filter_stats = {
        'signals_total': signals_total,
        'signals_filtered': signals_filtered,
        'signals_taken': signals_total - signals_filtered,
        'filter_rate': signals_filtered / signals_total * 100 if signals_total > 0 else 0
    }

    return trades, equity_curve, capital, filter_stats


def _close_trade(trade, date, price, reason, risk_per_trade):
    trade.exit_date = date
    trade.exit_price = price
    trade.exit_reason = reason
    trade.state = TradeState.CLOSED
    sl_dist = abs(trade.entry_price - trade.initial_sl)
    price_dist = (price - trade.entry_price) if trade.direction == Signal.LONG else (trade.entry_price - price)
    r_mult = price_dist / sl_dist if sl_dist > 0 else 0
    trade.r_multiple = r_mult
    trade.total_pnl_percent = risk_per_trade * r_mult
    trade.holding_days = (date - trade.entry_date).days


def _close_remaining(trade, date, price, reason, risk_per_trade, partial_pct):
    trade.exit_date = date
    trade.exit_price = price
    trade.exit_reason = reason
    trade.state = TradeState.CLOSED
    sl_dist = abs(trade.entry_price - trade.initial_sl)
    price_dist = (price - trade.entry_price) if trade.direction == Signal.LONG else (trade.entry_price - price)
    r_mult = price_dist / sl_dist if sl_dist > 0 else 0
    trade.r_multiple = r_mult
    remaining_risk = risk_per_trade * (1 - partial_pct)
    trade.remaining_pnl_percent = remaining_risk * r_mult
    trade.total_pnl_percent = trade.partial_pnl_percent + trade.remaining_pnl_percent
    trade.holding_days = (date - trade.entry_date).days


def create_trades_dataframe(trades: List[Trade]) -> pd.DataFrame:
    data = []
    for t in trades:
        data.append({
            'pair': t.pair,
            'direction': t.direction.name,
            'entry_date': t.entry_date,
            'entry_price': round(t.entry_price, 5),
            'initial_sl': round(t.initial_sl, 5),
            'exit_date': t.exit_date,
            'exit_price': round(t.exit_price, 5) if t.exit_price else None,
            'exit_reason': t.exit_reason,
            'pnl_percent': round(t.total_pnl_percent * 100, 2),
            'r_multiple': round(t.r_multiple, 2),
            'holding_days': t.holding_days,
            'partial_close': t.partial_close_date is not None,
            'baseline_dist_atr': round(t.baseline_distance_atr, 2)
        })
    return pd.DataFrame(data)


def calculate_stats(trades_df: pd.DataFrame, equity_curve: list, initial_capital: float) -> dict:
    total_trades = len(trades_df)
    if total_trades == 0:
        return {'total_trades': 0}

    winning_trades = len(trades_df[trades_df['pnl_percent'] > 0])
    losing_trades = len(trades_df[trades_df['pnl_percent'] < 0])

    win_rate = winning_trades / total_trades * 100 if total_trades > 0 else 0

    avg_win = trades_df[trades_df['pnl_percent'] > 0]['pnl_percent'].mean() if winning_trades > 0 else 0
    avg_loss = trades_df[trades_df['pnl_percent'] < 0]['pnl_percent'].mean() if losing_trades > 0 else 0

    avg_r = trades_df['r_multiple'].mean()

    gross_profit = trades_df[trades_df['pnl_percent'] > 0]['pnl_percent'].sum()
    gross_loss = abs(trades_df[trades_df['pnl_percent'] < 0]['pnl_percent'].sum())
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')

    equity_df = pd.DataFrame(equity_curve)
    final_equity = equity_df['equity'].iloc[-1]
    total_return = (final_equity - initial_capital) / initial_capital * 100

    equity_df['peak'] = equity_df['equity'].cummax()
    equity_df['drawdown'] = (equity_df['equity'] - equity_df['peak']) / equity_df['peak'] * 100
    max_drawdown = equity_df['drawdown'].min()

    years = (equity_df['date'].iloc[-1] - equity_df['date'].iloc[0]).days / 365.25
    cagr = ((final_equity / initial_capital) ** (1 / years) - 1) * 100 if years > 0 else 0

    # Median drawdown
    negative_dds = equity_df['drawdown'][equity_df['drawdown'] < 0]
    median_dd = negative_dds.median() if len(negative_dds) > 0 else 0

    return {
        'total_trades': total_trades,
        'winning_trades': winning_trades,
        'losing_trades': losing_trades,
        'win_rate': win_rate,
        'avg_win_pct': avg_win,
        'avg_loss_pct': avg_loss,
        'avg_r_multiple': avg_r,
        'profit_factor': profit_factor,
        'total_return_pct': total_return,
        'max_drawdown_pct': max_drawdown,
        'median_drawdown_pct': median_dd,
        'cagr_pct': cagr,
        'final_equity': final_equity,
    }


def main():
    print("\n" + "=" * 80)
    print("  STRATEGIE TEST MIT BASELINE-DISTANZ-FILTER")
    print("=" * 80)
    print(f"\n  NEUER FILTER: Distanz Close zu Baseline <= {MAX_BASELINE_DISTANCE_ATR} ATR")
    print("  Wenn Distanz groesser -> Trade wird NICHT genommen")
    print("=" * 80)

    # Load data
    print("\n[1/3] Lade Daten...")
    pairs_data = load_all_pairs('data')

    fx_pairs = {k: v for k, v in pairs_data.items()
                if k not in ['BTCUSD', 'ETHUSD', 'BRENTCMDUSD']
                and k not in EXCLUDED_PAIRS}

    for pair in fx_pairs:
        fx_pairs[pair] = filter_date_range(fx_pairs[pair], '2010-01-01', '2025-12-31')

    print(f"    {len(fx_pairs)} Paare geladen")

    # Run both backtests
    print("\n[2/3] Fuehre Backtests durch...")

    # Without filter (baseline)
    print("    -> Ohne Filter...")
    start_time = time.time()
    trades_no_filter, equity_no_filter, capital_no_filter, _ = run_backtest_with_filter(
        fx_pairs, max_distance_atr=float('inf')
    )
    time_no_filter = time.time() - start_time

    # With filter
    print(f"    -> Mit Filter (Max {MAX_BASELINE_DISTANCE_ATR} ATR)...")
    start_time = time.time()
    trades_filter, equity_filter, capital_filter, filter_stats = run_backtest_with_filter(
        fx_pairs, max_distance_atr=MAX_BASELINE_DISTANCE_ATR
    )
    time_filter = time.time() - start_time

    # Calculate stats
    print("\n[3/3] Berechne Statistiken...")

    trades_df_no_filter = create_trades_dataframe(trades_no_filter)
    stats_no_filter = calculate_stats(trades_df_no_filter, equity_no_filter, config.INITIAL_CAPITAL)

    trades_df_filter = create_trades_dataframe(trades_filter)
    stats_filter = calculate_stats(trades_df_filter, equity_filter, config.INITIAL_CAPITAL)

    # Results
    print("\n" + "=" * 80)
    print("  FILTER STATISTIKEN")
    print("=" * 80)
    print(f"\n  Signale gesamt:        {filter_stats['signals_total']}")
    print(f"  Signale gefiltert:     {filter_stats['signals_filtered']} ({filter_stats['filter_rate']:.1f}%)")
    print(f"  Signale genommen:      {filter_stats['signals_taken']}")

    print("\n" + "=" * 80)
    print("  VERGLEICH: OHNE FILTER vs MIT FILTER")
    print("=" * 80)

    print(f"\n  {'Metrik':<25} {'Ohne Filter':>15} {'Mit Filter':>15} {'Differenz':>15}")
    print(f"  {'-'*25} {'-'*15} {'-'*15} {'-'*15}")

    metrics = [
        ('Total Trades', 'total_trades', '', 0),
        ('Win Rate %', 'win_rate', '%', 1),
        ('Avg R-Multiple', 'avg_r_multiple', '', 2),
        ('Profit Factor', 'profit_factor', '', 2),
        ('Total Return %', 'total_return_pct', '%', 1),
        ('CAGR %', 'cagr_pct', '%', 1),
        ('Max Drawdown %', 'max_drawdown_pct', '%', 1),
        ('Median Drawdown %', 'median_drawdown_pct', '%', 1),
    ]

    for name, key, suffix, decimals in metrics:
        val_no = stats_no_filter.get(key, 0)
        val_f = stats_filter.get(key, 0)

        if key == 'total_trades':
            diff = val_f - val_no
            diff_str = f"{diff:+d}"
        else:
            diff = val_f - val_no
            diff_str = f"{diff:+.{decimals}f}{suffix}"

        if decimals == 0:
            print(f"  {name:<25} {val_no:>15,} {val_f:>15,} {diff_str:>15}")
        else:
            print(f"  {name:<25} {val_no:>14.{decimals}f}{suffix} {val_f:>14.{decimals}f}{suffix} {diff_str:>15}")

    # Additional analysis: distance distribution of taken trades
    if len(trades_df_filter) > 0:
        print("\n" + "=" * 80)
        print("  BASELINE-DISTANZ VERTEILUNG (genommene Trades)")
        print("=" * 80)

        dist_col = trades_df_filter['baseline_dist_atr']
        print(f"\n  Min Distanz:           {dist_col.min():.2f} ATR")
        print(f"  Max Distanz:           {dist_col.max():.2f} ATR")
        print(f"  Mean Distanz:          {dist_col.mean():.2f} ATR")
        print(f"  Median Distanz:        {dist_col.median():.2f} ATR")

        # Win rate by distance buckets
        print(f"\n  WIN RATE NACH DISTANZ:")
        print(f"  {'-'*50}")

        buckets = [(0, 0.5), (0.5, 1.0), (1.0, 1.5)]
        for low, high in buckets:
            bucket_trades = trades_df_filter[
                (trades_df_filter['baseline_dist_atr'] >= low) &
                (trades_df_filter['baseline_dist_atr'] < high)
            ]
            if len(bucket_trades) > 0:
                wins = len(bucket_trades[bucket_trades['pnl_percent'] > 0])
                wr = wins / len(bucket_trades) * 100
                avg_r = bucket_trades['r_multiple'].mean()
                print(f"  {low:.1f} - {high:.1f} ATR:  {len(bucket_trades):>4} Trades, {wr:.1f}% Win, Avg R: {avg_r:.2f}")

    print("\n" + "=" * 80)
    print("  FAZIT")
    print("=" * 80)

    return_diff = stats_filter['total_return_pct'] - stats_no_filter['total_return_pct']
    dd_diff = stats_filter['max_drawdown_pct'] - stats_no_filter['max_drawdown_pct']
    median_dd_diff = stats_filter['median_drawdown_pct'] - stats_no_filter['median_drawdown_pct']

    print(f"\n  Filter Rate:           {filter_stats['filter_rate']:.1f}% der Signale wurden gefiltert")
    print(f"  Return Aenderung:      {return_diff:+,.1f}%")
    print(f"  Max DD Aenderung:      {dd_diff:+.1f}%")
    print(f"  Median DD Aenderung:   {median_dd_diff:+.1f}%")

    if dd_diff > 0 and return_diff > 0:
        print("\n  -> Filter VERBESSERT sowohl Return als auch Drawdown!")
    elif dd_diff > 0 and return_diff < 0:
        ratio = abs(dd_diff) / abs(return_diff) if return_diff != 0 else 0
        print(f"\n  -> DD verbessert um {dd_diff:+.1f}%, aber Return sinkt um {return_diff:+.1f}%")
        print(f"     Verhaeltnis: {ratio:.2f}x DD-Verbesserung pro Return-Verlust")
    elif dd_diff < 0:
        print("\n  -> Filter VERSCHLECHTERT den Drawdown - nicht empfohlen")
    print()


if __name__ == "__main__":
    main()
