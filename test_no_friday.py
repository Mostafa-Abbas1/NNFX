"""
TEST: Strategie ohne Freitag-Signale
====================================
Teste die Standard-Strategie, aber ohne Trades die auf Freitag-Kerzen-Signalen basieren.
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
    r_multiple: float = 0.0
    holding_days: int = 0

    def __post_init__(self):
        self.current_sl = self.initial_sl


# Strategy config (same as standard)
STRATEGY_CONFIG = {
    'baseline': {'name': 'ALMA', 'period': 50},
    'c1': {'name': 'Stochastic', 'k_period': 14, 'd_period': 3},
    'volume': {'name': 'WAE'},
    'max_baseline_distance_atr': 2.5,
    'risk_per_trade': 0.015,
    'sl_atr': 1.5,
    'partial_tp_atr': 2.0,
    'trailing_sl_atr': 2.0,
    'excluded_pairs': [
        'USDJPY', 'USDCAD', 'GBPUSD', 'EURCAD', 'AUDCAD',
        'EURUSD', 'GBPCAD', 'CHFJPY', 'EURGBP'
    ],
}


def run_backtest_no_friday(pairs_data: Dict[str, pd.DataFrame]) -> tuple:
    """Run backtest excluding Friday signals"""

    cfg = STRATEGY_CONFIG
    partial_close_pct = 0.5
    initial_capital = config.INITIAL_CAPITAL

    baseline = BASELINES['alma'](period=cfg['baseline']['period'])
    c1 = CONFIRMATIONS['stochastic'](
        k_period=cfg['c1']['k_period'],
        d_period=cfg['c1']['d_period']
    )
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
    capital = initial_capital
    skipped_friday = 0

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
                        _close_trade(trade, date, trade.current_sl, "stop_loss", cfg['risk_per_trade'])
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue

                    tp_level = trade.entry_price + (trade.atr_at_entry * cfg['partial_tp_atr'])
                    if high >= tp_level:
                        sl_dist = abs(trade.entry_price - trade.initial_sl)
                        profit_dist = tp_level - trade.entry_price
                        r_mult = profit_dist / sl_dist if sl_dist > 0 else 0
                        trade.partial_pnl_percent = (cfg['risk_per_trade'] * r_mult) * partial_close_pct
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL

                        new_trailing_sl = close - (current_atr * cfg['trailing_sl_atr'])
                        if new_trailing_sl > trade.current_sl:
                            trade.current_sl = new_trailing_sl

                else:  # SHORT
                    if high >= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, "stop_loss", cfg['risk_per_trade'])
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue

                    tp_level = trade.entry_price - (trade.atr_at_entry * cfg['partial_tp_atr'])
                    if low <= tp_level:
                        sl_dist = abs(trade.entry_price - trade.initial_sl)
                        profit_dist = trade.entry_price - tp_level
                        r_mult = profit_dist / sl_dist if sl_dist > 0 else 0
                        trade.partial_pnl_percent = (cfg['risk_per_trade'] * r_mult) * partial_close_pct
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL

                        new_trailing_sl = close + (current_atr * cfg['trailing_sl_atr'])
                        if new_trailing_sl < trade.current_sl:
                            trade.current_sl = new_trailing_sl

            elif trade.state == TradeState.PARTIAL:
                if trade.direction == Signal.LONG:
                    if low <= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, "trailing_stop", cfg['risk_per_trade'], partial_close_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue

                    new_trailing_sl = close - (current_atr * cfg['trailing_sl_atr'])
                    if new_trailing_sl > trade.current_sl:
                        trade.current_sl = new_trailing_sl

                else:  # SHORT
                    if high >= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, "trailing_stop", cfg['risk_per_trade'], partial_close_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue

                    new_trailing_sl = close + (current_atr * cfg['trailing_sl_atr'])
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

            # ============================================================
            # FRIDAY FILTER: Skip signals on Friday (dayofweek = 4)
            # ============================================================
            if date.dayofweek == 4:  # Friday
                # Check if there would have been a signal
                baseline_signal = baseline.get_signal(df, idx)
                if baseline_signal != Signal.NEUTRAL:
                    c1_signal = c1.get_signal(df, idx)
                    if c1_signal == baseline_signal and volume.has_volume(df, idx):
                        skipped_friday += 1
                continue  # Skip Friday regardless
            # ============================================================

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

            if distance_atr > cfg['max_baseline_distance_atr']:
                continue

            if baseline_signal == Signal.LONG:
                sl = close_price - (atr * cfg['sl_atr'])
            else:
                sl = close_price + (atr * cfg['sl_atr'])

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
            _close_trade(trade, final_date, final_price, "end_of_data", cfg['risk_per_trade'])
        else:
            _close_remaining(trade, final_date, final_price, "end_of_data", cfg['risk_per_trade'], partial_close_pct)
        capital += capital * trade.total_pnl_percent
        trades.append(trade)

    return trades, equity_curve, capital, skipped_friday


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
    remaining_pnl = remaining_risk * r_mult
    trade.total_pnl_percent = trade.partial_pnl_percent + remaining_pnl
    trade.holding_days = (date - trade.entry_date).days


def main():
    print("=" * 80)
    print("  TEST: STRATEGIE OHNE FREITAG-SIGNALE")
    print("=" * 80)

    # Load data
    print("\n  Lade Daten...")
    pairs_data = load_all_pairs('data')

    cfg = STRATEGY_CONFIG
    fx_pairs = {k: v for k, v in pairs_data.items()
                if k not in ['BTCUSD', 'ETHUSD', 'BRENTCMDUSD']
                and k not in cfg['excluded_pairs']}

    for pair in fx_pairs:
        fx_pairs[pair] = filter_date_range(fx_pairs[pair], '2010-01-01', '2025-12-31')

    print(f"  {len(fx_pairs)} Paare geladen")

    # Run backtest
    print("\n  Fuehre Backtest durch (ohne Freitag-Signale)...")
    trades, equity_curve, final_capital, skipped = run_backtest_no_friday(fx_pairs)

    # Calculate stats
    initial_capital = config.INITIAL_CAPITAL

    trades_df = pd.DataFrame([{
        'pair': t.pair,
        'direction': t.direction.name,
        'entry_date': t.entry_date,
        'exit_date': t.exit_date,
        'pnl': t.total_pnl_percent * 100,
        'r': t.r_multiple,
        'holding_days': t.holding_days
    } for t in trades])

    equity_df = pd.DataFrame(equity_curve)

    total_trades = len(trades_df)
    wins = len(trades_df[trades_df['pnl'] > 0])
    losses = len(trades_df[trades_df['pnl'] < 0])
    win_rate = wins / total_trades * 100 if total_trades > 0 else 0

    total_return = (final_capital - initial_capital) / initial_capital * 100
    years = (equity_df['date'].iloc[-1] - equity_df['date'].iloc[0]).days / 365.25
    cagr = ((final_capital / initial_capital) ** (1 / years) - 1) * 100

    equity_df['peak'] = equity_df['equity'].cummax()
    equity_df['dd'] = (equity_df['equity'] - equity_df['peak']) / equity_df['peak'] * 100
    max_dd = equity_df['dd'].min()

    gross_profit = trades_df[trades_df['pnl'] > 0]['pnl'].sum()
    gross_loss = abs(trades_df[trades_df['pnl'] < 0]['pnl'].sum())
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')

    # Print results
    print("\n" + "=" * 80)
    print("  ERGEBNISSE")
    print("=" * 80)

    print(f"\n  OHNE FREITAG vs MIT FREITAG:")
    print(f"  {'-'*60}")
    print(f"  {'Metrik':<25} {'Ohne Freitag':>15} {'Mit Freitag':>15}")
    print(f"  {'-'*60}")
    print(f"  {'Total Trades':<25} {total_trades:>15,} {4002:>15,}")
    print(f"  {'Uebersprungene Signale':<25} {skipped:>15,} {0:>15,}")
    print(f"  {'Total Return':<25} {total_return:>14.1f}% {15336.5:>14.1f}%")
    print(f"  {'CAGR':<25} {cagr:>14.1f}% {37.0:>14.1f}%")
    print(f"  {'Max Drawdown':<25} {max_dd:>14.1f}% {-57.4:>14.1f}%")
    print(f"  {'Profit Factor':<25} {profit_factor:>15.2f} {1.18:>15.2f}")
    print(f"  {'Win Rate':<25} {win_rate:>14.1f}% {47.2:>14.1f}%")
    print(f"  {'-'*60}")

    # Difference
    diff_return = total_return - 15336.5
    diff_trades = total_trades - 4002
    diff_dd = max_dd - (-57.4)

    print(f"\n  DIFFERENZ:")
    print(f"    Trades:      {diff_trades:+,} ({diff_trades/4002*100:+.1f}%)")
    print(f"    Return:      {diff_return:+,.1f}%")
    print(f"    Max DD:      {diff_dd:+.1f}% {'(besser)' if diff_dd > 0 else '(schlechter)'}")

    # Yearly breakdown
    trades_df['year'] = pd.to_datetime(trades_df['exit_date']).dt.year
    print(f"\n  JAEHRLICHE PERFORMANCE (Ohne Freitag):")
    print(f"  {'Jahr':<6} {'Trades':>8} {'Win%':>8} {'PnL%':>10}")
    print(f"  {'-'*6} {'-'*8} {'-'*8} {'-'*10}")

    for year in sorted(trades_df['year'].unique()):
        year_trades = trades_df[trades_df['year'] == year]
        year_wins = len(year_trades[year_trades['pnl'] > 0])
        year_wr = year_wins / len(year_trades) * 100 if len(year_trades) > 0 else 0
        year_pnl = year_trades['pnl'].sum()
        print(f"  {year:<6} {len(year_trades):>8} {year_wr:>7.1f}% {year_pnl:>9.1f}%")

    print("\n" + "=" * 80)
    print(f"  FAZIT: Ohne Freitag-Signale")
    print(f"    Return: {total_return:,.1f}% (vs 15,336.5%)")
    print(f"    CAGR: {cagr:.1f}% (vs 37.0%)")
    print(f"    Max DD: {max_dd:.1f}% (vs -57.4%)")
    print("=" * 80)


if __name__ == "__main__":
    main()
