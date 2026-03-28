"""
Trailing Stop Backtest Engine V2
BUGFIX: Trailing SL wird erst am Tag NACH dem Partial Close aktiviert

Varianten:
- trailing_atr_mult: Abstand des Trailing SL (default 1.5, testen 2.0, 2.5)
- partial_trigger_atr: Wann Partial Close (default 1.0, testen 2.0)
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from dataclasses import dataclass
from enum import Enum

import sys
sys.path.append('..')

from indicators.base import Signal, calculate_atr
import config


class TradeState(Enum):
    OPEN = 1
    PARTIAL_TODAY = 2   # Partial Close HEUTE - kein Trailing heute
    PARTIAL = 3         # Partial Close war gestern oder frueher - Trailing aktiv
    CLOSED = 4


@dataclass
class TrailingTrade:
    pair: str
    entry_date: pd.Timestamp
    entry_price: float
    direction: Signal
    initial_sl: float
    atr_at_entry: float

    state: TradeState = TradeState.OPEN
    current_sl: float = 0.0
    highest_price: float = 0.0  # Fuer Trailing bei LONG
    lowest_price: float = float('inf')  # Fuer Trailing bei SHORT

    partial_close_date: Optional[pd.Timestamp] = None
    partial_close_price: Optional[float] = None
    partial_pnl_percent: float = 0.0

    exit_date: Optional[pd.Timestamp] = None
    exit_price: Optional[float] = None
    exit_reason: Optional[str] = None
    remaining_pnl_percent: float = 0.0
    total_pnl_percent: float = 0.0

    def __post_init__(self):
        self.current_sl = self.initial_sl
        self.highest_price = self.entry_price
        self.lowest_price = self.entry_price


def run_trailing_backtest_v2(
    pairs_data: Dict[str, pd.DataFrame],
    baseline,
    sl_atr_mult: float = 1.5,
    partial_trigger_atr: float = 1.0,  # Wann Partial Close triggert
    trailing_atr_mult: float = 1.5,    # Trailing SL Abstand
    partial_close_pct: float = 0.5,
    risk_per_trade: float = config.RISK_PER_TRADE,
    initial_capital: float = config.INITIAL_CAPITAL,
    algorithm_name: str = None
) -> Dict:
    """
    Backtest mit Trailing Stop Logik V2 (bugfixed).
    """

    trades: List[TrailingTrade] = []
    equity_curve = []
    capital = initial_capital

    # Daten vorbereiten
    prepared_data = {}
    for pair, df in pairs_data.items():
        df = df.copy()
        df['atr'] = calculate_atr(df, config.ATR_PERIOD)
        df = baseline.calculate(df)
        prepared_data[pair] = df

    all_dates = sorted(set().union(*[set(df.index.tolist()) for df in prepared_data.values()]))

    open_trades: Dict[str, TrailingTrade] = {}

    for date in all_dates:

        # Zuerst: PARTIAL_TODAY -> PARTIAL umschalten (neuer Tag)
        for pair, trade in open_trades.items():
            if trade.state == TradeState.PARTIAL_TODAY:
                trade.state = TradeState.PARTIAL

        # 1. Bestehende Trades pruefen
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
            current_atr = df['atr'].iloc[idx]

            if pd.isna(current_atr):
                current_atr = trade.atr_at_entry

            # === STATE: OPEN ===
            if trade.state == TradeState.OPEN:
                if trade.direction == Signal.LONG:
                    # SL Check zuerst
                    if low <= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, "stop_loss", risk_per_trade)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue

                    # Partial Trigger erreicht?
                    tp_level = trade.entry_price + (trade.atr_at_entry * partial_trigger_atr)
                    if high >= tp_level:
                        trade.state = TradeState.PARTIAL_TODAY  # Nicht PARTIAL!
                        trade.partial_close_date = date
                        trade.partial_close_price = tp_level
                        trade.highest_price = high

                        sl_dist = abs(trade.entry_price - trade.initial_sl)
                        profit_dist = tp_level - trade.entry_price
                        r_mult = profit_dist / sl_dist if sl_dist > 0 else 0
                        trade.partial_pnl_percent = (risk_per_trade * r_mult) * partial_close_pct

                        # SL auf Breakeven
                        trade.current_sl = trade.entry_price

                else:  # SHORT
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
                        trade.partial_close_price = tp_level
                        trade.lowest_price = low

                        sl_dist = abs(trade.entry_price - trade.initial_sl)
                        profit_dist = trade.entry_price - tp_level
                        r_mult = profit_dist / sl_dist if sl_dist > 0 else 0
                        trade.partial_pnl_percent = (risk_per_trade * r_mult) * partial_close_pct

                        trade.current_sl = trade.entry_price

            # === STATE: PARTIAL (Trailing aktiv) ===
            elif trade.state == TradeState.PARTIAL:
                if trade.direction == Signal.LONG:
                    # Update highest price
                    if high > trade.highest_price:
                        trade.highest_price = high

                    # Trailing SL basiert auf highest price, nicht close!
                    new_trailing_sl = trade.highest_price - (current_atr * trailing_atr_mult)
                    if new_trailing_sl > trade.current_sl:
                        trade.current_sl = new_trailing_sl

                    # SL getroffen?
                    if low <= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, "trailing_stop",
                                        risk_per_trade, partial_close_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue

                else:  # SHORT
                    if low < trade.lowest_price:
                        trade.lowest_price = low

                    new_trailing_sl = trade.lowest_price + (current_atr * trailing_atr_mult)
                    if new_trailing_sl < trade.current_sl:
                        trade.current_sl = new_trailing_sl

                    if high >= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, "trailing_stop",
                                        risk_per_trade, partial_close_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue

            # === STATE: PARTIAL_TODAY (kein Trailing heute) ===
            # Nichts tun - warten auf naechsten Tag

        # 2. Neue Entries
        for pair, df in prepared_data.items():
            if pair in open_trades:
                continue
            if date not in df.index:
                continue

            idx = df.index.get_loc(date)
            if idx < 50:
                continue

            signal = baseline.get_signal(df, idx)

            if signal != Signal.NEUTRAL:
                close_price = df['close'].iloc[idx]
                atr = df['atr'].iloc[idx]

                if pd.isna(atr) or atr <= 0:
                    continue

                if signal == Signal.LONG:
                    sl = close_price - (atr * sl_atr_mult)
                else:
                    sl = close_price + (atr * sl_atr_mult)

                open_trades[pair] = TrailingTrade(
                    pair=pair,
                    entry_date=date,
                    entry_price=close_price,
                    direction=signal,
                    initial_sl=sl,
                    atr_at_entry=atr
                )

        equity_curve.append({'date': date, 'equity': capital})

    # Offene Trades am Ende schliessen
    for pair, trade in open_trades.items():
        df = prepared_data[pair]
        final_price = df['close'].iloc[-1]
        final_date = df.index[-1]

        if trade.state == TradeState.OPEN:
            _close_trade(trade, final_date, final_price, "end_of_data", risk_per_trade)
        else:
            _close_remaining(trade, final_date, final_price, "end_of_data",
                            risk_per_trade, partial_close_pct)

        capital += capital * trade.total_pnl_percent
        trades.append(trade)

    # Ergebnisse
    return _create_results(trades, equity_curve, initial_capital, baseline, algorithm_name,
                          partial_trigger_atr, trailing_atr_mult)


def _close_trade(trade: TrailingTrade, date, price, reason, risk_per_trade):
    trade.exit_date = date
    trade.exit_price = price
    trade.exit_reason = reason
    trade.state = TradeState.CLOSED

    sl_dist = abs(trade.entry_price - trade.initial_sl)
    if trade.direction == Signal.LONG:
        price_dist = price - trade.entry_price
    else:
        price_dist = trade.entry_price - price

    r_mult = price_dist / sl_dist if sl_dist > 0 else 0
    trade.total_pnl_percent = risk_per_trade * r_mult


def _close_remaining(trade: TrailingTrade, date, price, reason, risk_per_trade, partial_pct):
    trade.exit_date = date
    trade.exit_price = price
    trade.exit_reason = reason
    trade.state = TradeState.CLOSED

    sl_dist = abs(trade.entry_price - trade.initial_sl)
    if trade.direction == Signal.LONG:
        price_dist = price - trade.entry_price
    else:
        price_dist = trade.entry_price - price

    r_mult = price_dist / sl_dist if sl_dist > 0 else 0
    remaining_risk = risk_per_trade * (1 - partial_pct)
    trade.remaining_pnl_percent = remaining_risk * r_mult

    trade.total_pnl_percent = trade.partial_pnl_percent + trade.remaining_pnl_percent


def _create_results(trades, equity_curve, initial_capital, baseline, algorithm_name,
                   partial_trigger_atr, trailing_atr_mult):
    if not trades:
        name = algorithm_name or f"Trailing: {baseline.name}"
        return {"error": "Keine Trades", "algorithm": name}

    trades_df = pd.DataFrame([{
        'pair': t.pair,
        'entry_date': t.entry_date,
        'exit_date': t.exit_date,
        'direction': t.direction.name,
        'entry_price': t.entry_price,
        'exit_price': t.exit_price,
        'initial_sl': t.initial_sl,
        'had_partial_close': t.partial_close_date is not None,
        'partial_pnl': t.partial_pnl_percent,
        'remaining_pnl': t.remaining_pnl_percent,
        'pnl_percent': t.total_pnl_percent,
        'exit_reason': t.exit_reason
    } for t in trades])

    equity_df = pd.DataFrame(equity_curve)
    equity_df.set_index('date', inplace=True)

    from results.analyzer import calculate_detailed_stats

    name = algorithm_name or f"Trailing {baseline.name} (P:{partial_trigger_atr} T:{trailing_atr_mult})"

    stats = calculate_detailed_stats(trades_df, equity_df, initial_capital, name)

    partial_trades = trades_df[trades_df['had_partial_close'] == True]
    stats['trailing_stats'] = {
        'partial_trigger_atr': partial_trigger_atr,
        'trailing_atr_mult': trailing_atr_mult,
        'trades_with_partial_close': len(partial_trades),
        'partial_close_rate': len(partial_trades) / len(trades_df) * 100 if len(trades_df) > 0 else 0,
        'avg_partial_pnl': partial_trades['partial_pnl'].mean() * 100 if len(partial_trades) > 0 else 0,
        'avg_remaining_pnl': partial_trades['remaining_pnl'].mean() * 100 if len(partial_trades) > 0 else 0,
    }

    return stats
