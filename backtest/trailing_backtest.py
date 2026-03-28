"""
Trailing Stop Backtest Engine
Separate Implementierung für Partial-Close + Trailing Stop Strategie

Logik:
1. Entry mit SL = 1.5 ATR, TP-Zone = 1.0 ATR
2. Bei +1 ATR Profit:
   - 50% Position schließen (Profit sichern)
   - SL auf Breakeven setzen
3. Restliche 50% mit Trailing SL (1.5 ATR unter Preis)
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from dataclasses import dataclass, field
from enum import Enum

import sys
sys.path.append('..')

from indicators.base import Signal, calculate_atr
import config


class TradeState(Enum):
    """Trade-Zustand"""
    OPEN = 1           # Volle Position offen
    PARTIAL = 2        # 50% geschlossen, Rest mit Trailing
    CLOSED = 3         # Komplett geschlossen


@dataclass
class TrailingTrade:
    """Trade mit Trailing Stop Logik"""
    pair: str
    entry_date: pd.Timestamp
    entry_price: float
    direction: Signal
    initial_sl: float
    atr_at_entry: float

    # Aktueller Zustand
    state: TradeState = TradeState.OPEN
    current_sl: float = 0.0

    # Partial Close Info
    partial_close_date: Optional[pd.Timestamp] = None
    partial_close_price: Optional[float] = None
    partial_pnl_percent: float = 0.0

    # Final Close Info
    exit_date: Optional[pd.Timestamp] = None
    exit_price: Optional[float] = None
    exit_reason: Optional[str] = None
    remaining_pnl_percent: float = 0.0

    # Total PnL
    total_pnl_percent: float = 0.0

    def __post_init__(self):
        self.current_sl = self.initial_sl


def run_trailing_backtest(
    pairs_data: Dict[str, pd.DataFrame],
    baseline,
    sl_atr_mult: float = 1.5,
    tp_atr_mult: float = 1.0,
    trailing_atr_mult: float = 1.5,
    partial_close_pct: float = 0.5,
    risk_per_trade: float = config.RISK_PER_TRADE,
    initial_capital: float = config.INITIAL_CAPITAL
) -> Dict:
    """
    Backtest mit Trailing Stop Logik.

    Args:
        pairs_data: Dict mit DataFrames pro Pair
        baseline: Baseline-Indikator Instanz
        sl_atr_mult: SL Multiplikator (default 1.5)
        tp_atr_mult: TP/Partial-Close Trigger (default 1.0)
        trailing_atr_mult: Trailing SL Abstand (default 1.5)
        partial_close_pct: Anteil der Position bei Partial Close (default 0.5)
        risk_per_trade: Risiko pro Trade (default 2%)
        initial_capital: Startkapital

    Returns:
        Dict mit Statistiken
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

    # Alle Daten sammeln
    all_dates = set()
    for df in prepared_data.values():
        all_dates.update(df.index.tolist())
    all_dates = sorted(all_dates)

    # Offene Trades
    open_trades: Dict[str, TrailingTrade] = {}

    for date in all_dates:

        # 1. Bestehende Trades prüfen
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

            # === STATE: OPEN (volle Position) ===
            if trade.state == TradeState.OPEN:

                if trade.direction == Signal.LONG:
                    # SL Check
                    if low <= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, "stop_loss",
                                    risk_per_trade, sl_atr_mult)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue

                    # +1 ATR erreicht? → Partial Close
                    tp_level = trade.entry_price + (trade.atr_at_entry * tp_atr_mult)
                    if high >= tp_level:
                        trade.state = TradeState.PARTIAL
                        trade.partial_close_date = date
                        trade.partial_close_price = tp_level

                        # 50% Profit sichern
                        sl_dist = abs(trade.entry_price - trade.initial_sl)
                        profit_dist = tp_level - trade.entry_price
                        r_mult = profit_dist / sl_dist if sl_dist > 0 else 0
                        trade.partial_pnl_percent = (risk_per_trade * r_mult) * partial_close_pct

                        # SL auf Breakeven
                        trade.current_sl = trade.entry_price

                else:  # SHORT
                    # SL Check
                    if high >= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, "stop_loss",
                                    risk_per_trade, sl_atr_mult)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue

                    # +1 ATR erreicht? → Partial Close
                    tp_level = trade.entry_price - (trade.atr_at_entry * tp_atr_mult)
                    if low <= tp_level:
                        trade.state = TradeState.PARTIAL
                        trade.partial_close_date = date
                        trade.partial_close_price = tp_level

                        sl_dist = abs(trade.entry_price - trade.initial_sl)
                        profit_dist = trade.entry_price - tp_level
                        r_mult = profit_dist / sl_dist if sl_dist > 0 else 0
                        trade.partial_pnl_percent = (risk_per_trade * r_mult) * partial_close_pct

                        trade.current_sl = trade.entry_price

            # === STATE: PARTIAL (50% offen mit Trailing) ===
            if trade.state == TradeState.PARTIAL:

                if trade.direction == Signal.LONG:
                    # Trailing SL aktualisieren
                    new_trailing_sl = close - (current_atr * trailing_atr_mult)
                    if new_trailing_sl > trade.current_sl:
                        trade.current_sl = new_trailing_sl

                    # Trailing SL getroffen?
                    if low <= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, "trailing_stop",
                                        risk_per_trade, sl_atr_mult, partial_close_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue

                else:  # SHORT
                    # Trailing SL aktualisieren
                    new_trailing_sl = close + (current_atr * trailing_atr_mult)
                    if new_trailing_sl < trade.current_sl:
                        trade.current_sl = new_trailing_sl

                    # Trailing SL getroffen?
                    if high >= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, "trailing_stop",
                                        risk_per_trade, sl_atr_mult, partial_close_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue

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
                close = df['close'].iloc[idx]
                atr = df['atr'].iloc[idx]

                if pd.isna(atr) or atr <= 0:
                    continue

                if signal == Signal.LONG:
                    sl = close - (atr * sl_atr_mult)
                else:
                    sl = close + (atr * sl_atr_mult)

                open_trades[pair] = TrailingTrade(
                    pair=pair,
                    entry_date=date,
                    entry_price=close,
                    direction=signal,
                    initial_sl=sl,
                    atr_at_entry=atr
                )

        equity_curve.append({'date': date, 'equity': capital})

    # Offene Trades am Ende schließen
    for pair, trade in open_trades.items():
        df = prepared_data[pair]
        final_price = df['close'].iloc[-1]
        final_date = df.index[-1]

        if trade.state == TradeState.OPEN:
            _close_trade(trade, final_date, final_price, "end_of_data",
                        risk_per_trade, sl_atr_mult)
        else:
            _close_remaining(trade, final_date, final_price, "end_of_data",
                            risk_per_trade, sl_atr_mult, partial_close_pct)

        capital += capital * trade.total_pnl_percent
        trades.append(trade)

    # Ergebnisse erstellen
    return _create_results(trades, equity_curve, initial_capital, baseline)


def _close_trade(trade: TrailingTrade, date, price, reason, risk_per_trade, sl_atr_mult):
    """Schließt einen Trade komplett (State: OPEN)"""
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


def _close_remaining(trade: TrailingTrade, date, price, reason, risk_per_trade, sl_atr_mult, partial_pct):
    """Schließt die verbleibende Position (State: PARTIAL)"""
    trade.exit_date = date
    trade.exit_price = price
    trade.exit_reason = reason
    trade.state = TradeState.CLOSED

    # Remaining PnL (50% der Position)
    sl_dist = abs(trade.entry_price - trade.initial_sl)
    if trade.direction == Signal.LONG:
        price_dist = price - trade.entry_price
    else:
        price_dist = trade.entry_price - price

    r_mult = price_dist / sl_dist if sl_dist > 0 else 0
    remaining_risk = risk_per_trade * (1 - partial_pct)
    trade.remaining_pnl_percent = remaining_risk * r_mult

    # Total = Partial + Remaining
    trade.total_pnl_percent = trade.partial_pnl_percent + trade.remaining_pnl_percent


def _create_results(trades, equity_curve, initial_capital, baseline):
    """Erstellt Ergebnis-Dictionary"""

    if not trades:
        return {"error": "Keine Trades", "algorithm": f"Trailing: {baseline.name}"}

    # DataFrame erstellen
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

    # Import hier um circular imports zu vermeiden
    from results.analyzer import calculate_detailed_stats

    stats = calculate_detailed_stats(
        trades_df,
        equity_df,
        initial_capital,
        f"Trailing: {baseline.name}"
    )

    # Zusätzliche Trailing-spezifische Stats
    partial_trades = trades_df[trades_df['had_partial_close'] == True]
    stats['trailing_stats'] = {
        'trades_with_partial_close': len(partial_trades),
        'partial_close_rate': len(partial_trades) / len(trades_df) * 100 if len(trades_df) > 0 else 0,
        'avg_partial_pnl': partial_trades['partial_pnl'].mean() * 100 if len(partial_trades) > 0 else 0,
        'avg_remaining_pnl': partial_trades['remaining_pnl'].mean() * 100 if len(partial_trades) > 0 else 0,
    }

    return stats
