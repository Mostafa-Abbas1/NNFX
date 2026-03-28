"""
NNFX Backtesting Engine
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from enum import Enum

import sys
sys.path.append('..')

from indicators import (
    Signal,
    BaselineIndicator,
    ConfirmationIndicator,
    VolumeIndicator,
    ExitIndicator,
    calculate_atr,
    get_indicator
)
import config


@dataclass
class Trade:
    """Represents a single trade"""
    pair: str
    entry_date: pd.Timestamp
    entry_price: float
    direction: Signal
    sl_price: float
    tp_price: float
    atr_at_entry: float
    exit_date: Optional[pd.Timestamp] = None
    exit_price: Optional[float] = None
    exit_reason: Optional[str] = None
    pnl_pips: Optional[float] = None
    pnl_percent: Optional[float] = None

    def is_open(self) -> bool:
        return self.exit_date is None


@dataclass
class Algorithm:
    """NNFX Algorithm configuration"""
    baseline: BaselineIndicator
    confirmation_1: ConfirmationIndicator
    confirmation_2: ConfirmationIndicator
    volume: VolumeIndicator
    exit_indicator: ExitIndicator

    def calculate_all(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate all indicator values"""
        df = self.baseline.calculate(df)
        df = self.confirmation_1.calculate(df)
        df = self.confirmation_2.calculate(df)
        df = self.volume.calculate(df)
        df = self.exit_indicator.calculate(df)
        return df


class BacktestEngine:
    """
    Main backtesting engine for NNFX strategy.
    """

    def __init__(
        self,
        algorithm: Algorithm,
        risk_per_trade: float = config.RISK_PER_TRADE,
        sl_atr_mult: float = config.SL_ATR_MULTIPLIER,
        tp_atr_mult: float = config.TP_ATR_MULTIPLIER,
        initial_capital: float = config.INITIAL_CAPITAL,
        use_trailing_stop: bool = config.USE_TRAILING_STOP
    ):
        self.algorithm = algorithm
        self.risk_per_trade = risk_per_trade
        self.sl_atr_mult = sl_atr_mult
        self.tp_atr_mult = tp_atr_mult
        self.initial_capital = initial_capital
        self.use_trailing_stop = use_trailing_stop

        # Results
        self.trades: List[Trade] = []
        self.equity_curve: List[Tuple[pd.Timestamp, float]] = []

    def run(self, pairs_data: Dict[str, pd.DataFrame]) -> Dict:
        """
        Run backtest on all pairs.

        Args:
            pairs_data: Dict of {pair_name: DataFrame}

        Returns:
            Dict with results and statistics
        """
        self.trades = []
        self.equity_curve = []
        capital = self.initial_capital

        # Prepare data for all pairs
        prepared_data = {}
        for pair, df in pairs_data.items():
            df = df.copy()
            df['atr'] = calculate_atr(df, config.ATR_PERIOD)
            df = self.algorithm.calculate_all(df)
            prepared_data[pair] = df

        # Find common date range
        all_dates = set()
        for df in prepared_data.values():
            all_dates.update(df.index.tolist())
        all_dates = sorted(all_dates)

        # Track open positions per pair
        open_trades: Dict[str, Trade] = {}

        # Iterate through each day
        for date in all_dates:
            # Check existing trades first
            for pair in list(open_trades.keys()):
                if pair not in prepared_data:
                    continue

                df = prepared_data[pair]
                if date not in df.index:
                    continue

                idx = df.index.get_loc(date)
                trade = open_trades[pair]

                # Check for exit
                exit_result = self._check_exit(df, idx, trade)
                if exit_result is not None:
                    trade.exit_date = date
                    trade.exit_price = exit_result[0]
                    trade.exit_reason = exit_result[1]
                    trade.pnl_pips = self._calculate_pips(trade)
                    trade.pnl_percent = self._calculate_pnl_percent(trade)

                    capital += capital * trade.pnl_percent
                    self.trades.append(trade)
                    del open_trades[pair]

            # Look for new entries
            for pair, df in prepared_data.items():
                if pair in open_trades:
                    continue  # Already have position

                if date not in df.index:
                    continue

                idx = df.index.get_loc(date)
                if idx < 50:  # Need enough history
                    continue

                signal = self._check_entry(df, idx)
                if signal != Signal.NEUTRAL:
                    trade = self._open_trade(pair, df, idx, signal)
                    if trade:
                        open_trades[pair] = trade

            # Record equity
            self.equity_curve.append((date, capital))

        # Close remaining open trades at last price
        for pair, trade in open_trades.items():
            df = prepared_data[pair]
            trade.exit_date = df.index[-1]
            trade.exit_price = df['close'].iloc[-1]
            trade.exit_reason = "end_of_data"
            trade.pnl_pips = self._calculate_pips(trade)
            trade.pnl_percent = self._calculate_pnl_percent(trade)
            capital += capital * trade.pnl_percent
            self.trades.append(trade)

        return self._calculate_statistics()

    def _check_entry(self, df: pd.DataFrame, idx: int) -> Signal:
        """
        Check for valid entry signal.

        NNFX Entry Rules:
        1. Baseline gives signal (cross)
        2. C1 agrees with direction
        3. C2 agrees with direction
        4. Volume confirms
        """
        # Get baseline signal (cross)
        baseline_signal = self.algorithm.baseline.get_signal(df, idx)
        if baseline_signal == Signal.NEUTRAL:
            return Signal.NEUTRAL

        # Check if baseline trend agrees
        trend = self.algorithm.baseline.get_trend(df, idx)
        if trend != baseline_signal:
            return Signal.NEUTRAL

        # C1 must agree
        c1_signal = self.algorithm.confirmation_1.get_signal(df, idx)
        if c1_signal != baseline_signal:
            return Signal.NEUTRAL

        # C2 must agree
        c2_signal = self.algorithm.confirmation_2.get_signal(df, idx)
        if c2_signal != baseline_signal:
            return Signal.NEUTRAL

        # Volume must confirm
        if not self.algorithm.volume.has_volume(df, idx):
            return Signal.NEUTRAL

        return baseline_signal

    def _open_trade(self, pair: str, df: pd.DataFrame, idx: int, signal: Signal) -> Optional[Trade]:
        """Create a new trade"""
        close = df['close'].iloc[idx]
        atr = df['atr'].iloc[idx]

        if pd.isna(atr) or atr <= 0:
            return None

        if signal == Signal.LONG:
            sl = close - (atr * self.sl_atr_mult)
            tp = close + (atr * self.tp_atr_mult)
        else:  # SHORT
            sl = close + (atr * self.sl_atr_mult)
            tp = close - (atr * self.tp_atr_mult)

        return Trade(
            pair=pair,
            entry_date=df.index[idx],
            entry_price=close,
            direction=signal,
            sl_price=sl,
            tp_price=tp,
            atr_at_entry=atr
        )

    def _check_exit(self, df: pd.DataFrame, idx: int, trade: Trade) -> Optional[Tuple[float, str]]:
        """
        Check if trade should be closed.

        Returns: (exit_price, reason) or None
        """
        high = df['high'].iloc[idx]
        low = df['low'].iloc[idx]
        close = df['close'].iloc[idx]

        if trade.direction == Signal.LONG:
            # Check SL
            if low <= trade.sl_price:
                return (trade.sl_price, "stop_loss")
            # Check TP
            if high >= trade.tp_price:
                return (trade.tp_price, "take_profit")
        else:  # SHORT
            # Check SL
            if high >= trade.sl_price:
                return (trade.sl_price, "stop_loss")
            # Check TP
            if low <= trade.tp_price:
                return (trade.tp_price, "take_profit")

        # Check exit indicator
        if self.algorithm.exit_indicator.should_exit(df, idx, trade.direction):
            return (close, "exit_indicator")

        # Check baseline cross against position
        baseline_signal = self.algorithm.baseline.get_signal(df, idx)
        if baseline_signal != Signal.NEUTRAL and baseline_signal != trade.direction:
            return (close, "baseline_cross")

        return None

    def _calculate_pips(self, trade: Trade) -> float:
        """Calculate PnL in pips"""
        if trade.exit_price is None:
            return 0.0

        diff = trade.exit_price - trade.entry_price
        if trade.direction == Signal.SHORT:
            diff = -diff

        # Adjust for JPY pairs
        if 'JPY' in trade.pair:
            return diff * 100
        return diff * 10000

    def _calculate_pnl_percent(self, trade: Trade) -> float:
        """Calculate PnL as percentage of account"""
        if trade.exit_price is None:
            return 0.0

        # Risk amount
        risk = self.risk_per_trade

        # Calculate R multiple
        sl_distance = abs(trade.entry_price - trade.sl_price)
        price_distance = trade.exit_price - trade.entry_price
        if trade.direction == Signal.SHORT:
            price_distance = -price_distance

        if sl_distance == 0:
            return 0.0

        r_multiple = price_distance / sl_distance
        return risk * r_multiple

    def _calculate_statistics(self) -> Dict:
        """Calculate backtest statistics"""
        if not self.trades:
            return {"error": "No trades"}

        df_trades = pd.DataFrame([{
            'pair': t.pair,
            'entry_date': t.entry_date,
            'exit_date': t.exit_date,
            'direction': t.direction.name,
            'pnl_pips': t.pnl_pips,
            'pnl_percent': t.pnl_percent,
            'exit_reason': t.exit_reason
        } for t in self.trades])

        winners = df_trades[df_trades['pnl_percent'] > 0]
        losers = df_trades[df_trades['pnl_percent'] < 0]

        win_rate = len(winners) / len(df_trades) if len(df_trades) > 0 else 0

        # Equity curve analysis
        equity_df = pd.DataFrame(self.equity_curve, columns=['date', 'equity'])
        equity_df.set_index('date', inplace=True)

        # Calculate drawdown
        peak = equity_df['equity'].expanding().max()
        drawdown = (equity_df['equity'] - peak) / peak
        max_drawdown = drawdown.min()

        # Final return
        total_return = (equity_df['equity'].iloc[-1] / self.initial_capital - 1)

        # Profit factor
        gross_profit = winners['pnl_percent'].sum() if len(winners) > 0 else 0
        gross_loss = abs(losers['pnl_percent'].sum()) if len(losers) > 0 else 0
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')

        return {
            'total_trades': len(df_trades),
            'winning_trades': len(winners),
            'losing_trades': len(losers),
            'win_rate': win_rate,
            'total_return': total_return,
            'total_return_pct': total_return * 100,
            'max_drawdown': max_drawdown,
            'max_drawdown_pct': max_drawdown * 100,
            'profit_factor': profit_factor,
            'avg_win_pct': winners['pnl_percent'].mean() * 100 if len(winners) > 0 else 0,
            'avg_loss_pct': losers['pnl_percent'].mean() * 100 if len(losers) > 0 else 0,
            'trades_df': df_trades,
            'equity_curve': equity_df
        }
