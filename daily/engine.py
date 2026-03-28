"""
NNFX Daily Backtesting Engine - Standard NNFX Rules

Implements all core NNFX algorithm rules:
- Baseline cross + ATR distance filter
- C1 + C2 confirmation
- Volume confirmation
- One-Candle-Rule (1 bar delay for C2/Volume)
- Exit: Exit indicator, Baseline cross, C1 flip, SL
- Partial close (50% at 1x ATR, SL -> Break-Even)
- Trailing stop (after 2x ATR)
- Correlated pairs risk reduction
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from enum import Enum

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from indicators import (
    Signal,
    BaselineIndicator,
    ConfirmationIndicator,
    VolumeIndicator,
    ExitIndicator,
    calculate_atr,
    get_indicator
)
from daily.config import DailyConfig


class TradeState(Enum):
    OPEN = "open"              # Full position, waiting for TP or SL
    PARTIAL = "partial"        # 50% closed at TP, rest trailing
    CLOSED = "closed"          # Fully closed


@dataclass
class Trade:
    """Represents a single NNFX trade"""
    pair: str
    entry_date: pd.Timestamp
    entry_price: float
    direction: Signal           # LONG or SHORT
    initial_sl: float
    tp_price: float
    atr_at_entry: float

    # State management
    state: TradeState = TradeState.OPEN
    current_sl: float = 0.0     # Updated by trailing

    # Exit info
    exit_date: Optional[pd.Timestamp] = None
    exit_price: Optional[float] = None
    exit_reason: Optional[str] = None

    # PnL
    partial_pnl_pct: float = 0.0   # PnL from partial close (50%)
    total_pnl_pct: float = 0.0     # Total PnL (partial + remaining)
    r_multiple: float = 0.0
    pnl_pips: float = 0.0

    # Tracking
    holding_days: int = 0

    def __post_init__(self):
        if self.current_sl == 0.0:
            self.current_sl = self.initial_sl

    def is_open(self) -> bool:
        return self.state != TradeState.CLOSED


@dataclass
class PendingSignal:
    """One-Candle-Rule: stores a pending baseline signal for 1 bar"""
    pair: str
    direction: Signal
    baseline_value: float
    atr: float
    candles_remaining: int = 1   # Only 1 candle allowed


@dataclass
class Algorithm:
    """NNFX Algorithm component configuration"""
    baseline: BaselineIndicator
    c1: ConfirmationIndicator
    c2: ConfirmationIndicator
    volume: VolumeIndicator
    exit_indicator: Optional[ExitIndicator] = None

    def calculate_all(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate all indicator values on a copy"""
        df = df.copy()
        df = self.baseline.calculate(df)
        df = self.c1.calculate(df)
        df = self.c2.calculate(df)
        df = self.volume.calculate(df)
        if self.exit_indicator is not None:
            df = self.exit_indicator.calculate(df)
        return df


class DailyBacktestEngine:
    """
    Main NNFX Daily backtesting engine.

    Iterates day-by-day across all pairs. On each closed daily candle:
    1. Manage open trades (check SL, TP, exits)
    2. Look for new entries (baseline cross + confirmations)
    """

    def __init__(self, algorithm: Algorithm, config: DailyConfig = None):
        self.algo = algorithm
        self.cfg = config or DailyConfig()

        # Results
        self.trades: List[Trade] = []
        self.equity_curve: List[Tuple[pd.Timestamp, float]] = []

    def run(self, pairs_data: Dict[str, pd.DataFrame],
            start_date: str = None, end_date: str = None) -> Dict:
        """
        Run backtest on all pairs.

        Args:
            pairs_data: {pair_name: DataFrame with OHLCV}
            start_date: optional filter
            end_date: optional filter

        Returns:
            Dict with all statistics and metrics
        """
        self.trades = []
        self.equity_curve = []
        capital = self.cfg.INITIAL_CAPITAL

        # Prepare data: calculate indicators for each pair
        prepared = {}
        for pair, df in pairs_data.items():
            if pair not in self.cfg.PAIRS:
                continue
            df = df.copy()
            df['atr'] = calculate_atr(df, self.cfg.ATR_PERIOD)
            df = self.algo.calculate_all(df)

            # Apply date filters
            if start_date:
                df = df[df.index >= start_date]
            if end_date:
                df = df[df.index <= end_date]

            if len(df) >= 50:
                prepared[pair] = df

        if not prepared:
            return {"error": "No valid pairs with sufficient data"}

        # Collect all unique dates across pairs
        all_dates = sorted(set().union(*[set(df.index) for df in prepared.values()]))

        # State tracking
        open_trades: Dict[str, Trade] = {}          # pair -> Trade
        pending_signals: Dict[str, PendingSignal] = {}  # pair -> PendingSignal

        # Day-by-day loop
        for date in all_dates:

            # === STEP 1: Manage open trades ===
            for pair in list(open_trades.keys()):
                if pair not in prepared or date not in prepared[pair].index:
                    continue

                df = prepared[pair]
                idx = df.index.get_loc(date)
                trade = open_trades[pair]
                trade.holding_days += 1

                closed = self._manage_trade(df, idx, trade, capital)
                if closed:
                    capital = self._apply_pnl(trade, capital)
                    self.trades.append(trade)
                    del open_trades[pair]

            # === STEP 2: Check pending signals (One-Candle-Rule) ===
            for pair in list(pending_signals.keys()):
                if pair in open_trades:
                    del pending_signals[pair]
                    continue

                if pair not in prepared or date not in prepared[pair].index:
                    pending_signals[pair].candles_remaining -= 1
                    if pending_signals[pair].candles_remaining < 0:
                        del pending_signals[pair]
                    continue

                df = prepared[pair]
                idx = df.index.get_loc(date)
                pending = pending_signals[pair]
                pending.candles_remaining -= 1

                # Try to complete the entry with C2 and Volume now
                entry = self._try_complete_pending(df, idx, pending)
                if entry:
                    risk = self._get_risk(pair, open_trades)
                    trade = self._create_trade(pair, df, idx, entry, risk)
                    if trade:
                        open_trades[pair] = trade

                # Remove expired pending
                if pending.candles_remaining < 0 or entry:
                    del pending_signals[pair]

            # === STEP 3: Look for new entries ===
            for pair in prepared:
                if pair in open_trades or pair in pending_signals:
                    continue

                df = prepared[pair]
                if date not in df.index:
                    continue

                idx = df.index.get_loc(date)
                if idx < 50:
                    continue

                result = self._check_entry(df, idx)
                if result == "full_entry":
                    risk = self._get_risk(pair, open_trades)
                    trade = self._create_trade(
                        pair, df, idx, df['close'].iloc[idx], risk,
                        direction=self._get_entry_direction(df, idx)
                    )
                    if trade:
                        open_trades[pair] = trade

                elif result == "pending" and self.cfg.ONE_CANDLE_RULE:
                    # Baseline + C1 agree, but C2 or Volume missing
                    atr = df['atr'].iloc[idx]
                    baseline_val = self.algo.baseline.get_baseline_value(df, idx)
                    direction = self._get_entry_direction(df, idx)
                    pending_signals[pair] = PendingSignal(
                        pair=pair,
                        direction=direction,
                        baseline_value=baseline_val,
                        atr=atr
                    )

            # Record equity
            self.equity_curve.append((date, capital))

        # Close remaining open trades at last available price
        for pair, trade in open_trades.items():
            df = prepared[pair]
            trade.exit_date = df.index[-1]
            trade.exit_price = df['close'].iloc[-1]
            trade.exit_reason = "end_of_data"
            trade.state = TradeState.CLOSED
            self._finalize_trade(trade)
            capital = self._apply_pnl(trade, capital)
            self.trades.append(trade)

        return self._calculate_metrics(capital)

    # =========================================================================
    # ENTRY LOGIC
    # =========================================================================

    def _get_entry_direction(self, df: pd.DataFrame, idx: int) -> Signal:
        """Get entry direction from baseline signal"""
        return self.algo.baseline.get_signal(df, idx)

    def _check_entry(self, df: pd.DataFrame, idx: int) -> str:
        """
        Check for valid entry signal on this candle.

        Returns:
            "full_entry" - all conditions met
            "pending"    - baseline + C1 agree, waiting for C2/Volume (One-Candle-Rule)
            "none"       - no signal
        """
        close = df['close'].iloc[idx]
        atr = df['atr'].iloc[idx]

        if pd.isna(atr) or atr <= 0:
            return "none"

        # 1. Baseline must give a cross signal
        baseline_signal = self.algo.baseline.get_signal(df, idx)
        if baseline_signal == Signal.NEUTRAL:
            return "none"

        # 2. Price must not be more than 1x ATR from baseline
        baseline_value = self.algo.baseline.get_baseline_value(df, idx)
        if pd.isna(baseline_value):
            return "none"
        distance = abs(close - baseline_value)
        if distance > self.cfg.MAX_BASELINE_DISTANCE_ATR * atr:
            return "none"

        # 3. C1 must agree with baseline direction
        c1_signal = self.algo.c1.get_signal(df, idx)
        if c1_signal != baseline_signal:
            return "none"

        # 4. C2 must agree
        c2_signal = self.algo.c2.get_signal(df, idx)
        c2_agrees = (c2_signal == baseline_signal)

        # 5. Volume must confirm
        has_vol = self.algo.volume.has_volume(df, idx)

        if c2_agrees and has_vol:
            return "full_entry"
        elif self.cfg.ONE_CANDLE_RULE:
            # Baseline + C1 agree, but C2 or Volume don't -> pending
            return "pending"

        return "none"

    def _try_complete_pending(self, df: pd.DataFrame, idx: int,
                              pending: PendingSignal) -> Optional[float]:
        """
        Try to complete a pending entry (One-Candle-Rule).
        C2 and Volume must now agree. Baseline + C1 were already confirmed.

        Returns entry price (close) if successful, None otherwise.
        """
        close = df['close'].iloc[idx]
        atr = df['atr'].iloc[idx]

        if pd.isna(atr) or atr <= 0:
            return None

        # Re-check baseline distance (price may have moved)
        baseline_value = self.algo.baseline.get_baseline_value(df, idx)
        if pd.isna(baseline_value):
            return None
        distance = abs(close - baseline_value)
        if distance > self.cfg.MAX_BASELINE_DISTANCE_ATR * atr:
            return None

        # C1 must still agree
        c1_signal = self.algo.c1.get_signal(df, idx)
        if c1_signal != pending.direction:
            return None

        # C2 must now agree
        c2_signal = self.algo.c2.get_signal(df, idx)
        if c2_signal != pending.direction:
            return None

        # Volume must now confirm
        if not self.algo.volume.has_volume(df, idx):
            return None

        return close

    def _create_trade(self, pair: str, df: pd.DataFrame, idx: int,
                      entry_price: float, risk: float,
                      direction: Signal = None) -> Optional[Trade]:
        """Create a new trade with SL and TP"""
        close = df['close'].iloc[idx]
        atr = df['atr'].iloc[idx]

        if pd.isna(atr) or atr <= 0:
            return None

        if direction is None:
            direction = self.algo.baseline.get_signal(df, idx)
        if direction == Signal.NEUTRAL:
            return None

        if direction == Signal.LONG:
            sl = close - (atr * self.cfg.SL_ATR)
            tp = close + (atr * self.cfg.TP_ATR)
        else:
            sl = close + (atr * self.cfg.SL_ATR)
            tp = close - (atr * self.cfg.TP_ATR)

        return Trade(
            pair=pair,
            entry_date=df.index[idx],
            entry_price=close,
            direction=direction,
            initial_sl=sl,
            tp_price=tp,
            atr_at_entry=atr,
        )

    # =========================================================================
    # TRADE MANAGEMENT (Exit, Partial Close, Trailing)
    # =========================================================================

    def _manage_trade(self, df: pd.DataFrame, idx: int,
                      trade: Trade, capital: float) -> bool:
        """
        Manage an open trade. Check exits in priority order.

        Returns True if trade was closed.
        """
        high = df['high'].iloc[idx]
        low = df['low'].iloc[idx]
        close = df['close'].iloc[idx]

        if trade.state == TradeState.OPEN:
            return self._manage_open(df, idx, trade, high, low, close)
        elif trade.state == TradeState.PARTIAL:
            return self._manage_partial(df, idx, trade, high, low, close)

        return False

    def _manage_open(self, df: pd.DataFrame, idx: int, trade: Trade,
                     high: float, low: float, close: float) -> bool:
        """Manage a fully open position"""

        # --- Priority 1: Stop Loss ---
        if trade.direction == Signal.LONG:
            if low <= trade.current_sl:
                self._close_trade(trade, df.index[idx], trade.current_sl, "stop_loss")
                return True
        else:
            if high >= trade.current_sl:
                self._close_trade(trade, df.index[idx], trade.current_sl, "stop_loss")
                return True

        # --- Priority 2: Take Profit (partial close) ---
        if trade.direction == Signal.LONG:
            if high >= trade.tp_price:
                self._partial_close(trade, df.index[idx])
                # Don't return True - trade transitions to PARTIAL
        else:
            if low <= trade.tp_price:
                self._partial_close(trade, df.index[idx])

        # If we just went to PARTIAL, skip remaining exit checks this candle
        if trade.state == TradeState.PARTIAL:
            return False

        # --- Priority 3: Exit Indicator ---
        if self.algo.exit_indicator is not None:
            if self.algo.exit_indicator.should_exit(df, idx, trade.direction):
                self._close_trade(trade, df.index[idx], close, "exit_indicator")
                return True

        # --- Priority 4: Baseline Cross ---
        baseline_signal = self.algo.baseline.get_signal(df, idx)
        if baseline_signal != Signal.NEUTRAL and baseline_signal != trade.direction:
            self._close_trade(trade, df.index[idx], close, "baseline_cross")
            return True

        # --- Priority 5: C1 flips ---
        c1_signal = self.algo.c1.get_signal(df, idx)
        if c1_signal != Signal.NEUTRAL and c1_signal != trade.direction:
            self._close_trade(trade, df.index[idx], close, "c1_flip")
            return True

        return False

    def _manage_partial(self, df: pd.DataFrame, idx: int, trade: Trade,
                        high: float, low: float, close: float) -> bool:
        """Manage a partial position (50% already closed at TP)"""

        # Check if trailing SL is hit
        if trade.direction == Signal.LONG:
            if low <= trade.current_sl:
                self._close_remaining(trade, df.index[idx], trade.current_sl)
                return True
            # Update trailing SL: only move up, never down
            atr = df['atr'].iloc[idx]
            if not pd.isna(atr) and atr > 0:
                new_sl = close - (atr * self.cfg.TRAILING_ACTIVATE_ATR)
                if new_sl > trade.current_sl:
                    trade.current_sl = new_sl
        else:
            if high >= trade.current_sl:
                self._close_remaining(trade, df.index[idx], trade.current_sl)
                return True
            atr = df['atr'].iloc[idx]
            if not pd.isna(atr) and atr > 0:
                new_sl = close + (atr * self.cfg.TRAILING_ACTIVATE_ATR)
                if new_sl < trade.current_sl:
                    trade.current_sl = new_sl

        # Exit indicator can still close partial position
        if self.algo.exit_indicator is not None:
            if self.algo.exit_indicator.should_exit(df, idx, trade.direction):
                self._close_remaining(trade, df.index[idx], close)
                return True

        # Baseline cross closes remaining
        baseline_signal = self.algo.baseline.get_signal(df, idx)
        if baseline_signal != Signal.NEUTRAL and baseline_signal != trade.direction:
            self._close_remaining(trade, df.index[idx], close)
            return True

        # C1 flip closes remaining
        c1_signal = self.algo.c1.get_signal(df, idx)
        if c1_signal != Signal.NEUTRAL and c1_signal != trade.direction:
            self._close_remaining(trade, df.index[idx], close)
            return True

        return False

    def _close_trade(self, trade: Trade, date: pd.Timestamp,
                     exit_price: float, reason: str):
        """Close a full position"""
        trade.exit_date = date
        trade.exit_price = exit_price
        trade.exit_reason = reason
        trade.state = TradeState.CLOSED

        sl_distance = abs(trade.entry_price - trade.initial_sl)
        if sl_distance == 0:
            trade.r_multiple = 0
            trade.total_pnl_pct = 0
            return

        if trade.direction == Signal.LONG:
            price_move = exit_price - trade.entry_price
        else:
            price_move = trade.entry_price - exit_price

        trade.r_multiple = price_move / sl_distance
        trade.total_pnl_pct = self.cfg.RISK_PER_TRADE * trade.r_multiple
        trade.pnl_pips = self._to_pips(price_move, trade.pair)

    def _partial_close(self, trade: Trade, date: pd.Timestamp):
        """Close 50% at TP, move SL to break-even"""
        sl_distance = abs(trade.entry_price - trade.initial_sl)
        if sl_distance == 0:
            return

        if trade.direction == Signal.LONG:
            price_move = trade.tp_price - trade.entry_price
        else:
            price_move = trade.entry_price - trade.tp_price

        r_at_tp = price_move / sl_distance
        # 50% of position closed at TP R-multiple
        trade.partial_pnl_pct = self.cfg.RISK_PER_TRADE * r_at_tp * self.cfg.PARTIAL_CLOSE_PCT

        # Move SL to break-even
        trade.current_sl = trade.entry_price
        trade.state = TradeState.PARTIAL

    def _close_remaining(self, trade: Trade, date: pd.Timestamp,
                         exit_price: float):
        """Close remaining 50% of a partial position"""
        trade.exit_date = date
        trade.exit_price = exit_price
        trade.exit_reason = "trailing_stop" if exit_price == trade.current_sl else "exit_signal"
        trade.state = TradeState.CLOSED

        sl_distance = abs(trade.entry_price - trade.initial_sl)
        if sl_distance == 0:
            trade.total_pnl_pct = trade.partial_pnl_pct
            return

        if trade.direction == Signal.LONG:
            remaining_move = exit_price - trade.entry_price
        else:
            remaining_move = trade.entry_price - exit_price

        remaining_r = remaining_move / sl_distance
        remaining_pnl = self.cfg.RISK_PER_TRADE * remaining_r * (1 - self.cfg.PARTIAL_CLOSE_PCT)

        trade.total_pnl_pct = trade.partial_pnl_pct + remaining_pnl
        trade.r_multiple = trade.total_pnl_pct / self.cfg.RISK_PER_TRADE if self.cfg.RISK_PER_TRADE > 0 else 0
        trade.pnl_pips = self._to_pips(
            (exit_price - trade.entry_price) if trade.direction == Signal.LONG
            else (trade.entry_price - exit_price),
            trade.pair
        )

    def _finalize_trade(self, trade: Trade):
        """Calculate PnL for end-of-data close"""
        sl_distance = abs(trade.entry_price - trade.initial_sl)
        if sl_distance == 0:
            return

        if trade.direction == Signal.LONG:
            price_move = trade.exit_price - trade.entry_price
        else:
            price_move = trade.entry_price - trade.exit_price

        if trade.state == TradeState.CLOSED and trade.partial_pnl_pct > 0:
            # Was partial - close remaining
            remaining_r = price_move / sl_distance
            remaining_pnl = self.cfg.RISK_PER_TRADE * remaining_r * (1 - self.cfg.PARTIAL_CLOSE_PCT)
            trade.total_pnl_pct = trade.partial_pnl_pct + remaining_pnl
        else:
            trade.r_multiple = price_move / sl_distance
            trade.total_pnl_pct = self.cfg.RISK_PER_TRADE * trade.r_multiple

        trade.pnl_pips = self._to_pips(price_move, trade.pair)

    # =========================================================================
    # CORRELATION & RISK
    # =========================================================================

    def _get_risk(self, pair: str, open_trades: Dict[str, Trade]) -> float:
        """
        Get risk for this trade considering correlated pairs.
        If any open trade shares a currency -> reduce to 1%
        """
        for open_pair in open_trades:
            if self.cfg.are_correlated(pair, open_pair):
                return self.cfg.RISK_CORRELATED
        return self.cfg.RISK_PER_TRADE

    def _apply_pnl(self, trade: Trade, capital: float) -> float:
        """Apply trade PnL to capital"""
        return capital * (1 + trade.total_pnl_pct)

    # =========================================================================
    # UTILITY
    # =========================================================================

    @staticmethod
    def _to_pips(price_move: float, pair: str) -> float:
        """Convert price movement to pips"""
        if 'JPY' in pair:
            return price_move * 100
        return price_move * 10000

    # =========================================================================
    # METRICS
    # =========================================================================

    def _calculate_metrics(self, final_capital: float) -> Dict:
        """Calculate all required NNFX metrics"""
        if not self.trades:
            return {"error": "No trades"}

        # Build trades DataFrame
        trades_data = []
        for t in self.trades:
            trades_data.append({
                'pair': t.pair,
                'direction': t.direction.name,
                'entry_date': t.entry_date,
                'exit_date': t.exit_date,
                'entry_price': t.entry_price,
                'exit_price': t.exit_price,
                'initial_sl': t.initial_sl,
                'tp_price': t.tp_price,
                'atr_at_entry': t.atr_at_entry,
                'exit_reason': t.exit_reason,
                'r_multiple': t.r_multiple,
                'pnl_pct': t.total_pnl_pct,
                'pnl_pips': t.pnl_pips,
                'holding_days': t.holding_days,
                'partial_pnl_pct': t.partial_pnl_pct,
            })

        trades_df = pd.DataFrame(trades_data)
        trades_df['entry_date'] = pd.to_datetime(trades_df['entry_date'])
        trades_df['exit_date'] = pd.to_datetime(trades_df['exit_date'])

        # Equity curve
        equity_df = pd.DataFrame(self.equity_curve, columns=['date', 'equity'])
        equity_df.set_index('date', inplace=True)

        # Basic stats
        total_trades = len(trades_df)
        winners = trades_df[trades_df['pnl_pct'] > 0]
        losers = trades_df[trades_df['pnl_pct'] < 0]
        win_rate = len(winners) / total_trades if total_trades > 0 else 0

        # Gross Profit / Loss (in pips)
        gross_profit_pips = winners['pnl_pips'].sum() if len(winners) > 0 else 0
        gross_loss_pips = abs(losers['pnl_pips'].sum()) if len(losers) > 0 else 0
        net_profit_pips = gross_profit_pips - gross_loss_pips

        # Profit Factor
        gross_profit_pct = winners['pnl_pct'].sum() if len(winners) > 0 else 0
        gross_loss_pct = abs(losers['pnl_pct'].sum()) if len(losers) > 0 else 0.0001
        profit_factor = gross_profit_pct / gross_loss_pct

        # CAGR
        total_return = (final_capital / self.cfg.INITIAL_CAPITAL - 1)
        if len(equity_df) > 1:
            years = (equity_df.index[-1] - equity_df.index[0]).days / 365.25
            if years > 0 and final_capital > 0:
                cagr = (final_capital / self.cfg.INITIAL_CAPITAL) ** (1 / years) - 1
            else:
                cagr = 0
        else:
            cagr = 0
            years = 0

        # Max Drawdown
        peak = equity_df['equity'].expanding().max()
        drawdown = (equity_df['equity'] - peak) / peak
        max_drawdown = drawdown.min()

        # Trades per year
        trades_per_year = total_trades / years if years > 0 else 0

        # TOJO Score: Trades x WinRate
        tojo_score = total_trades * win_rate

        # By pair
        pair_stats = {}
        for pair in trades_df['pair'].unique():
            pt = trades_df[trades_df['pair'] == pair]
            pw = pt[pt['pnl_pct'] > 0]
            pl = pt[pt['pnl_pct'] < 0]
            gp = pw['pnl_pips'].sum() if len(pw) > 0 else 0
            gl = abs(pl['pnl_pips'].sum()) if len(pl) > 0 else 0.0001
            pair_stats[pair] = {
                'trades': len(pt),
                'wins': len(pw),
                'losses': len(pl),
                'win_rate': len(pw) / len(pt) * 100 if len(pt) > 0 else 0,
                'gross_profit_pips': round(gp, 1),
                'gross_loss_pips': round(gl, 1),
                'net_pips': round(gp - gl, 1),
                'profit_factor': round(gp / gl, 2) if gl > 0 else float('inf'),
                'pnl_pct': round(pt['pnl_pct'].sum() * 100, 2),
            }

        # By exit reason
        exit_stats = {}
        for reason in trades_df['exit_reason'].unique():
            rt = trades_df[trades_df['exit_reason'] == reason]
            exit_stats[reason] = {
                'count': len(rt),
                'pct': round(len(rt) / total_trades * 100, 1),
                'avg_pnl_pct': round(rt['pnl_pct'].mean() * 100, 3),
            }

        # Yearly
        trades_df['year'] = trades_df['entry_date'].dt.year
        yearly = {}
        for year in sorted(trades_df['year'].unique()):
            yt = trades_df[trades_df['year'] == year]
            yw = yt[yt['pnl_pct'] > 0]
            yearly[int(year)] = {
                'trades': len(yt),
                'wins': len(yw),
                'win_rate': round(len(yw) / len(yt) * 100, 1) if len(yt) > 0 else 0,
                'pnl_pct': round(yt['pnl_pct'].sum() * 100, 2),
            }

        return {
            'summary': {
                'total_trades': total_trades,
                'winning_trades': len(winners),
                'losing_trades': len(losers),
                'win_rate_pct': round(win_rate * 100, 2),
                'gross_profit_pips': round(gross_profit_pips, 1),
                'gross_loss_pips': round(gross_loss_pips, 1),
                'net_profit_pips': round(net_profit_pips, 1),
                'profit_factor': round(profit_factor, 3),
                'cagr_pct': round(cagr * 100, 2),
                'max_drawdown_pct': round(max_drawdown * 100, 2),
                'total_return_pct': round(total_return * 100, 2),
                'trades_per_year': round(trades_per_year, 1),
                'tojo_score': round(tojo_score, 1),
                'initial_capital': self.cfg.INITIAL_CAPITAL,
                'final_capital': round(final_capital, 2),
                'years': round(years, 1),
            },
            'by_pair': pair_stats,
            'by_exit_reason': exit_stats,
            'yearly': yearly,
            'trades_df': trades_df,
            'equity_df': equity_df,
        }
