"""
NNFX STRATEGIE V2: ALMA + FISHER(18) + WAE
=============================================
Baseline:  ALMA (Period 50)
C1:        Fisher Transform (Period 18)
Volume:    WAE (Sensitivity 150, Fast 20, Slow 40, Channel 20)

Entry Long:  Preis > ALMA + Fisher bullischer Crossover + WAE GRUEN ueber Dead Zone
Entry Short: Preis < ALMA + Fisher baerischer Crossover + WAE ROT ueber Dead Zone

Exit (refiniert):
  - Fisher kreuzt Nulllinie in Gegenrichtung
  - ODER WAE Explosion faellt unter Dead Zone (Momentum-Verlust)
  - ODER Stop Loss / Trailing Stop

SL: 1.5 ATR | TP: 1.0 ATR (50% Partial Close) | Trailing: 1.5 ATR
Breakeven erst bei 1 ATR im Gewinn

IS/OOS Validierung: 2010-2018 / 2019-2025
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from dataclasses import dataclass
from enum import Enum
from datetime import datetime
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from data.loader import load_all_pairs, filter_date_range
from indicators.base import Signal, calculate_atr
from indicators.baselines import BASELINES
from indicators.confirmations import CONFIRMATIONS
from indicators.volume import VOLUME_INDICATORS
import config


# ============================================================================
# STRATEGIE PARAMETER
# ============================================================================
STRATEGY_CONFIG = {
    'baseline': {'name': 'ALMA', 'period': 50},
    'c1': {'name': 'Fisher Transform', 'period': 18},
    'volume': {'name': 'WAE', 'sensitivity': 150, 'fast': 20, 'slow': 40, 'channel': 20},
    'exit': 'Fisher Zero-Cross + Trailing Stop',

    'risk_per_trade': 0.015,
    'sl_atr': 1.5,
    'tp_atr': 1.0,           # Partial TP + Breakeven bei 1 ATR
    'trailing_sl_atr': 1.5,
    'partial_close_pct': 0.5,
}

IS_START = '2010-01-01'
IS_END = '2018-12-31'
OOS_START = '2019-01-01'
OOS_END = '2025-12-31'


# ============================================================================
# TRADE
# ============================================================================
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


# ============================================================================
# TRADE CLOSE HELPERS
# ============================================================================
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


# ============================================================================
# BACKTEST ENGINE
# ============================================================================
def run_backtest(pairs_data: Dict[str, pd.DataFrame]) -> tuple:
    """Run Fisher V2 strategy backtest."""

    cfg = STRATEGY_CONFIG
    initial_capital = config.INITIAL_CAPITAL

    # Initialize indicators
    baseline = BASELINES['alma'](period=cfg['baseline']['period'])
    fisher = CONFIRMATIONS['fisher'](period=cfg['c1']['period'])
    volume = VOLUME_INDICATORS['wae'](
        fast=cfg['volume']['fast'],
        slow=cfg['volume']['slow'],
        bb_period=cfg['volume']['channel'],
        sensitivity=cfg['volume']['sensitivity']
    )

    # Prepare data
    prepared_data = {}
    for pair, df in pairs_data.items():
        df = df.copy()
        df['atr'] = calculate_atr(df, config.ATR_PERIOD)
        df = baseline.calculate(df)
        df = fisher.calculate(df)
        df = volume.calculate(df)
        prepared_data[pair] = df

    trades: List[Trade] = []
    equity_curve = []
    capital = initial_capital

    all_dates = sorted(set().union(*[set(df.index.tolist()) for df in prepared_data.values()]))
    open_trades: Dict[str, Trade] = {}

    for date in all_dates:
        # ================================================================
        # PROCESS OPEN TRADES
        # ================================================================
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

            # ==============================================
            # EXIT CHECK 1: Fisher Zero-Line Cross
            # ==============================================
            fisher_now = df['fisher'].iloc[idx]
            fisher_prev = df['fisher'].iloc[idx - 1] if idx > 0 else 0

            if not pd.isna(fisher_now) and not pd.isna(fisher_prev):
                if trade.direction == Signal.LONG and fisher_prev >= 0 and fisher_now < 0:
                    # Fisher crossed below zero -> exit LONG
                    if trade.state == TradeState.OPEN:
                        _close_trade(trade, date, close, "fisher_zero_cross", cfg['risk_per_trade'])
                    else:
                        _close_remaining(trade, date, close, "fisher_zero_cross",
                                         cfg['risk_per_trade'], cfg['partial_close_pct'])
                    capital += capital * trade.total_pnl_percent
                    trades.append(trade)
                    del open_trades[pair]
                    continue

                if trade.direction == Signal.SHORT and fisher_prev <= 0 and fisher_now > 0:
                    # Fisher crossed above zero -> exit SHORT
                    if trade.state == TradeState.OPEN:
                        _close_trade(trade, date, close, "fisher_zero_cross", cfg['risk_per_trade'])
                    else:
                        _close_remaining(trade, date, close, "fisher_zero_cross",
                                         cfg['risk_per_trade'], cfg['partial_close_pct'])
                    capital += capital * trade.total_pnl_percent
                    trades.append(trade)
                    del open_trades[pair]
                    continue

            # ==============================================
            # SL / TP / TRAILING
            # ==============================================
            if trade.state == TradeState.OPEN:
                if trade.direction == Signal.LONG:
                    # Stop Loss
                    if low <= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, "stop_loss", cfg['risk_per_trade'])
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue

                    # TP at 1.0 ATR -> Partial Close 50% + Breakeven
                    tp_level = trade.entry_price + (trade.atr_at_entry * cfg['tp_atr'])
                    if high >= tp_level:
                        sl_dist = abs(trade.entry_price - trade.initial_sl)
                        profit_dist = tp_level - trade.entry_price
                        r_mult = profit_dist / sl_dist if sl_dist > 0 else 0
                        trade.partial_pnl_percent = (cfg['risk_per_trade'] * r_mult) * cfg['partial_close_pct']
                        trade.current_sl = trade.entry_price  # Breakeven
                        trade.state = TradeState.PARTIAL

                        # Start trailing from current close
                        new_trailing = close - (current_atr * cfg['trailing_sl_atr'])
                        if new_trailing > trade.current_sl:
                            trade.current_sl = new_trailing

                else:  # SHORT
                    # Stop Loss
                    if high >= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, "stop_loss", cfg['risk_per_trade'])
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue

                    # TP at 1.0 ATR
                    tp_level = trade.entry_price - (trade.atr_at_entry * cfg['tp_atr'])
                    if low <= tp_level:
                        sl_dist = abs(trade.entry_price - trade.initial_sl)
                        profit_dist = trade.entry_price - tp_level
                        r_mult = profit_dist / sl_dist if sl_dist > 0 else 0
                        trade.partial_pnl_percent = (cfg['risk_per_trade'] * r_mult) * cfg['partial_close_pct']
                        trade.current_sl = trade.entry_price  # Breakeven
                        trade.state = TradeState.PARTIAL

                        new_trailing = close + (current_atr * cfg['trailing_sl_atr'])
                        if new_trailing < trade.current_sl:
                            trade.current_sl = new_trailing

            elif trade.state == TradeState.PARTIAL:
                if trade.direction == Signal.LONG:
                    # Trailing SL hit
                    if low <= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, "trailing_stop",
                                         cfg['risk_per_trade'], cfg['partial_close_pct'])
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue

                    # Update trailing (only moves up)
                    new_trailing = close - (current_atr * cfg['trailing_sl_atr'])
                    if new_trailing > trade.current_sl:
                        trade.current_sl = new_trailing

                else:  # SHORT
                    if high >= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, "trailing_stop",
                                         cfg['risk_per_trade'], cfg['partial_close_pct'])
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue

                    new_trailing = close + (current_atr * cfg['trailing_sl_atr'])
                    if new_trailing < trade.current_sl:
                        trade.current_sl = new_trailing

        # ================================================================
        # CHECK FOR NEW ENTRY SIGNALS
        # ================================================================
        for pair, df in prepared_data.items():
            if pair in open_trades:
                continue
            if date not in df.index:
                continue

            idx = df.index.get_loc(date)
            if idx < 50:
                continue

            close_price = df['close'].iloc[idx]
            atr = df['atr'].iloc[idx]
            if pd.isna(atr) or atr <= 0:
                continue

            # 1. Trend Filter: Price position relative to ALMA
            trend = baseline.get_trend(df, idx)
            if trend == Signal.NEUTRAL:
                continue

            # 2. Fisher Transform Crossover Signal
            fisher_signal = fisher.get_signal(df, idx)
            if fisher_signal == Signal.NEUTRAL:
                continue

            # 3. Alignment: Trend + Fisher must agree
            if fisher_signal != trend:
                continue

            # 4. WAE Volume Confirmation
            #    - Must have volume (explosion > dead zone)
            #    - WAE trend direction must match trade direction
            if not volume.has_volume(df, idx):
                continue

            wae_trend = df['wae_trend'].iloc[idx]
            if pd.isna(wae_trend):
                continue

            # LONG: WAE must be GREEN (trend = 1)
            # SHORT: WAE must be RED (trend = -1)
            if trend == Signal.LONG and wae_trend != 1:
                continue
            if trend == Signal.SHORT and wae_trend != -1:
                continue

            # Open trade
            if trend == Signal.LONG:
                sl = close_price - (atr * cfg['sl_atr'])
            else:
                sl = close_price + (atr * cfg['sl_atr'])

            open_trades[pair] = Trade(
                pair=pair,
                entry_date=date,
                entry_price=close_price,
                direction=trend,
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
            _close_remaining(trade, final_date, final_price, "end_of_data",
                             cfg['risk_per_trade'], cfg['partial_close_pct'])
        capital += capital * trade.total_pnl_percent
        trades.append(trade)

    return trades, equity_curve, capital


# ============================================================================
# METRICS CALCULATION
# ============================================================================
def calculate_metrics(trades, equity_curve, final_capital):
    """Berechne alle Metriken fuer einen Zeitraum."""

    initial_capital = config.INITIAL_CAPITAL

    trades_df = pd.DataFrame([{
        'pair': t.pair,
        'direction': t.direction.name,
        'entry_date': t.entry_date,
        'exit_date': t.exit_date,
        'exit_reason': t.exit_reason,
        'pnl': t.total_pnl_percent * 100,
        'r': t.r_multiple,
        'holding_days': t.holding_days
    } for t in trades])

    equity_df = pd.DataFrame(equity_curve)

    total_trades = len(trades_df)
    if total_trades == 0:
        return {
            'total_return': 0, 'cagr': 0, 'max_drawdown': 0,
            'profit_factor': 0, 'win_rate': 0, 'total_trades': 0,
            'avg_r': 0, 'avg_win': 0, 'avg_loss': 0, 'expectancy': 0,
            'rrr': 0, 'equity_df': equity_df, 'trades_df': trades_df,
            'final_capital': initial_capital, 'years': 0,
        }

    wins = len(trades_df[trades_df['pnl'] > 0])
    losses = len(trades_df[trades_df['pnl'] < 0])
    win_rate = wins / total_trades * 100
    loss_rate = 100 - win_rate

    total_return = (final_capital - initial_capital) / initial_capital * 100

    years = (equity_df['date'].iloc[-1] - equity_df['date'].iloc[0]).days / 365.25
    cagr = ((final_capital / initial_capital) ** (1 / years) - 1) * 100 if years > 0 else 0

    equity_df['peak'] = equity_df['equity'].cummax()
    equity_df['dd'] = (equity_df['equity'] - equity_df['peak']) / equity_df['peak'] * 100
    max_dd = equity_df['dd'].min()

    gross_profit = trades_df[trades_df['pnl'] > 0]['pnl'].sum()
    gross_loss = abs(trades_df[trades_df['pnl'] < 0]['pnl'].sum())
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')

    avg_r = trades_df['r'].mean()
    avg_win = trades_df[trades_df['pnl'] > 0]['pnl'].mean() if wins > 0 else 0
    avg_loss = trades_df[trades_df['pnl'] < 0]['pnl'].mean() if losses > 0 else 0
    rrr = abs(avg_win / avg_loss) if avg_loss != 0 else float('inf')
    expectancy = (win_rate / 100) * avg_win + (loss_rate / 100) * avg_loss

    return {
        'total_return': total_return,
        'cagr': cagr,
        'max_drawdown': max_dd,
        'profit_factor': profit_factor,
        'win_rate': win_rate,
        'total_trades': total_trades,
        'avg_r': avg_r,
        'avg_win': avg_win,
        'avg_loss': avg_loss,
        'rrr': rrr,
        'expectancy': expectancy,
        'equity_df': equity_df,
        'trades_df': trades_df,
        'final_capital': final_capital,
        'years': years,
    }


# ============================================================================
# PRINT FUNCTIONS
# ============================================================================
def print_period_stats(metrics, period_name, start, end):
    """Print detailed stats for one period."""

    cfg = STRATEGY_CONFIG
    m = metrics
    trades_df = m['trades_df']
    total_trades = m['total_trades']

    if total_trades == 0:
        print(f"\n  {period_name}: KEINE TRADES")
        return

    wins = len(trades_df[trades_df['pnl'] > 0])
    losses = len(trades_df[trades_df['pnl'] < 0])

    long_trades = trades_df[trades_df['direction'] == 'LONG']
    short_trades = trades_df[trades_df['direction'] == 'SHORT']
    long_wins = len(long_trades[long_trades['pnl'] > 0]) if len(long_trades) > 0 else 0
    short_wins = len(short_trades[short_trades['pnl'] > 0]) if len(short_trades) > 0 else 0

    print(f"\n{'=' * 80}")
    print(f"  {period_name} ({start} bis {end})")
    print(f"{'=' * 80}")

    print(f"\n  PERFORMANCE:")
    print(f"    Startkapital:         ${config.INITIAL_CAPITAL:,.0f}")
    print(f"    Endkapital:           ${m['final_capital']:,.0f}")
    print(f"    Total Return:         {m['total_return']:,.1f}%")
    print(f"    CAGR:                 {m['cagr']:.1f}%")
    print(f"    Max Drawdown:         {m['max_drawdown']:.1f}%")
    print(f"    Profit Factor:        {m['profit_factor']:.2f}")

    print(f"\n  TRADES:")
    print(f"    Total Trades:         {total_trades}")
    print(f"    Gewinner:             {wins} ({m['win_rate']:.1f}%)")
    print(f"    Verlierer:            {losses}")
    if len(long_trades) > 0:
        print(f"    Long Trades:          {len(long_trades)} ({long_wins / len(long_trades) * 100:.1f}% Win)")
    if len(short_trades) > 0:
        print(f"    Short Trades:         {len(short_trades)} ({short_wins / len(short_trades) * 100:.1f}% Win)")
    print(f"    Avg Holding Days:     {trades_df['holding_days'].mean():.1f}")

    print(f"\n  WIN RATE vs RISK-REWARD-RATIO:")
    print(f"    Win Rate:             {m['win_rate']:.1f}%")
    print(f"    Avg Gewinntrade:      {m['avg_win']:.2f}%")
    print(f"    Avg Verlusttrade:     {m['avg_loss']:.2f}%")
    print(f"    Risk-Reward-Ratio:    {m['rrr']:.2f}")
    print(f"    Avg R-Multiple:       {m['avg_r']:.4f}")
    print(f"    Expectancy/Trade:     {m['expectancy']:.4f}%")

    # Exit reasons
    print(f"\n  EXIT GRUENDE:")
    exit_counts = trades_df['exit_reason'].value_counts()
    for reason, count in exit_counts.items():
        pct = count / total_trades * 100
        avg_pnl = trades_df[trades_df['exit_reason'] == reason]['pnl'].mean()
        print(f"    {reason:<22} {count:>5} ({pct:>5.1f}%)  Avg PnL: {avg_pnl:>+.2f}%")

    # Yearly stats
    trades_df_copy = trades_df.copy()
    trades_df_copy['year'] = pd.to_datetime(trades_df_copy['exit_date']).dt.year
    print(f"\n  JAEHRLICHE PERFORMANCE:")
    print(f"    {'Jahr':<6} {'Trades':>7} {'Wins':>6} {'Win%':>7} {'PnL%':>10} {'Avg R':>8}")
    print(f"    {'-' * 6} {'-' * 7} {'-' * 6} {'-' * 7} {'-' * 10} {'-' * 8}")

    for year in sorted(trades_df_copy['year'].unique()):
        yt = trades_df_copy[trades_df_copy['year'] == year]
        yw = len(yt[yt['pnl'] > 0])
        ywr = yw / len(yt) * 100 if len(yt) > 0 else 0
        ypnl = yt['pnl'].sum()
        yar = yt['r'].mean()
        print(f"    {year:<6} {len(yt):>7} {yw:>6} {ywr:>6.1f}% {ypnl:>9.1f}% {yar:>+7.3f}")

    # Pair stats
    pair_stats = trades_df.groupby('pair').agg({
        'pnl': ['count', 'sum', 'mean'],
        'r': 'mean'
    }).round(2)
    pair_stats.columns = ['trades', 'total_pnl', 'avg_pnl', 'avg_r']
    pair_stats = pair_stats.sort_values('total_pnl', ascending=False)

    print(f"\n  TOP 5 PAARE:")
    for pair in pair_stats.head(5).index:
        row = pair_stats.loc[pair]
        print(f"    {pair:<10} {int(row['trades']):>4} Trades, {row['total_pnl']:>+8.1f}% Total, {row['avg_r']:>+6.3f} Avg R")

    print(f"\n  BOTTOM 5 PAARE:")
    for pair in pair_stats.tail(5).index:
        row = pair_stats.loc[pair]
        print(f"    {pair:<10} {int(row['trades']):>4} Trades, {row['total_pnl']:>+8.1f}% Total, {row['avg_r']:>+6.3f} Avg R")


def print_comparison_table(is_m, oos_m):
    """Drucke IS vs OOS Vergleich."""

    print("\n" + "=" * 80)
    print("  VERGLEICH: IN-SAMPLE vs OUT-OF-SAMPLE")
    print("=" * 80)

    rows = [
        ('Total Return',       'total_return',   '%',  '.1f'),
        ('CAGR',               'cagr',           '%',  '.1f'),
        ('Max Drawdown',       'max_drawdown',   '%',  '.1f'),
        ('Profit Factor',      'profit_factor',  '',   '.2f'),
        ('Win Rate',           'win_rate',       '%',  '.1f'),
        ('Anzahl Trades',      'total_trades',   '',   'd'),
        ('Avg R-Multiple',     'avg_r',          '',   '.4f'),
        ('Risk-Reward-Ratio',  'rrr',            '',   '.2f'),
        ('Avg Gewinntrade',    'avg_win',        '%',  '.2f'),
        ('Avg Verlusttrade',   'avg_loss',       '%',  '.2f'),
        ('Expectancy/Trade',   'expectancy',     '%',  '.4f'),
    ]

    header = f"  {'Metrik':<22} {'In-Sample':>15} {'Out-of-Sample':>15} {'OOS/IS Ratio':>14}"
    print(f"\n{header}")
    print(f"  {'-' * 22} {'-' * 15} {'-' * 15} {'-' * 14}")

    for label, key, suffix, fmt in rows:
        is_val = is_m[key]
        oos_val = oos_m[key]

        if key == 'max_drawdown':
            ratio = abs(oos_val) / abs(is_val) if abs(is_val) > 0 else 0
        elif key == 'total_trades':
            ratio = oos_val / is_val if is_val > 0 else 0
            is_str = f"{is_val:>10d}{suffix}"
            oos_str = f"{oos_val:>10d}{suffix}"
            ratio_str = f"{ratio:>10.2f}x"
            print(f"  {label:<22} {is_str:>15} {oos_str:>15} {ratio_str:>14}")
            continue
        else:
            ratio = oos_val / is_val if is_val != 0 and not np.isinf(is_val) else 0

        is_str = f"{is_val:>10{fmt}}{suffix}"
        oos_str = f"{oos_val:>10{fmt}}{suffix}"
        ratio_str = f"{ratio:>10.2f}x"
        print(f"  {label:<22} {is_str:>15} {oos_str:>15} {ratio_str:>14}")


def print_strategy_fazit(is_m, oos_m):
    """Drucke Strategie-Zusammenfassung und Stabilitaets-Fazit."""

    cfg = STRATEGY_CONFIG

    print("\n" + "=" * 80)
    print("  STRATEGIE ZUSAMMENFASSUNG")
    print("=" * 80)

    print(f"""
  INDIKATOREN:
    Baseline:       {cfg['baseline']['name']} (Period {cfg['baseline']['period']})
    C1:             {cfg['c1']['name']} (Period {cfg['c1']['period']})
    Volume:         {cfg['volume']['name']} (Sens: {cfg['volume']['sensitivity']}, Fast: {cfg['volume']['fast']}, Slow: {cfg['volume']['slow']}, Ch: {cfg['volume']['channel']})
    Exit:           {cfg['exit']}

  ENTRY LOGIK:
    LONG:  Preis > ALMA(50)
           + Fisher(18) bullischer Crossover (Fisher kreuzt ueber Trigger)
           + WAE GRUEN (Trend=Up) UND Explosion > Dead Zone
    SHORT: Preis < ALMA(50)
           + Fisher(18) baerischer Crossover (Fisher kreuzt unter Trigger)
           + WAE ROT (Trend=Down) UND Explosion > Dead Zone

  EXIT LOGIK:
    1. Fisher kreuzt Nulllinie in Gegenrichtung
       -> LONG: Fisher von positiv nach negativ = Exit
       -> SHORT: Fisher von negativ nach positiv = Exit
    2. Stop Loss: {cfg['sl_atr']} ATR
    3. Partial TP: {cfg['tp_atr']} ATR (50% schliessen, SL auf Breakeven)
    4. Trailing Stop: {cfg['trailing_sl_atr']} ATR (nur in Gewinnrichtung)

  RISK MANAGEMENT:
    Risiko pro Trade:     {cfg['risk_per_trade'] * 100:.1f}%
    Startkapital:         ${config.INITIAL_CAPITAL:,}
    Breakeven bei:        {cfg['tp_atr']} ATR im Gewinn""")

    # Stability assessment
    print("\n" + "=" * 80)
    print("  STABILITAETS-BEWERTUNG (OOS vs IS)")
    print("=" * 80)

    def safe_ratio(oos_val, is_val):
        if is_val == 0 or np.isinf(is_val):
            return 0
        return oos_val / is_val

    cagr_r = safe_ratio(oos_m['cagr'], is_m['cagr'])
    wr_r = safe_ratio(oos_m['win_rate'], is_m['win_rate'])
    pf_r = safe_ratio(oos_m['profit_factor'], is_m['profit_factor'])
    exp_r = safe_ratio(oos_m['expectancy'], is_m['expectancy'])

    def rate(ratio):
        if ratio >= 0.85:
            return "STABIL"
        elif ratio >= 0.65:
            return "AKZEPTABEL"
        else:
            return "INSTABIL"

    print(f"""
  Metrik-Vergleich:
    CAGR Ratio:           {cagr_r:.2f}x  -> {rate(cagr_r)}
    Win Rate Ratio:       {wr_r:.2f}x  -> {rate(wr_r)}
    Profit Factor Ratio:  {pf_r:.2f}x  -> {rate(pf_r)}
    Expectancy Ratio:     {exp_r:.2f}x  -> {rate(exp_r)}""")

    ratios = [r for r in [cagr_r, wr_r, pf_r, exp_r] if r > 0]
    avg_ratio = np.mean(ratios) if ratios else 0

    print(f"\n  Durchschnittliche Stabilitaet: {avg_ratio:.2f}x")

    if avg_ratio >= 0.85:
        fazit = ("STABIL - Die Strategie zeigt robuste Performance im Out-of-Sample Zeitraum.\n"
                 "    Die Ergebnisse legen nahe, dass die Strategie nicht overfitted ist.")
    elif avg_ratio >= 0.65:
        fazit = ("AKZEPTABEL - Die Strategie zeigt moderate Degradation im OOS Zeitraum.\n"
                 "    Die Kernlogik scheint auf realen Marktbedingungen zu funktionieren.")
    else:
        fazit = ("INSTABIL - Die Strategie zeigt signifikante Degradation im OOS Zeitraum.\n"
                 "    Dies deutet auf Overfitting hin.")

    print(f"\n  FAZIT: {fazit}")


def plot_equity_curves(is_m, oos_m):
    """Equity Curves plotten."""

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('ALMA + Fisher(18) + WAE: In-Sample vs Out-of-Sample',
                 fontsize=14, fontweight='bold')

    # In-Sample
    is_eq = is_m['equity_df']
    ax1.plot(is_eq['date'], is_eq['equity'], color='#2196F3', linewidth=1.0)
    ax1.fill_between(is_eq['date'], config.INITIAL_CAPITAL, is_eq['equity'],
                     alpha=0.1, color='#2196F3')
    ax1.axhline(y=config.INITIAL_CAPITAL, color='gray', linestyle='--', alpha=0.5)
    ax1.set_title(f"In-Sample ({IS_START} bis {IS_END})\n"
                  f"Return: {is_m['total_return']:.1f}% | CAGR: {is_m['cagr']:.1f}% | "
                  f"Max DD: {is_m['max_drawdown']:.1f}%", fontsize=10)
    ax1.set_xlabel('Datum')
    ax1.set_ylabel('Kapital ($)')
    ax1.grid(True, alpha=0.3)
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, p: f"${x:,.0f}"))
    ax1.tick_params(axis='x', rotation=45)

    # Out-of-Sample
    oos_eq = oos_m['equity_df']
    ax2.plot(oos_eq['date'], oos_eq['equity'], color='#FF9800', linewidth=1.0)
    ax2.fill_between(oos_eq['date'], config.INITIAL_CAPITAL, oos_eq['equity'],
                     alpha=0.1, color='#FF9800')
    ax2.axhline(y=config.INITIAL_CAPITAL, color='gray', linestyle='--', alpha=0.5)
    ax2.set_title(f"Out-of-Sample ({OOS_START} bis {OOS_END})\n"
                  f"Return: {oos_m['total_return']:.1f}% | CAGR: {oos_m['cagr']:.1f}% | "
                  f"Max DD: {oos_m['max_drawdown']:.1f}%", fontsize=10)
    ax2.set_xlabel('Datum')
    ax2.set_ylabel('Kapital ($)')
    ax2.grid(True, alpha=0.3)
    ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, p: f"${x:,.0f}"))
    ax2.tick_params(axis='x', rotation=45)

    plt.tight_layout()

    results_dir = Path('results')
    results_dir.mkdir(exist_ok=True)
    filepath = results_dir / 'fisher_v2_is_oos_equity.png'
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  Equity Curves gespeichert: {filepath}")


# ============================================================================
# MAIN
# ============================================================================
def main():
    cfg = STRATEGY_CONFIG

    print("\n" + "=" * 80)
    print("  NNFX BACKTEST V2: ALMA + FISHER(18) + WAE")
    print("  IS/OOS VALIDIERUNG")
    print("=" * 80)
    print(f"  In-Sample:      {IS_START} bis {IS_END} (9 Jahre)")
    print(f"  Out-of-Sample:  {OOS_START} bis {OOS_END} (7 Jahre)")
    print(f"  SL: {cfg['sl_atr']} ATR | TP: {cfg['tp_atr']} ATR | Trailing: {cfg['trailing_sl_atr']} ATR")
    print(f"  Exit: Fisher Zero-Cross + Trailing Stop")
    print("=" * 80)

    # [1/5] Load data
    print("\n[1/5] Lade Daten...")
    pairs_data = load_all_pairs('data')

    fx_pairs = {k: v for k, v in pairs_data.items()
                if k not in ['BTCUSD', 'ETHUSD', 'BRENTCMDUSD']}

    print(f"  {len(fx_pairs)} Paare geladen")

    # [2/5] Split data
    print("\n[2/5] Teile Daten in IS und OOS...")
    is_pairs = {}
    oos_pairs = {}
    for pair, df in fx_pairs.items():
        is_df = filter_date_range(df, IS_START, IS_END)
        oos_df = filter_date_range(df, OOS_START, OOS_END)
        if len(is_df) > 50:
            is_pairs[pair] = is_df
        if len(oos_df) > 50:
            oos_pairs[pair] = oos_df

    print(f"  IS:  {len(is_pairs)} Paare")
    print(f"  OOS: {len(oos_pairs)} Paare")
    print(f"  Paare: {', '.join(sorted(is_pairs.keys()))}")

    # [3/5] IS Backtest
    print("\n[3/5] Fuehre In-Sample Backtest durch...")
    is_trades, is_equity, is_capital = run_backtest(is_pairs)
    print(f"  {len(is_trades)} Trades, Endkapital: ${is_capital:,.0f}")

    # [4/5] OOS Backtest
    print("\n[4/5] Fuehre Out-of-Sample Backtest durch...")
    oos_trades, oos_equity, oos_capital = run_backtest(oos_pairs)
    print(f"  {len(oos_trades)} Trades, Endkapital: ${oos_capital:,.0f}")

    # [5/5] Calculate metrics
    print("\n[5/5] Berechne Metriken...")
    is_metrics = calculate_metrics(is_trades, is_equity, is_capital)
    oos_metrics = calculate_metrics(oos_trades, oos_equity, oos_capital)

    # Detailed stats for each period
    print_period_stats(is_metrics, "IN-SAMPLE", IS_START, IS_END)
    print_period_stats(oos_metrics, "OUT-OF-SAMPLE", OOS_START, OOS_END)

    # Comparison table
    print_comparison_table(is_metrics, oos_metrics)

    # Strategy summary + stability
    print_strategy_fazit(is_metrics, oos_metrics)

    # Equity curves
    plot_equity_curves(is_metrics, oos_metrics)

    # Save trades
    results_dir = Path('results')
    results_dir.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    is_metrics['trades_df'].to_csv(results_dir / f'fisher_v2_is_trades_{timestamp}.csv', index=False)
    oos_metrics['trades_df'].to_csv(results_dir / f'fisher_v2_oos_trades_{timestamp}.csv', index=False)
    print(f"  Trades gespeichert in results/")

    print("\n" + "=" * 80)
    print("  VALIDIERUNG ABGESCHLOSSEN")
    print("=" * 80)


if __name__ == "__main__":
    main()
