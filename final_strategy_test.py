"""
FINALE STRATEGIE TEST
=====================
Beste Konfiguration aus allen Phasen:
- Baseline: ALMA (Period 50)
- C1: Stochastic (K=14, D=3)
- C2: Keiner
- Volume: WAE (Waddah Attar Explosion)
- Exit: Keiner (nur Trailing)
- Trailing: Partial Close @2ATR + Trail @2.5ATR
- Risiko: 2% pro Trade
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

from data.loader import load_all_pairs, filter_date_range
from indicators.base import Signal, calculate_atr
from indicators.baselines import BASELINES
from indicators.confirmations import CONFIRMATIONS
from indicators.volume import VOLUME_INDICATORS
import config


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


def run_final_backtest(pairs_data: Dict[str, pd.DataFrame]) -> tuple:
    """
    Finale Strategie Backtest
    Returns: (trades_list, equity_curve, stats)
    """

    # Strategie Parameter
    sl_atr_mult = 1.5
    partial_trigger_atr = 2.0
    trailing_atr_mult = 2.5
    partial_close_pct = 0.5
    risk_per_trade = config.RISK_PER_TRADE
    initial_capital = config.INITIAL_CAPITAL

    # Indikatoren
    baseline = BASELINES['alma'](period=50)
    c1 = CONFIRMATIONS['stochastic'](k_period=14, d_period=3)
    volume = VOLUME_INDICATORS['wae']()

    trades: List[Trade] = []
    equity_curve = []
    capital = initial_capital

    # Daten vorbereiten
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
        # State Transition: PARTIAL_TODAY -> PARTIAL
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
            current_atr = df['atr'].iloc[idx] if not pd.isna(df['atr'].iloc[idx]) else trade.atr_at_entry

            if trade.state == TradeState.OPEN:
                if trade.direction == Signal.LONG:
                    # SL Check
                    if low <= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, "stop_loss", risk_per_trade)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue

                    # Partial Close Check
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

        # 2. Neue Entries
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
                atr_at_entry=atr
            )

        equity_curve.append({'date': date, 'equity': capital})

    # Offene Trades schliessen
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

    return trades, equity_curve, capital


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
    """Erstelle DataFrame mit allen Trades"""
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
            'atr_at_entry': round(t.atr_at_entry, 5)
        })
    return pd.DataFrame(data)


def calculate_stats(trades_df: pd.DataFrame, equity_curve: list, initial_capital: float) -> dict:
    """Berechne detaillierte Statistiken"""

    total_trades = len(trades_df)
    winning_trades = len(trades_df[trades_df['pnl_percent'] > 0])
    losing_trades = len(trades_df[trades_df['pnl_percent'] < 0])
    breakeven_trades = len(trades_df[trades_df['pnl_percent'] == 0])

    win_rate = winning_trades / total_trades * 100 if total_trades > 0 else 0

    # PnL Stats
    total_pnl = trades_df['pnl_percent'].sum()
    avg_pnl = trades_df['pnl_percent'].mean()
    avg_win = trades_df[trades_df['pnl_percent'] > 0]['pnl_percent'].mean() if winning_trades > 0 else 0
    avg_loss = trades_df[trades_df['pnl_percent'] < 0]['pnl_percent'].mean() if losing_trades > 0 else 0

    # R-Multiple Stats
    avg_r = trades_df['r_multiple'].mean()
    max_r = trades_df['r_multiple'].max()
    min_r = trades_df['r_multiple'].min()

    # Profit Factor
    gross_profit = trades_df[trades_df['pnl_percent'] > 0]['pnl_percent'].sum()
    gross_loss = abs(trades_df[trades_df['pnl_percent'] < 0]['pnl_percent'].sum())
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')

    # Equity Curve
    equity_df = pd.DataFrame(equity_curve)
    final_equity = equity_df['equity'].iloc[-1]
    total_return = (final_equity - initial_capital) / initial_capital * 100

    # Max Drawdown
    equity_df['peak'] = equity_df['equity'].cummax()
    equity_df['drawdown'] = (equity_df['equity'] - equity_df['peak']) / equity_df['peak'] * 100
    max_drawdown = equity_df['drawdown'].min()

    # CAGR
    years = (equity_df['date'].iloc[-1] - equity_df['date'].iloc[0]).days / 365.25
    cagr = ((final_equity / initial_capital) ** (1 / years) - 1) * 100 if years > 0 else 0

    # Holding Days
    avg_holding = trades_df['holding_days'].mean()
    max_holding = trades_df['holding_days'].max()

    # Long/Short Stats
    long_trades = trades_df[trades_df['direction'] == 'LONG']
    short_trades = trades_df[trades_df['direction'] == 'SHORT']

    return {
        'total_trades': total_trades,
        'winning_trades': winning_trades,
        'losing_trades': losing_trades,
        'breakeven_trades': breakeven_trades,
        'win_rate': win_rate,
        'total_pnl_pct': total_pnl,
        'avg_pnl_pct': avg_pnl,
        'avg_win_pct': avg_win,
        'avg_loss_pct': avg_loss,
        'avg_r_multiple': avg_r,
        'max_r_multiple': max_r,
        'min_r_multiple': min_r,
        'profit_factor': profit_factor,
        'total_return_pct': total_return,
        'max_drawdown_pct': max_drawdown,
        'cagr_pct': cagr,
        'avg_holding_days': avg_holding,
        'max_holding_days': max_holding,
        'final_equity': final_equity,
        'long_trades': len(long_trades),
        'short_trades': len(short_trades),
        'long_win_rate': len(long_trades[long_trades['pnl_percent'] > 0]) / len(long_trades) * 100 if len(long_trades) > 0 else 0,
        'short_win_rate': len(short_trades[short_trades['pnl_percent'] > 0]) / len(short_trades) * 100 if len(short_trades) > 0 else 0,
    }


def calculate_yearly_stats(trades_df: pd.DataFrame) -> pd.DataFrame:
    """Jahresweise Statistiken"""
    trades_df['year'] = pd.to_datetime(trades_df['exit_date']).dt.year

    yearly = []
    for year in sorted(trades_df['year'].unique()):
        year_trades = trades_df[trades_df['year'] == year]
        winning = len(year_trades[year_trades['pnl_percent'] > 0])
        total = len(year_trades)

        yearly.append({
            'Jahr': int(year),
            'Trades': total,
            'Gewinner': winning,
            'Win%': round(winning / total * 100, 1) if total > 0 else 0,
            'PnL%': round(year_trades['pnl_percent'].sum(), 1),
            'Avg R': round(year_trades['r_multiple'].mean(), 2),
            'Best R': round(year_trades['r_multiple'].max(), 2),
            'Worst R': round(year_trades['r_multiple'].min(), 2),
        })

    return pd.DataFrame(yearly)


def calculate_pair_stats(trades_df: pd.DataFrame) -> pd.DataFrame:
    """Pair-weise Statistiken"""
    pair_stats = []

    for pair in sorted(trades_df['pair'].unique()):
        pair_trades = trades_df[trades_df['pair'] == pair]
        winning = len(pair_trades[pair_trades['pnl_percent'] > 0])
        total = len(pair_trades)

        pair_stats.append({
            'Pair': pair,
            'Trades': total,
            'Win%': round(winning / total * 100, 1) if total > 0 else 0,
            'PnL%': round(pair_trades['pnl_percent'].sum(), 1),
            'Avg R': round(pair_trades['r_multiple'].mean(), 2),
            'Trades/Jahr': round(total / 16, 1),  # 16 Jahre
        })

    return pd.DataFrame(pair_stats).sort_values('PnL%', ascending=False)


def main():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    print("\n" + "=" * 100)
    print("  FINALE STRATEGIE BACKTEST")
    print("=" * 100)
    print("\n  STRATEGIE KONFIGURATION:")
    print("  " + "-" * 50)
    print("  Baseline:     ALMA (Period 50)")
    print("  C1:           Stochastic (K=14, D=3)")
    print("  C2:           Keiner")
    print("  Volume:       WAE (Waddah Attar Explosion)")
    print("  Exit:         Keiner (nur Trailing)")
    print("  SL:           1.5 ATR")
    print("  Partial TP:   +2.0 ATR (50% schliessen)")
    print("  Trailing:     2.5 ATR vom Hoch/Tief")
    print("  Risiko:       2% pro Trade")
    print("  Startkapital: $10,000")
    print("=" * 100)

    # Daten laden
    print("\n[1/4] Lade Daten...")
    start_time = time.time()
    pairs_data = load_all_pairs('data')
    fx_pairs = {k: v for k, v in pairs_data.items() if k not in ['BTCUSD', 'ETHUSD', 'BRENTCMDUSD']}
    for pair in fx_pairs:
        fx_pairs[pair] = filter_date_range(fx_pairs[pair], '2010-01-01', '2025-12-31')
    print(f"    {len(fx_pairs)} FX-Paare geladen")

    # Backtest
    print("\n[2/4] Fuehre Backtest durch...")
    trades, equity_curve, final_capital = run_final_backtest(fx_pairs)
    elapsed = time.time() - start_time
    print(f"    Backtest abgeschlossen in {elapsed:.1f}s")
    print(f"    {len(trades)} Trades generiert")

    # DataFrames erstellen
    print("\n[3/4] Berechne Statistiken...")
    trades_df = create_trades_dataframe(trades)
    stats = calculate_stats(trades_df, equity_curve, config.INITIAL_CAPITAL)
    yearly_stats = calculate_yearly_stats(trades_df)
    pair_stats = calculate_pair_stats(trades_df)

    # Ergebnisse ausgeben
    print("\n[4/4] Ergebnisse...")

    print("\n" + "=" * 100)
    print("  GESAMT-ERGEBNISSE")
    print("=" * 100)

    print(f"\n  PERFORMANCE:")
    print(f"  {'-'*50}")
    print(f"  Startkapital:          ${config.INITIAL_CAPITAL:,.0f}")
    print(f"  Endkapital:            ${stats['final_equity']:,.0f}")
    print(f"  Total Return:          {stats['total_return_pct']:,.1f}%")
    print(f"  CAGR:                  {stats['cagr_pct']:.1f}%")
    print(f"  Max Drawdown:          {stats['max_drawdown_pct']:.1f}%")
    print(f"  Profit Factor:         {stats['profit_factor']:.2f}")

    print(f"\n  TRADES:")
    print(f"  {'-'*50}")
    print(f"  Total Trades:          {stats['total_trades']}")
    print(f"  Gewinner:              {stats['winning_trades']} ({stats['win_rate']:.1f}%)")
    print(f"  Verlierer:             {stats['losing_trades']}")
    print(f"  Breakeven:             {stats['breakeven_trades']}")
    print(f"  Long Trades:           {stats['long_trades']} ({stats['long_win_rate']:.1f}% Win)")
    print(f"  Short Trades:          {stats['short_trades']} ({stats['short_win_rate']:.1f}% Win)")

    print(f"\n  R-MULTIPLE:")
    print(f"  {'-'*50}")
    print(f"  Avg R:                 {stats['avg_r_multiple']:.2f}")
    print(f"  Best R:                {stats['max_r_multiple']:.2f}")
    print(f"  Worst R:               {stats['min_r_multiple']:.2f}")
    print(f"  Avg Win:               {stats['avg_win_pct']:.2f}%")
    print(f"  Avg Loss:              {stats['avg_loss_pct']:.2f}%")

    print(f"\n  HALTEDAUER:")
    print(f"  {'-'*50}")
    print(f"  Avg Holding Days:      {stats['avg_holding_days']:.1f}")
    print(f"  Max Holding Days:      {stats['max_holding_days']}")
    print(f"  Trades pro Jahr:       {stats['total_trades'] / 16:.1f}")

    # Exit Reasons
    print(f"\n  EXIT GRUENDE:")
    print(f"  {'-'*50}")
    exit_reasons = trades_df['exit_reason'].value_counts()
    for reason, count in exit_reasons.items():
        pct = count / len(trades_df) * 100
        print(f"  {reason:<20} {count:>6} ({pct:.1f}%)")

    # Partial Close Stats
    partial_trades = trades_df[trades_df['partial_close'] == True]
    print(f"\n  PARTIAL CLOSE:")
    print(f"  {'-'*50}")
    print(f"  Trades mit Partial:    {len(partial_trades)} ({len(partial_trades)/len(trades_df)*100:.1f}%)")
    if len(partial_trades) > 0:
        print(f"  Avg R (Partial):       {partial_trades['r_multiple'].mean():.2f}")

    # Jahresstatistik
    print("\n" + "=" * 100)
    print("  JAHRESWEISE ERGEBNISSE")
    print("=" * 100)
    print(f"\n  {'Jahr':<6} {'Trades':>8} {'Gewinner':>10} {'Win%':>8} {'PnL%':>10} {'Avg R':>8} {'Best R':>8} {'Worst R':>8}")
    print(f"  {'-'*6} {'-'*8} {'-'*10} {'-'*8} {'-'*10} {'-'*8} {'-'*8} {'-'*8}")
    for _, row in yearly_stats.iterrows():
        print(f"  {row['Jahr']:<6} {row['Trades']:>8} {row['Gewinner']:>10} {row['Win%']:>7.1f}% {row['PnL%']:>9.1f}% {row['Avg R']:>8.2f} {row['Best R']:>8.2f} {row['Worst R']:>8.2f}")

    # Top/Bottom Pairs
    print("\n" + "=" * 100)
    print("  TOP 10 PAARE (nach PnL%)")
    print("=" * 100)
    print(f"\n  {'Pair':<12} {'Trades':>8} {'Win%':>8} {'PnL%':>10} {'Avg R':>8} {'Trades/J':>10}")
    print(f"  {'-'*12} {'-'*8} {'-'*8} {'-'*10} {'-'*8} {'-'*10}")
    for _, row in pair_stats.head(10).iterrows():
        print(f"  {row['Pair']:<12} {row['Trades']:>8} {row['Win%']:>7.1f}% {row['PnL%']:>9.1f}% {row['Avg R']:>8.2f} {row['Trades/Jahr']:>10.1f}")

    print("\n" + "=" * 100)
    print("  BOTTOM 5 PAARE (nach PnL%)")
    print("=" * 100)
    print(f"\n  {'Pair':<12} {'Trades':>8} {'Win%':>8} {'PnL%':>10} {'Avg R':>8} {'Trades/J':>10}")
    print(f"  {'-'*12} {'-'*8} {'-'*8} {'-'*10} {'-'*8} {'-'*10}")
    for _, row in pair_stats.tail(5).iterrows():
        print(f"  {row['Pair']:<12} {row['Trades']:>8} {row['Win%']:>7.1f}% {row['PnL%']:>9.1f}% {row['Avg R']:>8.2f} {row['Trades/Jahr']:>10.1f}")

    # CSV Dateien speichern
    print("\n" + "=" * 100)
    print("  DATEIEN SPEICHERN")
    print("=" * 100)

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    # Alle Trades
    trades_file = results_dir / f"final_trades_{timestamp}.csv"
    trades_df.to_csv(trades_file, index=False)
    print(f"\n  Trades:     {trades_file}")

    # Jahresstatistik
    yearly_file = results_dir / f"final_yearly_{timestamp}.csv"
    yearly_stats.to_csv(yearly_file, index=False)
    print(f"  Jaehrlich:  {yearly_file}")

    # Paar-Statistik
    pairs_file = results_dir / f"final_pairs_{timestamp}.csv"
    pair_stats.to_csv(pairs_file, index=False)
    print(f"  Paare:      {pairs_file}")

    # Equity Curve
    equity_file = results_dir / f"final_equity_{timestamp}.csv"
    pd.DataFrame(equity_curve).to_csv(equity_file, index=False)
    print(f"  Equity:     {equity_file}")

    # Summary
    summary_file = results_dir / f"final_summary_{timestamp}.txt"
    with open(summary_file, 'w') as f:
        f.write("FINALE STRATEGIE ZUSAMMENFASSUNG\n")
        f.write("=" * 50 + "\n\n")
        f.write("STRATEGIE:\n")
        f.write("  Baseline: ALMA (Period 50)\n")
        f.write("  C1: Stochastic (K=14, D=3)\n")
        f.write("  C2: Keiner\n")
        f.write("  Volume: WAE\n")
        f.write("  Exit: Keiner (nur Trailing)\n")
        f.write("  SL: 1.5 ATR\n")
        f.write("  Partial TP: +2.0 ATR (50%)\n")
        f.write("  Trailing: 2.5 ATR\n")
        f.write("  Risiko: 2% pro Trade\n\n")
        f.write("ERGEBNISSE:\n")
        f.write(f"  Total Return: {stats['total_return_pct']:.1f}%\n")
        f.write(f"  CAGR: {stats['cagr_pct']:.1f}%\n")
        f.write(f"  Max Drawdown: {stats['max_drawdown_pct']:.1f}%\n")
        f.write(f"  Win Rate: {stats['win_rate']:.1f}%\n")
        f.write(f"  Profit Factor: {stats['profit_factor']:.2f}\n")
        f.write(f"  Total Trades: {stats['total_trades']}\n")
    print(f"  Summary:    {summary_file}")

    print("\n" + "=" * 100)
    print("  FAZIT")
    print("=" * 100)
    print(f"""
  Die Strategie hat ueber 16 Jahre (2010-2025) folgendes erreicht:

  -> Total Return:  {stats['total_return_pct']:,.1f}%
  -> CAGR:          {stats['cagr_pct']:.1f}% pro Jahr
  -> Win Rate:      {stats['win_rate']:.1f}%
  -> Max Drawdown:  {stats['max_drawdown_pct']:.1f}%

  BEWERTUNG:
  - Ziel von 60% jaehrlich: {'ERREICHT' if stats['cagr_pct'] >= 60 else 'NICHT ERREICHT'} ({stats['cagr_pct']:.1f}% vs 60%)
  - Max Drawdown ist sehr hoch ({stats['max_drawdown_pct']:.1f}%) - hohes Risiko!
  - Die Strategie ist hochprofitabel aber mit erheblichem Risiko
  - {len(partial_trades)} von {len(trades_df)} Trades ({len(partial_trades)/len(trades_df)*100:.1f}%) erreichten Partial Close
""")
    print("=" * 100)

    return trades_df, stats, yearly_stats, pair_stats


if __name__ == "__main__":
    results = main()
