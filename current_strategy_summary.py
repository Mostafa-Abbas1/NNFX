"""
AKTUELLE STRATEGIE - VOLLSTÄNDIGE ÜBERSICHT
============================================
Stand: Januar 2025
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
    # Indikatoren
    'baseline': {'name': 'ALMA', 'period': 50},
    'c1': {'name': 'Stochastic', 'k_period': 14, 'd_period': 3},
    'c2': None,  # Kein C2 Indikator
    'volume': {'name': 'WAE'},
    'exit': None,  # Kein Exit Indikator (nur Trailing)

    # Entry Filter
    'max_baseline_distance_atr': 2.5,
    'skip_friday_signals': True,  # Keine Signale am Freitag (dayofweek=4)

    # Risk Management
    'risk_per_trade': 0.015,  # 1.5%
    'sl_atr': 1.5,
    'partial_tp_atr': 2.0,
    'trailing_sl_atr': 2.0,  # Basiert auf Close

    # Paare (9 Verlustpaare entfernt)
    'excluded_pairs': [
        'USDJPY', 'USDCAD', 'GBPUSD', 'EURCAD', 'AUDCAD',
        'EURUSD', 'GBPCAD', 'CHFJPY', 'EURGBP'
    ],
}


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


def run_strategy_backtest(pairs_data: Dict[str, pd.DataFrame]) -> tuple:
    """Run backtest with current strategy configuration"""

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

            # Skip Friday signals (dayofweek=4) - improves performance significantly
            if cfg.get('skip_friday_signals', False) and date.dayofweek == 4:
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
    remaining_pnl = remaining_risk * r_mult
    trade.total_pnl_percent = trade.partial_pnl_percent + remaining_pnl
    trade.holding_days = (date - trade.entry_date).days


def main():
    cfg = STRATEGY_CONFIG

    print("\n" + "=" * 80)
    print("  AKTUELLE STRATEGIE - VOLLSTAENDIGE UEBERSICHT")
    print("=" * 80)

    print("\n" + "-" * 80)
    print("  STRATEGIE KONFIGURATION")
    print("-" * 80)

    print("\n  INDIKATOREN:")
    print(f"    Baseline:     {cfg['baseline']['name']} (Period: {cfg['baseline']['period']})")
    print(f"    C1:           {cfg['c1']['name']} (K: {cfg['c1']['k_period']}, D: {cfg['c1']['d_period']})")
    print(f"    C2:           Keiner")
    print(f"    Volume:       {cfg['volume']['name']}")
    print(f"    Exit:         Keiner (nur Trailing Stop)")

    print("\n  ENTRY FILTER:")
    print(f"    Max Baseline-Distanz: {cfg['max_baseline_distance_atr']} ATR")
    print(f"    Freitag-Signale:      {'Ausgeschlossen' if cfg.get('skip_friday_signals', False) else 'Erlaubt'}")

    print("\n  RISK MANAGEMENT:")
    print(f"    Risiko pro Trade:     {cfg['risk_per_trade']*100:.1f}%")
    print(f"    Stop Loss:            {cfg['sl_atr']} ATR")
    print(f"    Partial Take Profit:  {cfg['partial_tp_atr']} ATR (50% Position)")
    print(f"    Trailing Stop:        {cfg['trailing_sl_atr']} ATR (basiert auf Close)")

    print("\n  TRAILING STOP LOGIK:")
    print("    1. Nach Partial TP -> SL auf Breakeven")
    print("    2. Trailing SL = Close - 2.0 ATR (Long) / Close + 2.0 ATR (Short)")
    print("    3. SL bewegt sich NUR in Gewinnrichtung, NIE zurueck")
    print("    4. Update taeglich nach Kerzenschluss")

    print("\n  PAARE:")
    print(f"    Aktive Paare: 21 (von 30)")
    print(f"    Entfernte Verlustpaare: {', '.join(cfg['excluded_pairs'])}")

    # Load and run backtest
    print("\n" + "-" * 80)
    print("  BACKTEST ERGEBNISSE")
    print("-" * 80)

    print("\n  Lade Daten...")
    pairs_data = load_all_pairs('data')

    fx_pairs = {k: v for k, v in pairs_data.items()
                if k not in ['BTCUSD', 'ETHUSD', 'BRENTCMDUSD']
                and k not in cfg['excluded_pairs']}

    for pair in fx_pairs:
        fx_pairs[pair] = filter_date_range(fx_pairs[pair], '2010-01-01', '2025-12-31')

    print(f"  {len(fx_pairs)} Paare geladen")
    print(f"  Paare: {', '.join(sorted(fx_pairs.keys()))}")

    print("\n  Fuehre Backtest durch...")
    trades, equity_curve, final_capital = run_strategy_backtest(fx_pairs)

    # Calculate stats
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
    initial_capital = config.INITIAL_CAPITAL

    total_trades = len(trades_df)
    wins = len(trades_df[trades_df['pnl'] > 0])
    losses = len(trades_df[trades_df['pnl'] < 0])
    breakeven = len(trades_df[trades_df['pnl'] == 0])
    win_rate = wins / total_trades * 100

    total_return = (final_capital - initial_capital) / initial_capital * 100

    equity_df['peak'] = equity_df['equity'].cummax()
    equity_df['dd'] = (equity_df['equity'] - equity_df['peak']) / equity_df['peak'] * 100
    max_dd = equity_df['dd'].min()

    neg_dds = equity_df['dd'][equity_df['dd'] < 0]
    median_dd = neg_dds.median() if len(neg_dds) > 0 else 0

    years = (equity_df['date'].iloc[-1] - equity_df['date'].iloc[0]).days / 365.25
    cagr = ((final_capital / initial_capital) ** (1 / years) - 1) * 100

    gross_profit = trades_df[trades_df['pnl'] > 0]['pnl'].sum()
    gross_loss = abs(trades_df[trades_df['pnl'] < 0]['pnl'].sum())
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')

    avg_win = trades_df[trades_df['pnl'] > 0]['pnl'].mean()
    avg_loss = trades_df[trades_df['pnl'] < 0]['pnl'].mean()
    avg_r = trades_df['r'].mean()
    avg_holding = trades_df['holding_days'].mean()

    # Long/Short breakdown
    long_trades = trades_df[trades_df['direction'] == 'LONG']
    short_trades = trades_df[trades_df['direction'] == 'SHORT']
    long_wins = len(long_trades[long_trades['pnl'] > 0])
    short_wins = len(short_trades[short_trades['pnl'] > 0])

    print("\n  PERFORMANCE:")
    print(f"    Startkapital:         ${initial_capital:,.0f}")
    print(f"    Endkapital:           ${final_capital:,.0f}")
    print(f"    Total Return:         {total_return:,.1f}%")
    print(f"    CAGR:                 {cagr:.1f}%")
    print(f"    Max Drawdown:         {max_dd:.1f}%")
    print(f"    Median Drawdown:      {median_dd:.1f}%")
    print(f"    Profit Factor:        {profit_factor:.2f}")

    print("\n  TRADES:")
    print(f"    Total Trades:         {total_trades}")
    print(f"    Gewinner:             {wins} ({win_rate:.1f}%)")
    print(f"    Verlierer:            {losses}")
    print(f"    Breakeven:            {breakeven}")
    print(f"    Long Trades:          {len(long_trades)} ({long_wins/len(long_trades)*100:.1f}% Win)")
    print(f"    Short Trades:         {len(short_trades)} ({short_wins/len(short_trades)*100:.1f}% Win)")

    print("\n  R-MULTIPLE:")
    print(f"    Avg R:                {avg_r:.2f}")
    print(f"    Avg Win:              {avg_win:.2f}%")
    print(f"    Avg Loss:             {avg_loss:.2f}%")
    print(f"    Avg Holding Days:     {avg_holding:.1f}")

    # Exit reasons
    print("\n  EXIT GRUENDE:")
    exit_counts = trades_df['exit_reason'].value_counts()
    for reason, count in exit_counts.items():
        pct = count / total_trades * 100
        print(f"    {reason:<20} {count:>5} ({pct:.1f}%)")

    # Yearly stats
    trades_df['year'] = pd.to_datetime(trades_df['exit_date']).dt.year
    print("\n  JAEHRLICHE PERFORMANCE:")
    print(f"    {'Jahr':<6} {'Trades':>7} {'Win%':>7} {'PnL%':>10}")
    print(f"    {'-'*6} {'-'*7} {'-'*7} {'-'*10}")

    for year in sorted(trades_df['year'].unique()):
        year_trades = trades_df[trades_df['year'] == year]
        year_wins = len(year_trades[year_trades['pnl'] > 0])
        year_wr = year_wins / len(year_trades) * 100
        year_pnl = year_trades['pnl'].sum()
        print(f"    {year:<6} {len(year_trades):>7} {year_wr:>6.1f}% {year_pnl:>9.1f}%")

    # Top/Bottom pairs
    pair_stats = trades_df.groupby('pair').agg({
        'pnl': ['count', 'sum', 'mean']
    }).round(2)
    pair_stats.columns = ['trades', 'total_pnl', 'avg_pnl']
    pair_stats = pair_stats.sort_values('total_pnl', ascending=False)

    print("\n  TOP 5 PAARE:")
    for pair in pair_stats.head(5).index:
        row = pair_stats.loc[pair]
        print(f"    {pair:<10} {int(row['trades']):>4} Trades, {row['total_pnl']:>8.1f}% Total")

    print("\n  BOTTOM 5 PAARE:")
    for pair in pair_stats.tail(5).index:
        row = pair_stats.loc[pair]
        print(f"    {pair:<10} {int(row['trades']):>4} Trades, {row['total_pnl']:>8.1f}% Total")

    # Summary box
    print("\n" + "=" * 80)
    print("  ZUSAMMENFASSUNG")
    print("=" * 80)
    print(f"""
    Strategie:        NNFX mit ALMA Baseline
    Zeitraum:         2010-2025 ({years:.1f} Jahre)

    Return:           {total_return:,.0f}%
    CAGR:             {cagr:.1f}%
    Max Drawdown:     {max_dd:.1f}%
    Median Drawdown:  {median_dd:.1f}%

    Trades:           {total_trades}
    Win Rate:         {win_rate:.1f}%
    Profit Factor:    {profit_factor:.2f}
    Avg R:            {avg_r:.2f}
    """)
    print("=" * 80)


if __name__ == "__main__":
    main()
