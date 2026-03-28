"""
NNFX STRATEGIE: ALMA + FISHER TRANSFORM
=========================================
Baseline:  ALMA (Period 50)
C1:        Fisher Transform (Period 10)
C2:        Keiner
Volume:    Keiner
Exit:      Fisher Transform Gegen-Signal

Entry Long:  Preis > ALMA UND Fisher bullischer Crossover (unter/an Nulllinie)
Entry Short: Preis < ALMA UND Fisher baerischer Crossover (ueber/an Nulllinie)
Exit:        Fisher Gegen-Signal schliesst Position sofort

SL: 1.5 ATR | TP: 1.0 ATR (50% Partial Close) | Trailing: 1.5 ATR
Alle 30 Paare (28 FX + Gold + Silber)
Zeitraum: 2010-01-01 bis 2018-12-31 (In-Sample)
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
import config


# ============================================================================
# STRATEGIE PARAMETER
# ============================================================================
STRATEGY_CONFIG = {
    'baseline': {'name': 'ALMA', 'period': 50},
    'c1': {'name': 'Fisher Transform', 'period': 10},
    'c2': None,
    'volume': None,
    'exit': 'Fisher Transform Gegen-Signal',

    'risk_per_trade': 0.015,
    'sl_atr': 1.5,
    'tp_atr': 1.0,
    'trailing_sl_atr': 1.5,
    'partial_close_pct': 0.5,
}

START_DATE = '2010-01-01'
END_DATE = '2018-12-31'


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
    """Run Fisher Transform strategy backtest."""

    cfg = STRATEGY_CONFIG
    initial_capital = config.INITIAL_CAPITAL

    # Initialize indicators
    baseline = BASELINES['alma'](period=cfg['baseline']['period'])
    fisher = CONFIRMATIONS['fisher'](period=cfg['c1']['period'])

    # Prepare data
    prepared_data = {}
    for pair, df in pairs_data.items():
        df = df.copy()
        df['atr'] = calculate_atr(df, config.ATR_PERIOD)
        df = baseline.calculate(df)
        df = fisher.calculate(df)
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

            # --- Fisher Exit Check (BEFORE SL/TP) ---
            fisher_signal = fisher.get_signal(df, idx)

            if trade.direction == Signal.LONG and fisher_signal == Signal.SHORT:
                # Fisher bearish signal -> immediate exit
                if trade.state == TradeState.OPEN:
                    _close_trade(trade, date, close, "fisher_exit", cfg['risk_per_trade'])
                else:
                    _close_remaining(trade, date, close, "fisher_exit", cfg['risk_per_trade'], cfg['partial_close_pct'])
                capital += capital * trade.total_pnl_percent
                trades.append(trade)
                del open_trades[pair]
                continue

            if trade.direction == Signal.SHORT and fisher_signal == Signal.LONG:
                # Fisher bullish signal -> immediate exit
                if trade.state == TradeState.OPEN:
                    _close_trade(trade, date, close, "fisher_exit", cfg['risk_per_trade'])
                else:
                    _close_remaining(trade, date, close, "fisher_exit", cfg['risk_per_trade'], cfg['partial_close_pct'])
                capital += capital * trade.total_pnl_percent
                trades.append(trade)
                del open_trades[pair]
                continue

            # --- SL / TP / Trailing ---
            if trade.state == TradeState.OPEN:
                if trade.direction == Signal.LONG:
                    # Stop Loss
                    if low <= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, "stop_loss", cfg['risk_per_trade'])
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue

                    # Partial TP at 1.0 ATR
                    tp_level = trade.entry_price + (trade.atr_at_entry * cfg['tp_atr'])
                    if high >= tp_level:
                        sl_dist = abs(trade.entry_price - trade.initial_sl)
                        profit_dist = tp_level - trade.entry_price
                        r_mult = profit_dist / sl_dist if sl_dist > 0 else 0
                        trade.partial_pnl_percent = (cfg['risk_per_trade'] * r_mult) * cfg['partial_close_pct']
                        trade.current_sl = trade.entry_price  # Breakeven
                        trade.state = TradeState.PARTIAL

                        # Start trailing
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

                    # Partial TP at 1.0 ATR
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
                    if low <= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, "trailing_stop",
                                         cfg['risk_per_trade'], cfg['partial_close_pct'])
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue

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

            # 4. Zero-line filter:
            #    LONG: Fisher crossover below/at zero (bullish from oversold)
            #    SHORT: Fisher crossover above/at zero (bearish from overbought)
            fisher_val = df['fisher'].iloc[idx]
            fisher_prev = df['fisher'].iloc[idx - 1]
            if pd.isna(fisher_val):
                continue

            if trend == Signal.LONG:
                # Bullish crossover should originate from below/at zero
                if fisher_prev > 0:
                    continue
            else:  # SHORT
                # Bearish crossover should originate from above/at zero
                if fisher_prev < 0:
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
# STATISTICS
# ============================================================================
def calculate_and_print_stats(trades, equity_curve, final_capital):
    """Calculate and print all statistics."""

    cfg = STRATEGY_CONFIG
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
        print("  KEINE TRADES!")
        return

    wins = len(trades_df[trades_df['pnl'] > 0])
    losses = len(trades_df[trades_df['pnl'] < 0])
    breakeven = len(trades_df[trades_df['pnl'] == 0])
    win_rate = wins / total_trades * 100
    loss_rate = 100 - win_rate

    total_return = (final_capital - initial_capital) / initial_capital * 100

    equity_df['peak'] = equity_df['equity'].cummax()
    equity_df['dd'] = (equity_df['equity'] - equity_df['peak']) / equity_df['peak'] * 100
    max_dd = equity_df['dd'].min()

    years = (equity_df['date'].iloc[-1] - equity_df['date'].iloc[0]).days / 365.25
    cagr = ((final_capital / initial_capital) ** (1 / years) - 1) * 100 if years > 0 else 0

    gross_profit = trades_df[trades_df['pnl'] > 0]['pnl'].sum()
    gross_loss = abs(trades_df[trades_df['pnl'] < 0]['pnl'].sum())
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')

    avg_win = trades_df[trades_df['pnl'] > 0]['pnl'].mean() if wins > 0 else 0
    avg_loss = trades_df[trades_df['pnl'] < 0]['pnl'].mean() if losses > 0 else 0
    avg_r = trades_df['r'].mean()
    avg_holding = trades_df['holding_days'].mean()

    # Risk-Reward Ratio
    rrr = abs(avg_win / avg_loss) if avg_loss != 0 else float('inf')

    # Expectancy
    expectancy = (win_rate / 100) * avg_win + (loss_rate / 100) * avg_loss

    # Long/Short breakdown
    long_trades = trades_df[trades_df['direction'] == 'LONG']
    short_trades = trades_df[trades_df['direction'] == 'SHORT']
    long_wins = len(long_trades[long_trades['pnl'] > 0])
    short_wins = len(short_trades[short_trades['pnl'] > 0])

    # ================================================================
    # PRINT RESULTS
    # ================================================================
    print("\n" + "=" * 80)
    print("  BACKTEST ERGEBNISSE: ALMA + FISHER TRANSFORM STRATEGIE")
    print("=" * 80)

    print(f"\n  STRATEGIE:")
    print(f"    Baseline:       {cfg['baseline']['name']} (Period {cfg['baseline']['period']})")
    print(f"    C1:             {cfg['c1']['name']} (Period {cfg['c1']['period']})")
    print(f"    C2:             Keiner")
    print(f"    Volume:         Keiner")
    print(f"    Exit:           {cfg['exit']}")
    print(f"    Zeitraum:       {START_DATE} bis {END_DATE} ({years:.1f} Jahre)")
    print(f"    Paare:          {len(set(trades_df['pair']))}")

    print(f"\n  ENTRY LOGIK:")
    print(f"    LONG:  Preis > ALMA + Fisher bullischer Crossover unter Nulllinie")
    print(f"    SHORT: Preis < ALMA + Fisher baerischer Crossover ueber Nulllinie")

    print(f"\n  EXIT LOGIK:")
    print(f"    1. Fisher Gegen-Signal -> sofortiger Exit")
    print(f"    2. Stop Loss bei {cfg['sl_atr']} ATR")
    print(f"    3. Partial TP bei {cfg['tp_atr']} ATR (50%), dann Trailing {cfg['trailing_sl_atr']} ATR")

    print("\n" + "-" * 80)
    print("  PERFORMANCE")
    print("-" * 80)
    print(f"    Startkapital:         ${initial_capital:,.0f}")
    print(f"    Endkapital:           ${final_capital:,.0f}")
    print(f"    Total Return:         {total_return:,.1f}%")
    print(f"    CAGR:                 {cagr:.1f}%")
    print(f"    Max Drawdown:         {max_dd:.1f}%")
    print(f"    Profit Factor:        {profit_factor:.2f}")

    print("\n" + "-" * 80)
    print("  TRADES")
    print("-" * 80)
    print(f"    Total Trades:         {total_trades}")
    print(f"    Gewinner:             {wins} ({win_rate:.1f}%)")
    print(f"    Verlierer:            {losses}")
    print(f"    Breakeven:            {breakeven}")
    print(f"    Long Trades:          {len(long_trades)} ({long_wins / len(long_trades) * 100:.1f}% Win)" if len(long_trades) > 0 else "    Long Trades:          0")
    print(f"    Short Trades:         {len(short_trades)} ({short_wins / len(short_trades) * 100:.1f}% Win)" if len(short_trades) > 0 else "    Short Trades:         0")
    print(f"    Avg Holding Days:     {avg_holding:.1f}")

    print("\n" + "-" * 80)
    print("  WIN RATE vs RISK-REWARD-RATIO")
    print("-" * 80)
    print(f"    Win Rate:             {win_rate:.1f}%")
    print(f"    Avg Gewinntrade:      {avg_win:.2f}%")
    print(f"    Avg Verlusttrade:     {avg_loss:.2f}%")
    print(f"    Risk-Reward-Ratio:    {rrr:.2f}")
    print(f"    Avg R-Multiple:       {avg_r:.4f}")
    print(f"    Expectancy/Trade:     {expectancy:.4f}%")

    balance_note = ""
    if win_rate > 55 and rrr < 1.0:
        balance_note = "Hohe Win Rate, aber niedriges RRR -> Gewinne werden durch grosse Verluste begrenzt"
    elif win_rate < 45 and rrr > 1.5:
        balance_note = "Niedrige Win Rate, aber hohes RRR -> Wenige grosse Gewinne tragen die Strategie"
    elif win_rate > 45 and rrr > 1.0:
        balance_note = "Gutes Gleichgewicht zwischen Win Rate und RRR"
    elif expectancy > 0:
        balance_note = "Positive Expectancy, aber Verbesserungspotenzial"
    else:
        balance_note = "Negative Expectancy -> Strategie verliert langfristig Geld"
    print(f"    Bewertung:            {balance_note}")

    # Exit reasons
    print("\n" + "-" * 80)
    print("  EXIT GRUENDE")
    print("-" * 80)
    exit_counts = trades_df['exit_reason'].value_counts()
    for reason, count in exit_counts.items():
        pct = count / total_trades * 100
        avg_pnl = trades_df[trades_df['exit_reason'] == reason]['pnl'].mean()
        print(f"    {reason:<20} {count:>5} ({pct:>5.1f}%)  Avg PnL: {avg_pnl:>+.2f}%")

    # Yearly stats
    trades_df['year'] = pd.to_datetime(trades_df['exit_date']).dt.year
    print("\n" + "-" * 80)
    print("  JAEHRLICHE PERFORMANCE")
    print("-" * 80)
    print(f"    {'Jahr':<6} {'Trades':>7} {'Wins':>6} {'Win%':>7} {'PnL%':>10} {'Avg R':>8}")
    print(f"    {'-' * 6} {'-' * 7} {'-' * 6} {'-' * 7} {'-' * 10} {'-' * 8}")

    for year in sorted(trades_df['year'].unique()):
        year_trades = trades_df[trades_df['year'] == year]
        year_wins = len(year_trades[year_trades['pnl'] > 0])
        year_wr = year_wins / len(year_trades) * 100 if len(year_trades) > 0 else 0
        year_pnl = year_trades['pnl'].sum()
        year_avg_r = year_trades['r'].mean()
        print(f"    {year:<6} {len(year_trades):>7} {year_wins:>6} {year_wr:>6.1f}% {year_pnl:>9.1f}% {year_avg_r:>+7.3f}")

    # Pair stats
    pair_stats = trades_df.groupby('pair').agg({
        'pnl': ['count', 'sum', 'mean'],
        'r': 'mean'
    }).round(2)
    pair_stats.columns = ['trades', 'total_pnl', 'avg_pnl', 'avg_r']
    pair_stats = pair_stats.sort_values('total_pnl', ascending=False)

    print("\n" + "-" * 80)
    print("  TOP 5 PAARE")
    print("-" * 80)
    for pair in pair_stats.head(5).index:
        row = pair_stats.loc[pair]
        print(f"    {pair:<10} {int(row['trades']):>4} Trades, {row['total_pnl']:>+8.1f}% Total, {row['avg_r']:>+6.3f} Avg R")

    print("\n  BOTTOM 5 PAARE:")
    for pair in pair_stats.tail(5).index:
        row = pair_stats.loc[pair]
        print(f"    {pair:<10} {int(row['trades']):>4} Trades, {row['total_pnl']:>+8.1f}% Total, {row['avg_r']:>+6.3f} Avg R")

    # ================================================================
    # EQUITY CURVE PLOT
    # ================================================================
    fig, ax = plt.subplots(1, 1, figsize=(14, 6))
    ax.plot(equity_df['date'], equity_df['equity'], color='#2196F3', linewidth=1.0)
    ax.fill_between(equity_df['date'], initial_capital, equity_df['equity'],
                    alpha=0.1, color='#2196F3')
    ax.axhline(y=initial_capital, color='gray', linestyle='--', alpha=0.5)
    ax.set_title(f"ALMA + Fisher Transform ({START_DATE} bis {END_DATE})\n"
                 f"Return: {total_return:.1f}% | CAGR: {cagr:.1f}% | "
                 f"Max DD: {max_dd:.1f}% | PF: {profit_factor:.2f} | "
                 f"Win Rate: {win_rate:.1f}%",
                 fontsize=11)
    ax.set_xlabel('Datum')
    ax.set_ylabel('Kapital ($)')
    ax.grid(True, alpha=0.3)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, p: f"${x:,.0f}"))
    ax.tick_params(axis='x', rotation=45)
    plt.tight_layout()

    results_dir = Path('results')
    results_dir.mkdir(exist_ok=True)
    filepath = results_dir / 'fisher_strategy_equity.png'
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  Equity Curve gespeichert: {filepath}")

    # Save trades CSV
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = results_dir / f'fisher_trades_{timestamp}.csv'
    trades_df.to_csv(csv_path, index=False)
    print(f"  Trades gespeichert: {csv_path}")

    # ================================================================
    # SUMMARY BOX
    # ================================================================
    print("\n" + "=" * 80)
    print("  ZUSAMMENFASSUNG")
    print("=" * 80)
    print(f"""
    Strategie:        NNFX mit ALMA + Fisher Transform
    Zeitraum:         {START_DATE} bis {END_DATE} ({years:.1f} Jahre)

    Return:           {total_return:,.0f}%
    CAGR:             {cagr:.1f}%
    Max Drawdown:     {max_dd:.1f}%
    Profit Factor:    {profit_factor:.2f}

    Trades:           {total_trades}
    Win Rate:         {win_rate:.1f}%
    Risk-Reward:      {rrr:.2f}
    Avg R:            {avg_r:.4f}
    Expectancy:       {expectancy:.4f}%
    """)
    print("=" * 80)


# ============================================================================
# MAIN
# ============================================================================
def main():
    print("\n" + "=" * 80)
    print("  NNFX BACKTEST: ALMA + FISHER TRANSFORM STRATEGIE")
    print("=" * 80)
    print(f"  Zeitraum:    {START_DATE} bis {END_DATE}")
    print(f"  Risiko:      {STRATEGY_CONFIG['risk_per_trade'] * 100:.1f}% pro Trade")
    print(f"  SL: {STRATEGY_CONFIG['sl_atr']} ATR | TP: {STRATEGY_CONFIG['tp_atr']} ATR | Trailing: {STRATEGY_CONFIG['trailing_sl_atr']} ATR")
    print("=" * 80)

    # Load data
    print("\n[1/3] Lade Daten...")
    pairs_data = load_all_pairs('data')

    # All 30 FX + metals pairs (exclude crypto/commodities)
    fx_pairs = {k: v for k, v in pairs_data.items()
                if k not in ['BTCUSD', 'ETHUSD', 'BRENTCMDUSD']}

    for pair in fx_pairs:
        fx_pairs[pair] = filter_date_range(fx_pairs[pair], START_DATE, END_DATE)

    # Remove pairs with insufficient data
    fx_pairs = {k: v for k, v in fx_pairs.items() if len(v) > 50}

    print(f"  {len(fx_pairs)} Paare geladen")
    print(f"  Paare: {', '.join(sorted(fx_pairs.keys()))}")

    # Run backtest
    print("\n[2/3] Fuehre Backtest durch...")
    trades, equity_curve, final_capital = run_backtest(fx_pairs)
    print(f"  {len(trades)} Trades, Endkapital: ${final_capital:,.0f}")

    # Stats
    print("\n[3/3] Berechne Statistiken...")
    calculate_and_print_stats(trades, equity_curve, final_capital)


if __name__ == "__main__":
    main()
