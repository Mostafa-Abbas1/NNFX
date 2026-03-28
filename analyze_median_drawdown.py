"""
Analyze Median DD vs Max DD for the optimized strategy (without filter)
Simplified version that loads from existing test results
"""

import pandas as pd
import numpy as np
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, Dict, List
import statistics

DATA_DIR = Path(r"C:\Users\mosta\Downloads\Pairs CSV Data")

# Best strategy settings
RISK_PER_TRADE = 0.015  # 1.5%
ATR_SL = 1.5
ATR_PARTIAL = 2.0
ATR_TRAIL = 2.5

# Excluded pairs (9 losing pairs)
EXCLUDED_PAIRS = [
    'USDJPY', 'USDCAD', 'GBPUSD', 'EURCAD', 'AUDCAD',
    'EURUSD', 'GBPCAD', 'CHFJPY', 'EURGBP'
]

# Pair file mapping
PAIR_FILES = {
    'AUDCAD': 'AUDCAD1440.csv',
    'AUDCHF': 'AUDCHF1440.csv',
    'AUDJPY': 'AUDJPY1440.csv',
    'AUDNZD': 'AUDNZD1440.csv',
    'AUDUSD': 'AUDUSD1440.csv',
    'CADCHF': 'CADCHF1440.csv',
    'CADJPY': 'CADJPY1440.csv',
    'CHFJPY': 'CHFJPY1440.csv',
    'EURAUD': 'EURAUD1440.csv',
    'EURCAD': 'EURCAD1440.csv',
    'EURCHF': 'EURCHF1440.csv',
    'EURGBP': 'EURGBP1440.csv',
    'EURJPY': 'EURJPY1440.csv',
    'EURNZD': 'EURNZD1440.csv',
    'EURUSD': 'EURUSD1440_from2010.csv',
    'GBPAUD': 'GBPAUD1440.csv',
    'GBPCAD': 'GBPCAD1440.csv',
    'GBPCHF': 'GBPCHF1440.csv',
    'GBPJPY': 'GBPJPY1440.csv',
    'GBPNZD': 'GBPNZD1440.csv',
    'GBPUSD': 'GBPUSD14401_from2010.csv',
    'NZDCAD': 'NZDCAD1440.csv',
    'NZDCHF': 'NZDCHF1440.csv',
    'NZDJPY': 'NZDJPY1440.csv',
    'NZDUSD': 'NZDUSD1440.csv',
    'USDCAD': 'USDCAD1440.csv',
    'USDCHF': 'USDCHF1440.csv',
    'USDJPY': 'USDJPY1440.csv',
}

@dataclass
class Trade:
    pair: str
    entry_date: pd.Timestamp
    entry_price: float
    direction: int
    atr_at_entry: float
    sl_price: float
    partial_tp: float
    trail_activation: float
    exit_date: Optional[pd.Timestamp] = None
    exit_price: Optional[float] = None
    pnl_percent: float = 0.0
    closed: bool = False
    partial_closed: bool = False
    trail_active: bool = False

def load_pair_data(pair: str) -> Optional[pd.DataFrame]:
    filename = PAIR_FILES.get(pair)
    if filename is None:
        return None
    file_path = DATA_DIR / filename
    if not file_path.exists():
        return None
    df = pd.read_csv(file_path, sep='\t', header=None,
                     names=['Date', 'Open', 'High', 'Low', 'Close', 'Volume'],
                     parse_dates=['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    return df

def calculate_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = df['High'], df['Low'], df['Close']
    tr = pd.concat([high - low, abs(high - close.shift(1)), abs(low - close.shift(1))], axis=1).max(axis=1)
    return tr.rolling(period).mean()

def calculate_alma(series: pd.Series, period: int = 50, offset: float = 0.85, sigma: float = 6) -> pd.Series:
    m = int(offset * (period - 1))
    s = period / sigma
    weights = np.exp(-((np.arange(period) - m) ** 2) / (2 * s * s))
    weights /= weights.sum()
    return series.rolling(period).apply(lambda x: np.dot(x, weights), raw=True)

def calculate_stochastic(df: pd.DataFrame, k_period: int = 14, d_period: int = 3):
    low_min = df['Low'].rolling(k_period).min()
    high_max = df['High'].rolling(k_period).max()
    k = 100 * (df['Close'] - low_min) / (high_max - low_min + 1e-10)
    d = k.rolling(d_period).mean()
    return k, d

def calculate_wae(df: pd.DataFrame):
    close = df['Close']
    ema_fast = close.ewm(span=20).mean()
    ema_slow = close.ewm(span=40).mean()
    macd_diff = ema_fast - ema_slow
    signal_up = (macd_diff > macd_diff.shift(1)) & (macd_diff > 0)
    signal_down = (macd_diff < macd_diff.shift(1)) & (macd_diff < 0)
    return signal_up, signal_down

def run_backtest():
    """Run backtest and return trade list with daily equity"""
    pairs = [p for p in PAIR_FILES.keys() if p not in EXCLUDED_PAIRS]
    initial_capital = 10000.0

    # Load all data and calculate indicators
    pair_data = {}
    all_signals = []

    for pair in pairs:
        df = load_pair_data(pair)
        if df is None:
            continue

        df['ATR'] = calculate_atr(df)
        df['ALMA'] = calculate_alma(df['Close'], period=50)
        k, _ = calculate_stochastic(df, k_period=14, d_period=3)
        df['Stoch_K'] = k
        wae_up, wae_down = calculate_wae(df)
        df['WAE_Up'], df['WAE_Down'] = wae_up, wae_down
        pair_data[pair] = df

        # Find signals
        for i in range(52, len(df)):
            if pd.isna(df['ALMA'].iloc[i]) or pd.isna(df['ATR'].iloc[i]):
                continue

            price = df['Close'].iloc[i]
            alma = df['ALMA'].iloc[i]
            alma_prev = df['ALMA'].iloc[i-1]
            stoch_k = df['Stoch_K'].iloc[i]
            wae_up_val = df['WAE_Up'].iloc[i]
            wae_down_val = df['WAE_Down'].iloc[i]
            atr = df['ATR'].iloc[i]

            direction = 0
            if price > alma and alma > alma_prev and stoch_k < 80 and wae_up_val:
                direction = 1
            elif price < alma and alma < alma_prev and stoch_k > 20 and wae_down_val:
                direction = -1

            if direction != 0:
                all_signals.append({
                    'pair': pair, 'date': df['Date'].iloc[i], 'idx': i,
                    'price': price, 'direction': direction, 'atr': atr
                })

    all_signals.sort(key=lambda x: x['date'])

    # Get all unique dates
    all_dates = set()
    for df in pair_data.values():
        all_dates.update(df['Date'].tolist())
    all_dates = sorted(all_dates)

    # Run simulation
    capital = initial_capital
    open_trades: List[Trade] = []
    completed_trades: List[Trade] = []
    equity_history = []
    signal_idx = 0

    for date in all_dates:
        # Process new signals
        while signal_idx < len(all_signals) and all_signals[signal_idx]['date'] == date:
            sig = all_signals[signal_idx]
            signal_idx += 1

            # One trade per pair
            if any(t.pair == sig['pair'] for t in open_trades):
                continue

            atr = sig['atr']
            price = sig['price']
            direction = sig['direction']

            trade = Trade(
                pair=sig['pair'],
                entry_date=date,
                entry_price=price,
                direction=direction,
                atr_at_entry=atr,
                sl_price=price - direction * ATR_SL * atr,
                partial_tp=price + direction * ATR_PARTIAL * atr,
                trail_activation=price + direction * ATR_TRAIL * atr
            )
            open_trades.append(trade)

        # Skip rest of signals for past dates
        while signal_idx < len(all_signals) and all_signals[signal_idx]['date'] < date:
            signal_idx += 1

        # Update open trades
        trades_to_close = []
        for trade in open_trades:
            if trade.pair not in pair_data:
                continue
            df = pair_data[trade.pair]
            day_data = df[df['Date'] == date]
            if day_data.empty:
                continue

            row = day_data.iloc[0]
            high, low, close = row['High'], row['Low'], row['Close']
            current_atr = row['ATR'] if pd.notna(row['ATR']) else trade.atr_at_entry

            # Check stop loss
            hit_sl = (trade.direction == 1 and low <= trade.sl_price) or \
                     (trade.direction == -1 and high >= trade.sl_price)

            if hit_sl:
                trade.exit_date = date
                trade.exit_price = trade.sl_price
                if trade.partial_closed:
                    trade.pnl_percent = (0.5 * ATR_PARTIAL / ATR_SL - 0.5) * RISK_PER_TRADE * 100
                else:
                    trade.pnl_percent = -RISK_PER_TRADE * 100
                trade.closed = True
                trades_to_close.append(trade)
                continue

            # Check partial TP
            if not trade.partial_closed:
                hit_partial = (trade.direction == 1 and high >= trade.partial_tp) or \
                              (trade.direction == -1 and low <= trade.partial_tp)
                if hit_partial:
                    trade.partial_closed = True
                    trade.sl_price = trade.entry_price  # Breakeven

            # Check trail activation
            if trade.partial_closed and not trade.trail_active:
                hit_trail = (trade.direction == 1 and high >= trade.trail_activation) or \
                            (trade.direction == -1 and low <= trade.trail_activation)
                if hit_trail:
                    trade.trail_active = True

            # Update trailing stop
            if trade.trail_active:
                if trade.direction == 1:
                    new_sl = close - ATR_TRAIL * current_atr
                    trade.sl_price = max(trade.sl_price, new_sl)
                else:
                    new_sl = close + ATR_TRAIL * current_atr
                    trade.sl_price = min(trade.sl_price, new_sl)

        # Process closed trades
        for trade in trades_to_close:
            open_trades.remove(trade)
            completed_trades.append(trade)
            capital *= (1 + trade.pnl_percent / 100)

        # Calculate unrealized P&L
        unrealized = 0
        for trade in open_trades:
            if trade.pair not in pair_data:
                continue
            df = pair_data[trade.pair]
            day_data = df[df['Date'] == date]
            if day_data.empty:
                continue
            close = day_data.iloc[0]['Close']

            if trade.partial_closed:
                remaining_pnl = (close - trade.entry_price) * trade.direction / (ATR_SL * trade.atr_at_entry)
                fixed_profit = 0.5 * ATR_PARTIAL / ATR_SL * RISK_PER_TRADE
                unrealized += (fixed_profit + 0.5 * remaining_pnl * RISK_PER_TRADE) * capital
            else:
                pnl_atr = (close - trade.entry_price) * trade.direction / trade.atr_at_entry
                unrealized += (pnl_atr / ATR_SL) * RISK_PER_TRADE * capital

        total_equity = capital + unrealized
        equity_history.append({'date': date, 'equity': total_equity, 'capital': capital})

    # Close remaining trades at last price
    for trade in open_trades:
        if trade.pair not in pair_data:
            continue
        df = pair_data[trade.pair]
        last_price = df['Close'].iloc[-1]
        if trade.partial_closed:
            remaining_pnl = (last_price - trade.entry_price) * trade.direction / (ATR_SL * trade.atr_at_entry)
            trade.pnl_percent = (0.5 * ATR_PARTIAL / ATR_SL + 0.5 * remaining_pnl) * RISK_PER_TRADE * 100
        else:
            pnl_atr = (last_price - trade.entry_price) * trade.direction / trade.atr_at_entry
            trade.pnl_percent = (pnl_atr / ATR_SL) * RISK_PER_TRADE * 100
        capital *= (1 + trade.pnl_percent / 100)
        completed_trades.append(trade)

    return equity_history, completed_trades, capital, initial_capital

def analyze_drawdowns(equity_history):
    """Calculate drawdown statistics"""
    df = pd.DataFrame(equity_history)
    equity = df['equity'].values

    # Running max and drawdown
    running_max = np.maximum.accumulate(equity)
    drawdowns = (equity - running_max) / running_max * 100

    # Find drawdown periods (troughs)
    dd_periods = []
    in_dd = False
    dd_start = 0
    for i in range(len(drawdowns)):
        if drawdowns[i] < 0 and not in_dd:
            in_dd = True
            dd_start = i
        elif drawdowns[i] >= 0 and in_dd:
            in_dd = False
            dd_periods.append(drawdowns[dd_start:i].min())
    if in_dd:
        dd_periods.append(drawdowns[dd_start:].min())

    # Statistics
    max_dd = drawdowns.min()
    negative_dds = drawdowns[drawdowns < 0]

    return {
        'max_dd': max_dd,
        'median_dd': np.median(negative_dds) if len(negative_dds) > 0 else 0,
        'mean_dd': np.mean(negative_dds) if len(negative_dds) > 0 else 0,
        'dd_std': np.std(negative_dds) if len(negative_dds) > 0 else 0,
        'num_periods': len(dd_periods),
        'median_period_dd': statistics.median(dd_periods) if dd_periods else 0,
        'time_in_dd': len(negative_dds) / len(drawdowns) * 100,
        'all_drawdowns': drawdowns,
        'dd_periods': dd_periods
    }

def main():
    print("=" * 70)
    print("DRAWDOWN ANALYSIS: Median DD vs Max DD")
    print("Strategy: ALMA(50) + Stochastic(14,3) + WAE")
    print("21 Pairs (9 Verlustpaare entfernt), 1.5% Risk")
    print("=" * 70)
    print()

    print("Running backtest...")
    equity_history, trades, final_capital, initial_capital = run_backtest()

    total_return = (final_capital / initial_capital - 1) * 100
    print(f"Trades: {len(trades)}")
    print(f"Final Capital: ${final_capital:,.2f}")
    print(f"Total Return: {total_return:.1f}%")
    print()

    # Analyze drawdowns
    stats = analyze_drawdowns(equity_history)

    print("=" * 70)
    print("DRAWDOWN RESULTS")
    print("=" * 70)
    print()

    print("MAIN METRICS:")
    print(f"  Max Drawdown:          {stats['max_dd']:.2f}%")
    print(f"  Median Drawdown:       {stats['median_dd']:.2f}%")
    print(f"  Mean Drawdown:         {stats['mean_dd']:.2f}%")
    print(f"  Drawdown Std Dev:      {stats['dd_std']:.2f}%")
    print()

    print("DRAWDOWN PERIODS:")
    print(f"  Number of DD periods:  {stats['num_periods']}")
    print(f"  Median Period DD:      {stats['median_period_dd']:.2f}%")
    print(f"  Time in Drawdown:      {stats['time_in_dd']:.1f}%")
    print()

    # Percentiles
    negative_dds = stats['all_drawdowns'][stats['all_drawdowns'] < 0]
    if len(negative_dds) > 0:
        print("DRAWDOWN PERCENTILES (when in drawdown):")
        for p in [10, 25, 50, 75, 90, 95, 99]:
            val = np.percentile(negative_dds, 100-p)
            print(f"  {p}% of time DD better than: {val:.2f}%")
        print()

    print("=" * 70)
    print("INTERPRETATION")
    print("=" * 70)
    print()
    print(f"- Max DD ({stats['max_dd']:.1f}%): Worst-case scenario, occurred once")
    print(f"- Median DD ({stats['median_dd']:.1f}%): Typical drawdown level")
    print(f"- The strategy was in drawdown {stats['time_in_dd']:.1f}% of the time")
    print(f"- There were {stats['num_periods']} separate drawdown periods")

if __name__ == "__main__":
    main()
