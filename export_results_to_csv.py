"""
EXPORT BACKTEST RESULTS TO CSV
==============================
Exportiert alle Backtest-Ergebnisse in CSV-Dateien
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np
from datetime import datetime
import os

from data.loader import load_all_pairs, filter_date_range
from indicators.base import Signal, calculate_atr
from indicators.baselines import BASELINES
from indicators.confirmations import CONFIRMATIONS
from indicators.volume import VOLUME_INDICATORS
from current_strategy_summary import run_strategy_backtest, STRATEGY_CONFIG
import config


def create_results_folder():
    """Create results folder if it doesn't exist"""
    results_path = Path(__file__).parent / 'results' / 'standard_strategy'
    results_path.mkdir(parents=True, exist_ok=True)
    return results_path


def export_all_results():
    """Run backtest and export all results to CSV files"""

    cfg = STRATEGY_CONFIG
    results_path = create_results_folder()

    print("=" * 80)
    print("  BACKTEST ERGEBNISSE EXPORT")
    print("=" * 80)

    # Load data
    print("\n1. Lade Daten...")
    pairs_data = load_all_pairs('data')

    fx_pairs = {k: v for k, v in pairs_data.items()
                if k not in ['BTCUSD', 'ETHUSD', 'BRENTCMDUSD']
                and k not in cfg['excluded_pairs']}

    for pair in fx_pairs:
        fx_pairs[pair] = filter_date_range(fx_pairs[pair], '2010-01-01', '2025-12-31')

    print(f"   {len(fx_pairs)} Paare geladen")

    # Run backtest
    print("\n2. Fuehre Backtest durch...")
    trades, equity_curve, final_capital = run_strategy_backtest(fx_pairs)

    initial_capital = config.INITIAL_CAPITAL

    # =========================================================================
    # 1. EXPORT ALL TRADES
    # =========================================================================
    print("\n3. Exportiere Trades...")

    trades_data = []
    for t in trades:
        trades_data.append({
            'Pair': t.pair,
            'Direction': t.direction.name,
            'Entry_Date': t.entry_date.strftime('%Y-%m-%d'),
            'Exit_Date': t.exit_date.strftime('%Y-%m-%d') if t.exit_date else '',
            'Entry_Price': round(t.entry_price, 5),
            'Exit_Price': round(t.exit_price, 5) if t.exit_price else '',
            'Initial_SL': round(t.initial_sl, 5),
            'ATR_at_Entry': round(t.atr_at_entry, 5),
            'Exit_Reason': t.exit_reason or '',
            'Partial_PnL_Pct': round(t.partial_pnl_percent * 100, 4),
            'Total_PnL_Pct': round(t.total_pnl_percent * 100, 4),
            'R_Multiple': round(t.r_multiple, 4),
            'Holding_Days': t.holding_days
        })

    trades_df = pd.DataFrame(trades_data)
    trades_df.to_csv(results_path / 'all_trades.csv', index=False)
    print(f"   -> all_trades.csv ({len(trades_df)} Trades)")

    # =========================================================================
    # 2. EXPORT YEARLY RESULTS
    # =========================================================================
    print("\n4. Exportiere jaehrliche Ergebnisse...")

    trades_df['Year'] = pd.to_datetime(trades_df['Exit_Date']).dt.year

    yearly_data = []
    for year in sorted(trades_df['Year'].unique()):
        year_trades = trades_df[trades_df['Year'] == year]
        wins = len(year_trades[year_trades['Total_PnL_Pct'] > 0])
        losses = len(year_trades[year_trades['Total_PnL_Pct'] < 0])
        breakeven = len(year_trades[year_trades['Total_PnL_Pct'] == 0])

        yearly_data.append({
            'Year': int(year),
            'Total_Trades': len(year_trades),
            'Wins': wins,
            'Losses': losses,
            'Breakeven': breakeven,
            'Win_Rate_Pct': round(wins / len(year_trades) * 100, 2),
            'Total_PnL_Pct': round(year_trades['Total_PnL_Pct'].sum(), 2),
            'Avg_PnL_Pct': round(year_trades['Total_PnL_Pct'].mean(), 4),
            'Avg_R': round(year_trades['R_Multiple'].mean(), 4),
            'Avg_Holding_Days': round(year_trades['Holding_Days'].mean(), 1),
            'Long_Trades': len(year_trades[year_trades['Direction'] == 'LONG']),
            'Short_Trades': len(year_trades[year_trades['Direction'] == 'SHORT'])
        })

    yearly_df = pd.DataFrame(yearly_data)
    yearly_df.to_csv(results_path / 'yearly_results.csv', index=False)
    print(f"   -> yearly_results.csv ({len(yearly_df)} Jahre)")

    # =========================================================================
    # 3. EXPORT PAIR STATISTICS
    # =========================================================================
    print("\n5. Exportiere Paar-Statistiken...")

    pair_stats = []
    for pair in sorted(trades_df['Pair'].unique()):
        pair_trades = trades_df[trades_df['Pair'] == pair]
        wins = len(pair_trades[pair_trades['Total_PnL_Pct'] > 0])
        losses = len(pair_trades[pair_trades['Total_PnL_Pct'] < 0])

        long_trades = pair_trades[pair_trades['Direction'] == 'LONG']
        short_trades = pair_trades[pair_trades['Direction'] == 'SHORT']

        pair_stats.append({
            'Pair': pair,
            'Total_Trades': len(pair_trades),
            'Wins': wins,
            'Losses': losses,
            'Win_Rate_Pct': round(wins / len(pair_trades) * 100, 2) if len(pair_trades) > 0 else 0,
            'Total_PnL_Pct': round(pair_trades['Total_PnL_Pct'].sum(), 2),
            'Avg_PnL_Pct': round(pair_trades['Total_PnL_Pct'].mean(), 4),
            'Avg_R': round(pair_trades['R_Multiple'].mean(), 4),
            'Avg_Holding_Days': round(pair_trades['Holding_Days'].mean(), 1),
            'Long_Trades': len(long_trades),
            'Long_PnL_Pct': round(long_trades['Total_PnL_Pct'].sum(), 2) if len(long_trades) > 0 else 0,
            'Short_Trades': len(short_trades),
            'Short_PnL_Pct': round(short_trades['Total_PnL_Pct'].sum(), 2) if len(short_trades) > 0 else 0
        })

    pair_stats_df = pd.DataFrame(pair_stats)
    pair_stats_df = pair_stats_df.sort_values('Total_PnL_Pct', ascending=False)
    pair_stats_df.to_csv(results_path / 'pair_statistics.csv', index=False)
    print(f"   -> pair_statistics.csv ({len(pair_stats_df)} Paare)")

    # =========================================================================
    # 3b. EXPORT PAIR YEARLY RETURNS
    # =========================================================================
    print("\n5b. Exportiere Paar-Jaehrliche Returns...")

    pair_yearly_data = []
    all_pairs = sorted(trades_df['Pair'].unique())
    all_years = sorted(trades_df['Year'].unique())

    for pair in all_pairs:
        pair_trades = trades_df[trades_df['Pair'] == pair]
        row = {'Pair': pair}
        total_pnl = 0
        for year in all_years:
            year_pair_trades = pair_trades[pair_trades['Year'] == year]
            year_pnl = round(year_pair_trades['Total_PnL_Pct'].sum(), 2) if len(year_pair_trades) > 0 else 0.0
            row[str(int(year))] = year_pnl
            total_pnl += year_pnl
        row['Total'] = round(total_pnl, 2)
        pair_yearly_data.append(row)

    pair_yearly_df = pd.DataFrame(pair_yearly_data)
    pair_yearly_df = pair_yearly_df.sort_values('Total', ascending=False)
    pair_yearly_df.to_csv(results_path / 'pair_yearly_returns.csv', index=False)
    print(f"   -> pair_yearly_returns.csv ({len(pair_yearly_df)} Paare x {len(all_years)} Jahre)")

    # =========================================================================
    # 4. EXPORT EQUITY CURVE
    # =========================================================================
    print("\n6. Exportiere Equity Curve...")

    equity_df = pd.DataFrame(equity_curve)
    equity_df['Date'] = equity_df['date'].apply(lambda x: x.strftime('%Y-%m-%d'))
    equity_df['Equity'] = equity_df['equity'].round(2)
    equity_df['Peak'] = equity_df['Equity'].cummax()
    equity_df['Drawdown_Pct'] = ((equity_df['Equity'] - equity_df['Peak']) / equity_df['Peak'] * 100).round(4)
    equity_df['Return_Pct'] = ((equity_df['Equity'] - initial_capital) / initial_capital * 100).round(4)

    equity_export = equity_df[['Date', 'Equity', 'Peak', 'Drawdown_Pct', 'Return_Pct']]
    equity_export.to_csv(results_path / 'equity_curve.csv', index=False)
    print(f"   -> equity_curve.csv ({len(equity_export)} Datenpunkte)")

    # =========================================================================
    # 5. EXPORT MONTHLY RESULTS
    # =========================================================================
    print("\n7. Exportiere monatliche Ergebnisse...")

    trades_df['Month'] = pd.to_datetime(trades_df['Exit_Date']).dt.to_period('M')

    monthly_data = []
    for month in sorted(trades_df['Month'].unique()):
        month_trades = trades_df[trades_df['Month'] == month]
        wins = len(month_trades[month_trades['Total_PnL_Pct'] > 0])

        monthly_data.append({
            'Month': str(month),
            'Total_Trades': len(month_trades),
            'Wins': wins,
            'Losses': len(month_trades) - wins,
            'Win_Rate_Pct': round(wins / len(month_trades) * 100, 2) if len(month_trades) > 0 else 0,
            'Total_PnL_Pct': round(month_trades['Total_PnL_Pct'].sum(), 2),
            'Avg_PnL_Pct': round(month_trades['Total_PnL_Pct'].mean(), 4)
        })

    monthly_df = pd.DataFrame(monthly_data)
    monthly_df.to_csv(results_path / 'monthly_results.csv', index=False)
    print(f"   -> monthly_results.csv ({len(monthly_df)} Monate)")

    # =========================================================================
    # 6. EXPORT EXIT REASON STATISTICS
    # =========================================================================
    print("\n8. Exportiere Exit-Grund Statistiken...")

    exit_stats = []
    for reason in trades_df['Exit_Reason'].unique():
        reason_trades = trades_df[trades_df['Exit_Reason'] == reason]
        wins = len(reason_trades[reason_trades['Total_PnL_Pct'] > 0])

        exit_stats.append({
            'Exit_Reason': reason,
            'Count': len(reason_trades),
            'Percentage': round(len(reason_trades) / len(trades_df) * 100, 2),
            'Wins': wins,
            'Win_Rate_Pct': round(wins / len(reason_trades) * 100, 2),
            'Total_PnL_Pct': round(reason_trades['Total_PnL_Pct'].sum(), 2),
            'Avg_PnL_Pct': round(reason_trades['Total_PnL_Pct'].mean(), 4)
        })

    exit_stats_df = pd.DataFrame(exit_stats)
    exit_stats_df.to_csv(results_path / 'exit_statistics.csv', index=False)
    print(f"   -> exit_statistics.csv")

    # =========================================================================
    # 7. EXPORT SUMMARY STATISTICS
    # =========================================================================
    print("\n9. Exportiere Zusammenfassung...")

    # Calculate all summary stats
    total_trades = len(trades_df)
    wins = len(trades_df[trades_df['Total_PnL_Pct'] > 0])
    losses = len(trades_df[trades_df['Total_PnL_Pct'] < 0])
    breakeven = len(trades_df[trades_df['Total_PnL_Pct'] == 0])

    total_return = (final_capital - initial_capital) / initial_capital * 100
    years = (equity_df['date'].iloc[-1] - equity_df['date'].iloc[0]).days / 365.25
    cagr = ((final_capital / initial_capital) ** (1 / years) - 1) * 100

    max_dd = equity_df['Drawdown_Pct'].min()
    neg_dds = equity_df['Drawdown_Pct'][equity_df['Drawdown_Pct'] < 0]
    median_dd = neg_dds.median() if len(neg_dds) > 0 else 0

    gross_profit = trades_df[trades_df['Total_PnL_Pct'] > 0]['Total_PnL_Pct'].sum()
    gross_loss = abs(trades_df[trades_df['Total_PnL_Pct'] < 0]['Total_PnL_Pct'].sum())
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')

    long_trades = trades_df[trades_df['Direction'] == 'LONG']
    short_trades = trades_df[trades_df['Direction'] == 'SHORT']

    # Time in drawdown
    in_dd = len(equity_df[equity_df['Drawdown_Pct'] < 0])
    time_in_dd = in_dd / len(equity_df) * 100

    summary_data = [
        {'Metric': 'Start_Date', 'Value': equity_df['Date'].iloc[0]},
        {'Metric': 'End_Date', 'Value': equity_df['Date'].iloc[-1]},
        {'Metric': 'Years', 'Value': round(years, 2)},
        {'Metric': 'Initial_Capital', 'Value': initial_capital},
        {'Metric': 'Final_Capital', 'Value': round(final_capital, 2)},
        {'Metric': 'Total_Return_Pct', 'Value': round(total_return, 2)},
        {'Metric': 'CAGR_Pct', 'Value': round(cagr, 2)},
        {'Metric': 'Max_Drawdown_Pct', 'Value': round(max_dd, 2)},
        {'Metric': 'Median_Drawdown_Pct', 'Value': round(median_dd, 2)},
        {'Metric': 'Time_in_Drawdown_Pct', 'Value': round(time_in_dd, 2)},
        {'Metric': 'Profit_Factor', 'Value': round(profit_factor, 2)},
        {'Metric': 'Total_Trades', 'Value': total_trades},
        {'Metric': 'Wins', 'Value': wins},
        {'Metric': 'Losses', 'Value': losses},
        {'Metric': 'Breakeven', 'Value': breakeven},
        {'Metric': 'Win_Rate_Pct', 'Value': round(wins / total_trades * 100, 2)},
        {'Metric': 'Avg_PnL_Pct', 'Value': round(trades_df['Total_PnL_Pct'].mean(), 4)},
        {'Metric': 'Avg_R_Multiple', 'Value': round(trades_df['R_Multiple'].mean(), 4)},
        {'Metric': 'Avg_Holding_Days', 'Value': round(trades_df['Holding_Days'].mean(), 1)},
        {'Metric': 'Long_Trades', 'Value': len(long_trades)},
        {'Metric': 'Long_Win_Rate_Pct', 'Value': round(len(long_trades[long_trades['Total_PnL_Pct'] > 0]) / len(long_trades) * 100, 2)},
        {'Metric': 'Long_Total_PnL_Pct', 'Value': round(long_trades['Total_PnL_Pct'].sum(), 2)},
        {'Metric': 'Short_Trades', 'Value': len(short_trades)},
        {'Metric': 'Short_Win_Rate_Pct', 'Value': round(len(short_trades[short_trades['Total_PnL_Pct'] > 0]) / len(short_trades) * 100, 2)},
        {'Metric': 'Short_Total_PnL_Pct', 'Value': round(short_trades['Total_PnL_Pct'].sum(), 2)},
        {'Metric': 'Gross_Profit_Pct', 'Value': round(gross_profit, 2)},
        {'Metric': 'Gross_Loss_Pct', 'Value': round(-gross_loss, 2)},
        {'Metric': 'Avg_Win_Pct', 'Value': round(trades_df[trades_df['Total_PnL_Pct'] > 0]['Total_PnL_Pct'].mean(), 4)},
        {'Metric': 'Avg_Loss_Pct', 'Value': round(trades_df[trades_df['Total_PnL_Pct'] < 0]['Total_PnL_Pct'].mean(), 4)},
        {'Metric': 'Best_Trade_Pct', 'Value': round(trades_df['Total_PnL_Pct'].max(), 4)},
        {'Metric': 'Worst_Trade_Pct', 'Value': round(trades_df['Total_PnL_Pct'].min(), 4)},
        {'Metric': 'Trades_Per_Year', 'Value': round(total_trades / years, 1)},
        {'Metric': 'Active_Pairs', 'Value': len(trades_df['Pair'].unique())},
    ]

    # Add strategy config
    summary_data.extend([
        {'Metric': '---', 'Value': '---'},
        {'Metric': 'STRATEGY_CONFIG', 'Value': '---'},
        {'Metric': 'Baseline', 'Value': f"{cfg['baseline']['name']} (Period: {cfg['baseline']['period']})"},
        {'Metric': 'C1', 'Value': f"{cfg['c1']['name']} (K: {cfg['c1']['k_period']}, D: {cfg['c1']['d_period']})"},
        {'Metric': 'C2', 'Value': 'None'},
        {'Metric': 'Volume', 'Value': cfg['volume']['name']},
        {'Metric': 'Exit', 'Value': 'None (Trailing only)'},
        {'Metric': 'Max_Baseline_Distance_ATR', 'Value': cfg['max_baseline_distance_atr']},
        {'Metric': 'Skip_Friday_Signals', 'Value': cfg.get('skip_friday_signals', False)},
        {'Metric': 'Risk_Per_Trade_Pct', 'Value': cfg['risk_per_trade'] * 100},
        {'Metric': 'SL_ATR', 'Value': cfg['sl_atr']},
        {'Metric': 'Partial_TP_ATR', 'Value': cfg['partial_tp_atr']},
        {'Metric': 'Trailing_SL_ATR', 'Value': cfg['trailing_sl_atr']},
        {'Metric': 'Excluded_Pairs', 'Value': ', '.join(cfg['excluded_pairs'])},
    ])

    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv(results_path / 'summary.csv', index=False)
    print(f"   -> summary.csv")

    # =========================================================================
    # 8. EXPORT DIRECTION BREAKDOWN
    # =========================================================================
    print("\n10. Exportiere Long/Short Analyse...")

    direction_data = []
    for direction in ['LONG', 'SHORT']:
        dir_trades = trades_df[trades_df['Direction'] == direction]
        wins = len(dir_trades[dir_trades['Total_PnL_Pct'] > 0])

        direction_data.append({
            'Direction': direction,
            'Total_Trades': len(dir_trades),
            'Wins': wins,
            'Losses': len(dir_trades) - wins,
            'Win_Rate_Pct': round(wins / len(dir_trades) * 100, 2),
            'Total_PnL_Pct': round(dir_trades['Total_PnL_Pct'].sum(), 2),
            'Avg_PnL_Pct': round(dir_trades['Total_PnL_Pct'].mean(), 4),
            'Avg_R': round(dir_trades['R_Multiple'].mean(), 4),
            'Avg_Holding_Days': round(dir_trades['Holding_Days'].mean(), 1),
            'Best_Trade_Pct': round(dir_trades['Total_PnL_Pct'].max(), 4),
            'Worst_Trade_Pct': round(dir_trades['Total_PnL_Pct'].min(), 4)
        })

    direction_df = pd.DataFrame(direction_data)
    direction_df.to_csv(results_path / 'direction_analysis.csv', index=False)
    print(f"   -> direction_analysis.csv")

    # =========================================================================
    # 9. EXPORT DAY OF WEEK ANALYSIS
    # =========================================================================
    print("\n11. Exportiere Wochentag-Analyse...")

    # Add day of week to trades
    trades_df['Entry_Day'] = pd.to_datetime(trades_df['Entry_Date']).dt.dayofweek
    trades_df['Entry_Day_Name'] = pd.to_datetime(trades_df['Entry_Date']).dt.day_name()

    # Day of week summary
    day_names = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    day_data = []

    for day_num, day_name in enumerate(day_names):
        day_trades = trades_df[trades_df['Entry_Day'] == day_num]
        if len(day_trades) == 0:
            continue

        wins = len(day_trades[day_trades['Total_PnL_Pct'] > 0])
        losses = len(day_trades[day_trades['Total_PnL_Pct'] < 0])

        day_data.append({
            'Day': day_name,
            'Day_Num': day_num,
            'Total_Trades': len(day_trades),
            'Wins': wins,
            'Losses': losses,
            'Win_Rate_Pct': round(wins / len(day_trades) * 100, 2) if len(day_trades) > 0 else 0,
            'Total_PnL_Pct': round(day_trades['Total_PnL_Pct'].sum(), 2),
            'Avg_PnL_Pct': round(day_trades['Total_PnL_Pct'].mean(), 4),
            'Avg_R': round(day_trades['R_Multiple'].mean(), 4),
            'Best_Trade_Pct': round(day_trades['Total_PnL_Pct'].max(), 4),
            'Worst_Trade_Pct': round(day_trades['Total_PnL_Pct'].min(), 4),
            'Long_Trades': len(day_trades[day_trades['Direction'] == 'LONG']),
            'Short_Trades': len(day_trades[day_trades['Direction'] == 'SHORT'])
        })

    day_df = pd.DataFrame(day_data)
    day_df.to_csv(results_path / 'day_of_week_analysis.csv', index=False)
    print(f"   -> day_of_week_analysis.csv")

    # Also export all trades with day info
    trades_with_day = trades_df[['Pair', 'Direction', 'Entry_Date', 'Entry_Day_Name', 'Exit_Date',
                                  'Total_PnL_Pct', 'R_Multiple', 'Holding_Days', 'Exit_Reason']].copy()
    trades_with_day.to_csv(results_path / 'trades_by_day.csv', index=False)
    print(f"   -> trades_by_day.csv ({len(trades_with_day)} Trades mit Wochentag)")

    # =========================================================================
    # FINAL SUMMARY
    # =========================================================================
    print("\n" + "=" * 80)
    print("  EXPORT ABGESCHLOSSEN")
    print("=" * 80)
    print(f"\n  Alle Dateien gespeichert in: {results_path}")
    print("\n  Exportierte Dateien:")
    print("    - all_trades.csv          : Alle einzelnen Trades")
    print("    - yearly_results.csv      : Jaehrliche Performance")
    print("    - monthly_results.csv     : Monatliche Performance")
    print("    - pair_statistics.csv     : Statistiken pro Paar")
    print("    - pair_yearly_returns.csv : Return pro Paar pro Jahr")
    print("    - equity_curve.csv        : Equity-Kurve mit Drawdown")
    print("    - exit_statistics.csv     : Exit-Grund Statistiken")
    print("    - direction_analysis.csv  : Long/Short Analyse")
    print("    - day_of_week_analysis.csv: Wochentag-Statistiken")
    print("    - trades_by_day.csv       : Alle Trades mit Wochentag")
    print("    - summary.csv             : Gesamt-Zusammenfassung")

    print(f"\n  KEY METRICS:")
    print(f"    Total Return:   {total_return:,.1f}%")
    print(f"    CAGR:           {cagr:.1f}%")
    print(f"    Max Drawdown:   {max_dd:.1f}%")
    print(f"    Profit Factor:  {profit_factor:.2f}")
    print(f"    Total Trades:   {total_trades}")
    print(f"    Win Rate:       {wins/total_trades*100:.1f}%")
    print("=" * 80)


if __name__ == "__main__":
    export_all_results()
