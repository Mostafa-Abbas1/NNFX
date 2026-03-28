"""
TEST ALLER BASELINES MIT OPTIMIERTEN SETTINGS
=============================================
- 1.5% Risiko pro Trade
- 21 Paare (ohne Verlust-Paare)
- Stochastic C1, WAE Volume, Trailing Stop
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


# Optimierte Settings
EXCLUDED_PAIRS = [
    'USDJPY', 'USDCAD', 'GBPUSD', 'EURCAD', 'AUDCAD',
    'EURUSD', 'GBPCAD', 'CHFJPY', 'EURGBP'
]
RISK_PER_TRADE = 0.015  # 1.5%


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

    def __post_init__(self):
        self.current_sl = self.initial_sl
        self.highest_price = self.entry_price
        self.lowest_price = self.entry_price


def run_baseline_backtest(pairs_data: Dict[str, pd.DataFrame], baseline, baseline_name: str) -> Dict:
    """Backtest mit spezifischer Baseline"""

    sl_atr_mult = 1.5
    partial_trigger_atr = 2.0
    trailing_atr_mult = 2.5
    partial_close_pct = 0.5
    risk_per_trade = RISK_PER_TRADE
    initial_capital = config.INITIAL_CAPITAL

    c1 = CONFIRMATIONS['stochastic'](k_period=14, d_period=3)
    volume = VOLUME_INDICATORS['wae']()

    trades: List[Trade] = []
    equity_curve = []
    capital = initial_capital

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
        for pair, trade in open_trades.items():
            if trade.state == TradeState.PARTIAL_TODAY:
                trade.state = TradeState.PARTIAL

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
                        _close_trade(trade, date, trade.current_sl, "stop_loss", risk_per_trade)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue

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
                else:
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

    if not trades:
        return {"error": "Keine Trades", "baseline": baseline_name}

    # Stats berechnen
    trades_df = pd.DataFrame([{
        'pnl_percent': t.total_pnl_percent * 100,
        'partial_close': t.partial_close_date is not None
    } for t in trades])

    equity_df = pd.DataFrame(equity_curve)
    equity_df['peak'] = equity_df['equity'].cummax()
    equity_df['drawdown'] = (equity_df['equity'] - equity_df['peak']) / equity_df['peak'] * 100

    total_trades = len(trades_df)
    winning = len(trades_df[trades_df['pnl_percent'] > 0])
    win_rate = winning / total_trades * 100

    gross_profit = trades_df[trades_df['pnl_percent'] > 0]['pnl_percent'].sum()
    gross_loss = abs(trades_df[trades_df['pnl_percent'] < 0]['pnl_percent'].sum())
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')

    final_equity = equity_df['equity'].iloc[-1]
    total_return = (final_equity - initial_capital) / initial_capital * 100
    max_dd = equity_df['drawdown'].min()

    years = (equity_df['date'].iloc[-1] - equity_df['date'].iloc[0]).days / 365.25
    cagr = ((final_equity / initial_capital) ** (1 / years) - 1) * 100 if years > 0 else 0

    partial_count = len(trades_df[trades_df['partial_close'] == True])

    return {
        'baseline': baseline_name,
        'total_trades': total_trades,
        'win_rate': win_rate,
        'profit_factor': profit_factor,
        'total_return': total_return,
        'max_drawdown': max_dd,
        'cagr': cagr,
        'final_equity': final_equity,
        'partial_close_rate': partial_count / total_trades * 100
    }


def _close_trade(trade, date, price, reason, risk_per_trade):
    trade.exit_date = date
    trade.exit_price = price
    trade.exit_reason = reason
    trade.state = TradeState.CLOSED
    sl_dist = abs(trade.entry_price - trade.initial_sl)
    price_dist = (price - trade.entry_price) if trade.direction == Signal.LONG else (trade.entry_price - price)
    r_mult = price_dist / sl_dist if sl_dist > 0 else 0
    trade.total_pnl_percent = risk_per_trade * r_mult


def _close_remaining(trade, date, price, reason, risk_per_trade, partial_pct):
    trade.exit_date = date
    trade.exit_price = price
    trade.exit_reason = reason
    trade.state = TradeState.CLOSED
    sl_dist = abs(trade.entry_price - trade.initial_sl)
    price_dist = (price - trade.entry_price) if trade.direction == Signal.LONG else (trade.entry_price - price)
    r_mult = price_dist / sl_dist if sl_dist > 0 else 0
    remaining_risk = risk_per_trade * (1 - partial_pct)
    trade.remaining_pnl_percent = remaining_risk * r_mult
    trade.total_pnl_percent = trade.partial_pnl_percent + trade.remaining_pnl_percent


def main():
    print("\n" + "=" * 100)
    print("  BASELINE VERGLEICH MIT OPTIMIERTEN SETTINGS")
    print("=" * 100)
    print("\n  Fixierte Konfiguration:")
    print("  - C1: Stochastic (K=14, D=3)")
    print("  - Volume: WAE (Waddah Attar)")
    print("  - Risiko: 1.5% pro Trade")
    print("  - Paare: 21 (ohne Verlust-Paare)")
    print("  - Trailing: Partial@2ATR + Trail@2.5ATR")
    print("=" * 100)

    # Daten laden
    print("\n[1/3] Lade Daten...")
    pairs_data = load_all_pairs('data')
    fx_pairs = {k: v for k, v in pairs_data.items()
                if k not in ['BTCUSD', 'ETHUSD', 'BRENTCMDUSD']
                and k not in EXCLUDED_PAIRS}
    for pair in fx_pairs:
        fx_pairs[pair] = filter_date_range(fx_pairs[pair], '2010-01-01', '2025-12-31')
    print(f"    {len(fx_pairs)} Paare geladen")

    # Baselines zu testen
    baseline_configs = [
        ("ALMA (Period 50)", BASELINES['alma'](period=50)),
        ("ALMA (Period 30)", BASELINES['alma'](period=30)),
        ("ALMA (Period 70)", BASELINES['alma'](period=70)),
        ("Kijun-Sen (26)", BASELINES['kijun_sen'](period=26)),
        ("Kijun-Sen (52)", BASELINES['kijun_sen'](period=52)),
        ("HMA (20)", BASELINES['hma'](period=20)),
        ("HMA (50)", BASELINES['hma'](period=50)),
        ("EMA (50)", BASELINES['ema'](period=50)),
        ("EMA (20)", BASELINES['ema'](period=20)),
        ("SMA (50)", BASELINES['sma'](period=50)),
        ("McGinley (14)", BASELINES['mcginley'](period=14)),
    ]

    all_results = []

    print("\n[2/3] Teste Baselines...")
    for name, baseline in baseline_configs:
        print(f"\n    {name}...", end=" ", flush=True)
        start = time.time()

        result = run_baseline_backtest(fx_pairs, baseline, name)
        elapsed = time.time() - start

        if 'error' not in result:
            print(f"{elapsed:.1f}s | {result['total_trades']} trades | "
                  f"{result['win_rate']:.1f}% win | {result['total_return']:.0f}% return | "
                  f"{result['max_drawdown']:.1f}% DD")
            all_results.append(result)
        else:
            print(f"ERROR: {result['error']}")

    # Ergebnisse
    print("\n\n[3/3] Ergebnisse...")

    print("\n" + "=" * 120)
    print("  BASELINE VERGLEICH - DETAILLIERT")
    print("=" * 120)
    print(f"\n  {'Baseline':<22} {'Trades':>8} {'Win%':>8} {'PF':>7} {'Return%':>12} {'CAGR%':>8} {'MaxDD%':>10} {'Partial%':>10}")
    print(f"  {'-'*22} {'-'*8} {'-'*8} {'-'*7} {'-'*12} {'-'*8} {'-'*10} {'-'*10}")

    # Sortiere nach Return
    all_results_sorted = sorted(all_results, key=lambda x: x['total_return'], reverse=True)

    for r in all_results_sorted:
        print(f"  {r['baseline']:<22} {r['total_trades']:>8} {r['win_rate']:>7.1f}% "
              f"{r['profit_factor']:>7.2f} {r['total_return']:>11.0f}% {r['cagr']:>7.1f}% "
              f"{r['max_drawdown']:>9.1f}% {r['partial_close_rate']:>9.1f}%")

    # Top 3
    print("\n" + "=" * 120)
    print("  TOP 3 BASELINES")
    print("=" * 120)

    for i, r in enumerate(all_results_sorted[:3]):
        print(f"""
  #{i+1} {r['baseline']}
      Return:     {r['total_return']:,.0f}%
      CAGR:       {r['cagr']:.1f}%
      Max DD:     {r['max_drawdown']:.1f}%
      Win Rate:   {r['win_rate']:.1f}%
      PF:         {r['profit_factor']:.2f}
      Trades:     {r['total_trades']}
""")

    # Vergleich mit bisheriger bester (ALMA 50)
    alma50 = next((r for r in all_results if r['baseline'] == "ALMA (Period 50)"), None)
    best = all_results_sorted[0]

    if alma50 and best['baseline'] != "ALMA (Period 50)":
        print("\n" + "=" * 120)
        print("  VERGLEICH: ALMA (50) vs. NEUE BESTE")
        print("=" * 120)
        print(f"""
  {'Metrik':<20} {'ALMA (50)':>15} {best['baseline']:>20} {'Differenz':>15}
  {'-'*20} {'-'*15} {'-'*20} {'-'*15}
  {'Return':.<20} {alma50['total_return']:>14.0f}% {best['total_return']:>19.0f}% {best['total_return']-alma50['total_return']:>+14.0f}%
  {'CAGR':.<20} {alma50['cagr']:>14.1f}% {best['cagr']:>19.1f}% {best['cagr']-alma50['cagr']:>+14.1f}%
  {'Max DD':.<20} {alma50['max_drawdown']:>14.1f}% {best['max_drawdown']:>19.1f}% {best['max_drawdown']-alma50['max_drawdown']:>+14.1f}%
  {'Win Rate':.<20} {alma50['win_rate']:>14.1f}% {best['win_rate']:>19.1f}% {best['win_rate']-alma50['win_rate']:>+14.1f}%
  {'Profit Factor':.<20} {alma50['profit_factor']:>15.2f} {best['profit_factor']:>20.2f} {best['profit_factor']-alma50['profit_factor']:>+15.2f}
""")

    # Speichern
    results_df = pd.DataFrame(all_results_sorted)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_df.to_csv(f"results/baseline_comparison_{timestamp}.csv", index=False)
    print(f"\n  Ergebnisse gespeichert: results/baseline_comparison_{timestamp}.csv")

    print("\n" + "=" * 120)
    print("  EMPFEHLUNG")
    print("=" * 120)
    print(f"""
  BESTE BASELINE: {best['baseline']}

  Mit dieser Baseline:
  - Return:     {best['total_return']:,.0f}%
  - CAGR:       {best['cagr']:.1f}% pro Jahr
  - Max DD:     {best['max_drawdown']:.1f}%

  Ziel 60% p.a.: {'ERREICHT!' if best['cagr'] >= 60 else 'Nicht erreicht'}
""")
    print("=" * 120)

    return all_results_sorted


if __name__ == "__main__":
    results = main()
