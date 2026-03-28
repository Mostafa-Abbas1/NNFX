"""
TEST MAX TRADES LIMIT
=====================
Begrenzt die Anzahl gleichzeitig offener Trades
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


EXCLUDED_PAIRS = [
    'USDJPY', 'USDCAD', 'GBPUSD', 'EURCAD', 'AUDCAD',
    'EURUSD', 'GBPCAD', 'CHFJPY', 'EURGBP'
]
RISK_PER_TRADE = 0.015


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


def run_backtest_with_max_trades(
    pairs_data: Dict[str, pd.DataFrame],
    max_trades: Optional[int] = None
) -> Dict:
    """
    Backtest mit optionalem Max Trades Limit
    """

    sl_atr_mult = 1.5
    partial_trigger_atr = 2.0
    trailing_atr_mult = 2.5
    partial_close_pct = 0.5
    risk_per_trade = RISK_PER_TRADE
    initial_capital = config.INITIAL_CAPITAL

    baseline = BASELINES['alma'](period=50)
    c1 = CONFIRMATIONS['stochastic'](k_period=14, d_period=3)
    volume = VOLUME_INDICATORS['wae']()

    trades: List[Trade] = []
    equity_curve = []
    capital = initial_capital

    # Stats
    trades_blocked = 0
    signals_generated = 0
    max_concurrent = 0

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

        # Track max concurrent
        max_concurrent = max(max_concurrent, len(open_trades))

        # 1. Bestehende Trades verwalten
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

            signals_generated += 1

            # Prüfe Max Trades Limit
            if max_trades is not None and len(open_trades) >= max_trades:
                trades_blocked += 1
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

    # Offene Trades schließen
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
        return {"error": "Keine Trades", "max_trades": max_trades}

    # Stats berechnen
    trades_df = pd.DataFrame([{
        'pnl_percent': t.total_pnl_percent * 100,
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

    return {
        'max_trades_limit': max_trades if max_trades else "Unbegrenzt",
        'total_trades': total_trades,
        'signals_generated': signals_generated,
        'trades_blocked': trades_blocked,
        'blocked_pct': trades_blocked / signals_generated * 100 if signals_generated > 0 else 0,
        'max_concurrent': max_concurrent,
        'win_rate': win_rate,
        'profit_factor': profit_factor,
        'total_return': total_return,
        'max_drawdown': max_dd,
        'cagr': cagr,
        'final_equity': final_equity,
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
    print("  MAX TRADES LIMIT TEST")
    print("=" * 100)
    print("""
  WIE FUNKTIONIERT DAS LIMIT?
  ---------------------------
  1. Zähle aktuell offene Trades
  2. Wenn offene Trades >= Limit: Keine neuen Trades
  3. Wenn offene Trades < Limit: Neue Trades erlaubt
  4. Bestehende Trades werden IMMER normal verwaltet

  ZIEL: Weniger gleichzeitige Positionen = Geringeres Korrelationsrisiko
""")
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

    # Limits zu testen
    limit_configs = [
        None,    # Kein Limit (Baseline)
        5,
        10,
        15,
        20,
    ]

    all_results = []

    print("\n[2/3] Teste Limit-Varianten...")
    for limit in limit_configs:
        name = f"Max {limit}" if limit else "Unbegrenzt"
        print(f"\n    {name}...", end=" ", flush=True)
        start = time.time()

        result = run_backtest_with_max_trades(fx_pairs, limit)
        elapsed = time.time() - start

        if 'error' not in result:
            print(f"{elapsed:.1f}s | {result['total_trades']} trades | "
                  f"{result['trades_blocked']} blocked | "
                  f"{result['total_return']:.0f}% return | "
                  f"{result['max_drawdown']:.1f}% DD")
            all_results.append(result)
        else:
            print(f"ERROR: {result['error']}")

    # Ergebnisse
    print("\n\n[3/3] Ergebnisse...")

    print("\n" + "=" * 140)
    print("  MAX TRADES LIMIT VERGLEICH")
    print("=" * 140)
    print(f"\n  {'Limit':<12} {'Trades':>8} {'Blocked':>10} {'Block%':>8} {'MaxConc':>10} {'Win%':>8} {'Return%':>12} {'CAGR%':>8} {'MaxDD%':>10} {'PF':>7}")
    print(f"  {'-'*12} {'-'*8} {'-'*10} {'-'*8} {'-'*10} {'-'*8} {'-'*12} {'-'*8} {'-'*10} {'-'*7}")

    baseline_result = all_results[0]

    for r in all_results:
        limit_name = str(r['max_trades_limit'])
        print(f"  {limit_name:<12} {r['total_trades']:>8} {r['trades_blocked']:>10} "
              f"{r['blocked_pct']:>7.1f}% {r['max_concurrent']:>10} {r['win_rate']:>7.1f}% "
              f"{r['total_return']:>11.0f}% {r['cagr']:>7.1f}% "
              f"{r['max_drawdown']:>9.1f}% {r['profit_factor']:>7.2f}")

    # Vergleich
    print("\n" + "=" * 140)
    print("  VERGLEICH: MIT LIMIT vs. OHNE LIMIT")
    print("=" * 140)

    print(f"\n  {'Limit':<12} {'DD Änderung':>15} {'Return Änderung':>18} {'CAGR Änderung':>15} {'Trade Reduktion':>18}")
    print(f"  {'-'*12} {'-'*15} {'-'*18} {'-'*15} {'-'*18}")

    for r in all_results[1:]:
        dd_change = r['max_drawdown'] - baseline_result['max_drawdown']
        return_change = r['total_return'] - baseline_result['total_return']
        cagr_change = r['cagr'] - baseline_result['cagr']
        trade_reduction = baseline_result['total_trades'] - r['total_trades']

        print(f"  Max {r['max_trades_limit']:<7} {dd_change:>+14.1f}% {return_change:>+17.0f}% "
              f"{cagr_change:>+14.1f}% {trade_reduction:>+17}")

    # Detailanalyse für Max 15
    max15 = next((r for r in all_results if r['max_trades_limit'] == 15), None)

    print("\n" + "=" * 140)
    print("  DETAILANALYSE: MAX 15 TRADES")
    print("=" * 140)

    if max15:
        print(f"""
  OHNE LIMIT (Baseline):
  ----------------------
  Return:           {baseline_result['total_return']:,.0f}%
  CAGR:             {baseline_result['cagr']:.1f}%
  Max Drawdown:     {baseline_result['max_drawdown']:.1f}%
  Total Trades:     {baseline_result['total_trades']}
  Max gleichzeitig: {baseline_result['max_concurrent']}

  MIT MAX 15 TRADES:
  ------------------
  Return:           {max15['total_return']:,.0f}% ({max15['total_return'] - baseline_result['total_return']:+,.0f}%)
  CAGR:             {max15['cagr']:.1f}% ({max15['cagr'] - baseline_result['cagr']:+.1f}%)
  Max Drawdown:     {max15['max_drawdown']:.1f}% ({max15['max_drawdown'] - baseline_result['max_drawdown']:+.1f}%)
  Total Trades:     {max15['total_trades']} ({max15['trades_blocked']} blockiert)
  Max gleichzeitig: {max15['max_concurrent']}
  Win Rate:         {max15['win_rate']:.1f}%
  Profit Factor:    {max15['profit_factor']:.2f}

  VERÄNDERUNGEN:
  --------------
  Drawdown:         {max15['max_drawdown'] - baseline_result['max_drawdown']:+.1f}% {'VERBESSERT' if max15['max_drawdown'] > baseline_result['max_drawdown'] else 'VERSCHLECHTERT'}
  Return:           {(max15['total_return'] - baseline_result['total_return']) / baseline_result['total_return'] * 100:+.1f}%
  Trades blockiert: {max15['blocked_pct']:.1f}%
""")

    # Speichern
    results_df = pd.DataFrame(all_results)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_df.to_csv(f"results/max_trades_comparison_{timestamp}.csv", index=False)
    print(f"  Ergebnisse gespeichert: results/max_trades_comparison_{timestamp}.csv")

    # Empfehlung
    print("\n" + "=" * 140)
    print("  EMPFEHLUNG")
    print("=" * 140)

    # Finde beste Balance
    best = None
    best_score = -float('inf')

    for r in all_results[1:]:
        dd_improvement = r['max_drawdown'] - baseline_result['max_drawdown']
        return_retention = r['total_return'] / baseline_result['total_return'] * 100

        # Score: DD Verbesserung + Return Retention
        score = dd_improvement * 2 + return_retention * 0.5

        if score > best_score:
            best_score = score
            best = r

    if best:
        print(f"""
  BESTE OPTION: Max {best['max_trades_limit']} Trades

  - Drawdown:    {baseline_result['max_drawdown']:.1f}% -> {best['max_drawdown']:.1f}% ({best['max_drawdown'] - baseline_result['max_drawdown']:+.1f}%)
  - Return:      {baseline_result['total_return']:,.0f}% -> {best['total_return']:,.0f}% ({best['total_return'] / baseline_result['total_return'] * 100:.0f}% behalten)
  - CAGR:        {baseline_result['cagr']:.1f}% -> {best['cagr']:.1f}%
  - Blockiert:   {best['blocked_pct']:.1f}% der Signale

  Ziel 60% p.a.: {'ERREICHT!' if best['cagr'] >= 60 else 'Nicht erreicht'}
""")

    print("=" * 140)

    return all_results


if __name__ == "__main__":
    results = main()
