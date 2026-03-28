"""
WÄHRUNGS-KORRELATIONSFILTER TEST
================================
Verschiedene Filter-Varianten um Währungsexposure zu begrenzen

KONZEPTE:
---------
1. MAX PRO WÄHRUNG: Max N Trades pro Währung (z.B. max 2 mit EUR)

2. GLEICHE RICHTUNG: Blockiere wenn gleiche Währung in gleicher Richtung
   - LONG EURUSD = Long EUR, Short USD
   - LONG EURJPY = Long EUR, Short JPY
   -> Beide Long EUR = blockieren

3. NETTO EXPOSURE: Berechne Netto-Exposure pro Währung
   - LONG EURUSD = EUR +1, USD -1
   - SHORT EURJPY = EUR -1, JPY +1
   -> EUR netto = 0, ok
"""

import sys
import time
from pathlib import Path
from datetime import datetime
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Set, Tuple
from dataclasses import dataclass, field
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
    base_currency: str = ""
    quote_currency: str = ""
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
        # Parse currencies from pair
        if len(self.pair) == 6:
            self.base_currency = self.pair[:3]
            self.quote_currency = self.pair[3:]
        elif self.pair in ['XAUUSD', 'XAGUSD']:
            self.base_currency = self.pair[:3]
            self.quote_currency = 'USD'


class CurrencyCorrelationFilter:
    """Filter basierend auf Währungsexposure"""

    def __init__(self, filter_type: str, max_per_currency: int = 2, max_net_exposure: int = 2):
        """
        filter_type: 'max_per_currency', 'same_direction', 'net_exposure', 'combined'
        max_per_currency: Max Trades pro Währung
        max_net_exposure: Max Netto-Exposure pro Währung
        """
        self.filter_type = filter_type
        self.max_per_currency = max_per_currency
        self.max_net_exposure = max_net_exposure
        self.blocked_count = 0

    def get_currency_exposure(self, open_trades: Dict[str, 'Trade']) -> Dict[str, Dict]:
        """Berechne aktuelle Währungsexposure"""
        exposure = defaultdict(lambda: {'count': 0, 'long': 0, 'short': 0, 'net': 0})

        for pair, trade in open_trades.items():
            base = trade.base_currency
            quote = trade.quote_currency

            if trade.direction == Signal.LONG:
                # Long pair = Long base, Short quote
                exposure[base]['long'] += 1
                exposure[base]['net'] += 1
                exposure[quote]['short'] += 1
                exposure[quote]['net'] -= 1
            else:
                # Short pair = Short base, Long quote
                exposure[base]['short'] += 1
                exposure[base]['net'] -= 1
                exposure[quote]['long'] += 1
                exposure[quote]['net'] += 1

            exposure[base]['count'] += 1
            exposure[quote]['count'] += 1

        return dict(exposure)

    def allow_trade(self, new_trade: 'Trade', open_trades: Dict[str, 'Trade']) -> bool:
        """Prüfe ob neuer Trade erlaubt ist"""
        exposure = self.get_currency_exposure(open_trades)

        base = new_trade.base_currency
        quote = new_trade.quote_currency

        if self.filter_type == 'max_per_currency':
            # Max N Trades pro Währung
            base_count = exposure.get(base, {}).get('count', 0)
            quote_count = exposure.get(quote, {}).get('count', 0)

            if base_count >= self.max_per_currency or quote_count >= self.max_per_currency:
                self.blocked_count += 1
                return False
            return True

        elif self.filter_type == 'same_direction':
            # Blockiere wenn gleiche Währung in gleicher Richtung
            if new_trade.direction == Signal.LONG:
                # Long pair = Long base, Short quote
                # Blockiere wenn base schon long oder quote schon short
                if exposure.get(base, {}).get('long', 0) > 0:
                    self.blocked_count += 1
                    return False
                if exposure.get(quote, {}).get('short', 0) > 0:
                    self.blocked_count += 1
                    return False
            else:
                # Short pair = Short base, Long quote
                if exposure.get(base, {}).get('short', 0) > 0:
                    self.blocked_count += 1
                    return False
                if exposure.get(quote, {}).get('long', 0) > 0:
                    self.blocked_count += 1
                    return False
            return True

        elif self.filter_type == 'net_exposure':
            # Max Netto-Exposure pro Währung
            if new_trade.direction == Signal.LONG:
                new_base_net = exposure.get(base, {}).get('net', 0) + 1
                new_quote_net = exposure.get(quote, {}).get('net', 0) - 1
            else:
                new_base_net = exposure.get(base, {}).get('net', 0) - 1
                new_quote_net = exposure.get(quote, {}).get('net', 0) + 1

            if abs(new_base_net) > self.max_net_exposure or abs(new_quote_net) > self.max_net_exposure:
                self.blocked_count += 1
                return False
            return True

        elif self.filter_type == 'combined':
            # Kombination: Max pro Währung UND Net Exposure
            base_count = exposure.get(base, {}).get('count', 0)
            quote_count = exposure.get(quote, {}).get('count', 0)

            if base_count >= self.max_per_currency or quote_count >= self.max_per_currency:
                self.blocked_count += 1
                return False

            if new_trade.direction == Signal.LONG:
                new_base_net = exposure.get(base, {}).get('net', 0) + 1
                new_quote_net = exposure.get(quote, {}).get('net', 0) - 1
            else:
                new_base_net = exposure.get(base, {}).get('net', 0) - 1
                new_quote_net = exposure.get(quote, {}).get('net', 0) + 1

            if abs(new_base_net) > self.max_net_exposure or abs(new_quote_net) > self.max_net_exposure:
                self.blocked_count += 1
                return False

            return True

        return True  # Default: erlauben


def run_backtest_with_currency_filter(
    pairs_data: Dict[str, pd.DataFrame],
    filter_type: Optional[str] = None,
    max_per_currency: int = 2,
    max_net_exposure: int = 2
) -> Dict:
    """Backtest mit Währungs-Korrelationsfilter"""

    sl_atr_mult = 1.5
    partial_trigger_atr = 2.0
    trailing_atr_mult = 2.5
    partial_close_pct = 0.5
    risk_per_trade = RISK_PER_TRADE
    initial_capital = config.INITIAL_CAPITAL

    baseline = BASELINES['alma'](period=50)
    c1 = CONFIRMATIONS['stochastic'](k_period=14, d_period=3)
    volume = VOLUME_INDICATORS['wae']()

    # Currency Filter
    currency_filter = CurrencyCorrelationFilter(filter_type, max_per_currency, max_net_exposure) if filter_type else None

    trades: List[Trade] = []
    equity_curve = []
    capital = initial_capital
    signals_generated = 0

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

            close_price = df['close'].iloc[idx]
            atr = df['atr'].iloc[idx]
            if pd.isna(atr) or atr <= 0:
                continue

            if baseline_signal == Signal.LONG:
                sl = close_price - (atr * sl_atr_mult)
            else:
                sl = close_price + (atr * sl_atr_mult)

            # Erstelle temporären Trade für Filter-Check
            new_trade = Trade(
                pair=pair,
                entry_date=date,
                entry_price=close_price,
                direction=baseline_signal,
                initial_sl=sl,
                atr_at_entry=atr
            )

            # Prüfe Currency Filter
            if currency_filter and not currency_filter.allow_trade(new_trade, open_trades):
                continue

            open_trades[pair] = new_trade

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
        return {"error": "Keine Trades", "filter_type": filter_type}

    # Stats
    trades_df = pd.DataFrame([{'pnl_percent': t.total_pnl_percent * 100} for t in trades])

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

    blocked = currency_filter.blocked_count if currency_filter else 0

    return {
        'filter_type': filter_type if filter_type else "Kein Filter",
        'max_per_currency': max_per_currency,
        'max_net_exposure': max_net_exposure,
        'total_trades': total_trades,
        'signals_generated': signals_generated,
        'trades_blocked': blocked,
        'blocked_pct': blocked / signals_generated * 100 if signals_generated > 0 else 0,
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
    print("\n" + "=" * 120)
    print("  WÄHRUNGS-KORRELATIONSFILTER TEST")
    print("=" * 120)
    print("""
  FILTER-TYPEN:
  -------------
  1. MAX_PER_CURRENCY: Max N Trades pro Währung
     Beispiel: Max 2 -> max 2 Trades mit EUR (EURUSD, EURJPY, ...)

  2. SAME_DIRECTION: Blockiere wenn gleiche Währung in gleicher Richtung
     Beispiel: LONG EURUSD (Long EUR) -> blockiere LONG EURJPY (auch Long EUR)
               aber SHORT EURJPY (Short EUR) ist erlaubt

  3. NET_EXPOSURE: Begrenze Netto-Exposure pro Währung
     Beispiel: LONG EURUSD (+1 EUR) + SHORT EURJPY (-1 EUR) = Netto 0 EUR -> OK
               LONG EURUSD (+1 EUR) + LONG EURJPY (+1 EUR) = Netto +2 EUR -> Limit!

  4. COMBINED: Max pro Währung UND Net Exposure Limit
""")
    print("=" * 120)

    # Daten laden
    print("\n[1/3] Lade Daten...")
    pairs_data = load_all_pairs('data')
    fx_pairs = {k: v for k, v in pairs_data.items()
                if k not in ['BTCUSD', 'ETHUSD', 'BRENTCMDUSD']
                and k not in EXCLUDED_PAIRS}
    for pair in fx_pairs:
        fx_pairs[pair] = filter_date_range(fx_pairs[pair], '2010-01-01', '2025-12-31')
    print(f"    {len(fx_pairs)} Paare geladen")

    # Filter-Konfigurationen
    filter_configs = [
        (None, 0, 0),  # Baseline
        ('max_per_currency', 2, 0),  # Max 2 pro Währung
        ('max_per_currency', 3, 0),  # Max 3 pro Währung
        ('max_per_currency', 4, 0),  # Max 4 pro Währung
        ('same_direction', 0, 0),    # Gleiche Richtung blockieren
        ('net_exposure', 0, 2),      # Max Net Exposure 2
        ('net_exposure', 0, 3),      # Max Net Exposure 3
        ('combined', 3, 2),          # Kombiniert: Max 3 pro Währung, Net 2
        ('combined', 4, 3),          # Kombiniert: Max 4 pro Währung, Net 3
    ]

    all_results = []

    print("\n[2/3] Teste Filter-Varianten...")
    for filter_type, max_per, max_net in filter_configs:
        if filter_type is None:
            name = "Kein Filter"
        elif filter_type == 'max_per_currency':
            name = f"Max {max_per} pro Währung"
        elif filter_type == 'same_direction':
            name = "Gleiche Richtung"
        elif filter_type == 'net_exposure':
            name = f"Net Exposure <= {max_net}"
        elif filter_type == 'combined':
            name = f"Combined (Max{max_per}, Net{max_net})"

        print(f"\n    {name}...", end=" ", flush=True)
        start = time.time()

        result = run_backtest_with_currency_filter(fx_pairs, filter_type, max_per, max_net)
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

    print("\n" + "=" * 150)
    print("  WÄHRUNGS-KORRELATIONSFILTER VERGLEICH")
    print("=" * 150)
    print(f"\n  {'Filter':<30} {'Trades':>8} {'Blocked':>10} {'Block%':>8} {'Win%':>8} {'Return%':>12} {'CAGR%':>8} {'MaxDD%':>10} {'PF':>7}")
    print(f"  {'-'*30} {'-'*8} {'-'*10} {'-'*8} {'-'*8} {'-'*12} {'-'*8} {'-'*10} {'-'*7}")

    baseline = all_results[0]

    for r in all_results:
        if r['filter_type'] is None or r['filter_type'] == 'Kein Filter':
            name = "Kein Filter"
        elif r['filter_type'] == 'max_per_currency':
            name = f"Max {r['max_per_currency']} pro Währung"
        elif r['filter_type'] == 'same_direction':
            name = "Gleiche Richtung"
        elif r['filter_type'] == 'net_exposure':
            name = f"Net Exposure <= {r['max_net_exposure']}"
        elif r['filter_type'] == 'combined':
            name = f"Combined (Max{r['max_per_currency']}, Net{r['max_net_exposure']})"
        else:
            name = str(r['filter_type'])

        print(f"  {name:<30} {r['total_trades']:>8} {r['trades_blocked']:>10} "
              f"{r['blocked_pct']:>7.1f}% {r['win_rate']:>7.1f}% "
              f"{r['total_return']:>11.0f}% {r['cagr']:>7.1f}% "
              f"{r['max_drawdown']:>9.1f}% {r['profit_factor']:>7.2f}")

    # Vergleich
    print("\n" + "=" * 150)
    print("  VERGLEICH MIT BASELINE (Kein Filter)")
    print("=" * 150)

    print(f"\n  {'Filter':<30} {'DD Änderung':>15} {'Return Änderung':>18} {'CAGR Änderung':>15} {'Bewertung':>15}")
    print(f"  {'-'*30} {'-'*15} {'-'*18} {'-'*15} {'-'*15}")

    for r in all_results[1:]:
        dd_change = r['max_drawdown'] - baseline['max_drawdown']
        return_change = r['total_return'] - baseline['total_return']
        cagr_change = r['cagr'] - baseline['cagr']

        # Bewertung
        if dd_change > 5 and return_change > -2000:
            bewertung = "SEHR GUT"
        elif dd_change > 0 and return_change > -5000:
            bewertung = "GUT"
        elif dd_change > 0:
            bewertung = "AKZEPTABEL"
        else:
            bewertung = "-"

        if r['filter_type'] == 'max_per_currency':
            name = f"Max {r['max_per_currency']} pro Währung"
        elif r['filter_type'] == 'same_direction':
            name = "Gleiche Richtung"
        elif r['filter_type'] == 'net_exposure':
            name = f"Net Exposure <= {r['max_net_exposure']}"
        elif r['filter_type'] == 'combined':
            name = f"Combined (Max{r['max_per_currency']}, Net{r['max_net_exposure']})"
        else:
            name = str(r['filter_type'])

        print(f"  {name:<30} {dd_change:>+14.1f}% {return_change:>+17.0f}% "
              f"{cagr_change:>+14.1f}% {bewertung:>15}")

    # Beste finden
    print("\n" + "=" * 150)
    print("  EMPFEHLUNG")
    print("=" * 150)

    # Finde beste Balance
    best = None
    best_score = -float('inf')

    for r in all_results[1:]:
        dd_improvement = r['max_drawdown'] - baseline['max_drawdown']
        return_retention = r['total_return'] / baseline['total_return'] * 100

        # Score: DD Verbesserung wichtiger
        score = dd_improvement * 3 + return_retention * 0.5

        if score > best_score and dd_improvement > 0:
            best_score = score
            best = r

    if best:
        if best['filter_type'] == 'max_per_currency':
            best_name = f"Max {best['max_per_currency']} pro Währung"
        elif best['filter_type'] == 'same_direction':
            best_name = "Gleiche Richtung"
        elif best['filter_type'] == 'net_exposure':
            best_name = f"Net Exposure <= {best['max_net_exposure']}"
        elif best['filter_type'] == 'combined':
            best_name = f"Combined (Max{best['max_per_currency']}, Net{best['max_net_exposure']})"
        else:
            best_name = str(best['filter_type'])

        print(f"""
  BESTER FILTER: {best_name}

  OHNE FILTER:
  - Return:     {baseline['total_return']:,.0f}%
  - CAGR:       {baseline['cagr']:.1f}%
  - Max DD:     {baseline['max_drawdown']:.1f}%
  - Trades:     {baseline['total_trades']}

  MIT FILTER ({best_name}):
  - Return:     {best['total_return']:,.0f}% ({best['total_return'] - baseline['total_return']:+,.0f}%)
  - CAGR:       {best['cagr']:.1f}% ({best['cagr'] - baseline['cagr']:+.1f}%)
  - Max DD:     {best['max_drawdown']:.1f}% ({best['max_drawdown'] - baseline['max_drawdown']:+.1f}%)
  - Trades:     {best['total_trades']} ({best['trades_blocked']} blockiert)

  VERBESSERUNGEN:
  - Drawdown:   {best['max_drawdown'] - baseline['max_drawdown']:+.1f}%
  - Return behalten: {best['total_return'] / baseline['total_return'] * 100:.0f}%
""")
    else:
        print("\n  Kein Filter verbessert den Drawdown signifikant.")

    # Speichern
    results_df = pd.DataFrame(all_results)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_df.to_csv(f"results/currency_filter_comparison_{timestamp}.csv", index=False)
    print(f"  Ergebnisse gespeichert: results/currency_filter_comparison_{timestamp}.csv")

    print("\n" + "=" * 150)

    return all_results


if __name__ == "__main__":
    results = main()
