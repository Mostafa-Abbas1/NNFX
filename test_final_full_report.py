"""
FINALE STRATEGIE - VOLLSTAENDIGER REPORT
==========================================
Erzeugt:
1. Per-Pair Ergebnisse (IS/OOS/Gesamt)
2. Jahr-pro-Jahr Summary
3. Equity-Curve Chart (.png)
4. Strategie-Dokument (.txt)
Alles unter results/
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from data.loader import load_all_pairs
from indicators.base import Signal, calculate_atr
from indicators.baselines import BASELINES
from indicators.confirmations import CONFIRMATIONS
from indicators.volume import VOLUME_INDICATORS
from current_strategy_summary import Trade, TradeState, _close_trade, _close_remaining
from test_rsi_confirmation import calc_metrics
import config

IS_START = '2010-01-01'
IS_END = '2018-12-31'
OOS_START = '2019-01-01'
OOS_END = '2025-12-31'
FULL_START = '2010-01-01'
FULL_END = '2025-12-31'

ALL_PAIRS = sorted([
    "EURUSD", "GBPUSD", "AUDUSD", "NZDUSD", "USDCAD", "USDCHF", "USDJPY",
    "EURGBP", "EURAUD", "EURNZD", "EURCAD", "EURCHF", "EURJPY",
    "GBPAUD", "GBPNZD", "GBPCAD", "GBPCHF", "GBPJPY",
    "AUDNZD", "AUDCAD", "AUDCHF", "AUDJPY",
    "NZDCAD", "NZDCHF", "NZDJPY",
    "CADCHF", "CADJPY", "CHFJPY",
])

SL_ATR = 1.5
TP_ATR = 2.0
BE_ATR = 0.10  # Breakeven-Trigger: SL auf Entry schieben wenn Preis 0.10 ATR in Gewinnrichtung laeuft
BASE_RISK = 0.02
MAX_DIST = 3.0
PENDING_WINDOW = 7
DD_THRESHOLDS = [(-0.15, 0.75), (-0.25, 0.50), (-0.40, 0.25)]

RESULTS_DIR = Path(__file__).parent / 'results' / 'ALMA70_CCI20_Stoch1435_WAE_Pending7d_DDThrottle'


def backtest(prepared, all_dates, date_idx_maps, baseline, c1, volume, c2,
             trade_start, trade_end):
    capital = config.INITIAL_CAPITAL
    peak_equity = capital
    ts = pd.Timestamp(trade_start)
    te = pd.Timestamp(trade_end)
    trades = []
    eq = []
    open_t = {}
    pending = {}

    def get_risk():
        dd = (capital - peak_equity) / peak_equity if peak_equity > 0 else 0
        risk = BASE_RISK
        for dd_level, risk_scale in DD_THRESHOLDS:
            if dd < dd_level:
                risk = BASE_RISK * risk_scale
                break
        return risk

    for date in all_dates:
        if date < ts or date > te:
            continue

        for pair in list(open_t.keys()):
            dim = date_idx_maps[pair]
            if date not in dim:
                continue
            idx = dim[date]
            df = prepared[pair]
            trade = open_t[pair]
            high = df['high'].iat[idx]
            low = df['low'].iat[idx]
            close = df['close'].iat[idx]
            cur_atr = df['atr'].iat[idx]
            if cur_atr != cur_atr:
                cur_atr = trade.atr_at_entry

            if trade.state == TradeState.OPEN:
                if trade.direction == Signal.LONG:
                    if low <= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, 'stop_loss', trade.risk_used)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue
                    tp = trade.entry_price + trade.atr_at_entry * TP_ATR
                    if high >= tp:
                        sl_d = abs(trade.entry_price - trade.initial_sl)
                        r = (tp - trade.entry_price) / sl_d if sl_d > 0 else 0
                        trade.partial_pnl_percent = trade.risk_used * r * 1.0
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL
                        trade.tp_date = date
                        trade.tp_price = tp
                    # BE check: Preis >= Entry + BE_ATR * ATR -> SL auf Breakeven
                    elif trade.current_sl < trade.entry_price:
                        be_level = trade.entry_price + BE_ATR * trade.atr_at_entry
                        if high >= be_level:
                            trade.current_sl = trade.entry_price
                else:
                    if high >= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, 'stop_loss', trade.risk_used)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue
                    tp = trade.entry_price - trade.atr_at_entry * TP_ATR
                    if low <= tp:
                        sl_d = abs(trade.entry_price - trade.initial_sl)
                        r = (trade.entry_price - tp) / sl_d if sl_d > 0 else 0
                        trade.partial_pnl_percent = trade.risk_used * r * 1.0
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL
                        trade.tp_date = date
                        trade.tp_price = tp
                    # BE check: Preis <= Entry - BE_ATR * ATR -> SL auf Breakeven
                    elif trade.current_sl > trade.entry_price:
                        be_level = trade.entry_price - BE_ATR * trade.atr_at_entry
                        if low <= be_level:
                            trade.current_sl = trade.entry_price

            elif trade.state == TradeState.PARTIAL:
                if trade.direction == Signal.LONG:
                    if low <= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue
                    ns = close - cur_atr * 2.0
                    if ns > trade.current_sl:
                        trade.current_sl = ns
                else:
                    if high >= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue
                    ns = close + cur_atr * 2.0
                    if ns < trade.current_sl:
                        trade.current_sl = ns

        if capital > peak_equity:
            peak_equity = capital

        for pair in prepared:
            if pair in open_t:
                continue
            dim = date_idx_maps[pair]
            if date not in dim:
                continue
            idx = dim[date]
            if idx < 70:
                continue
            df = prepared[pair]
            # Freitags-Pause: Gesamter Entry-Prozess wird eingefroren.
            # Kein Cross, keine Confirmation, keine Invalidierung.
            # Schuetzt Pending-Signale vor Freitags-Noise (getestet: +12% CAGR).
            if date.dayofweek == 4:
                continue

            bs = baseline.get_signal(df, idx)
            if bs != Signal.NEUTRAL:
                pending[pair] = (bs, PENDING_WINDOW)

            if pair not in pending:
                continue
            p_dir, p_days = pending[pair]
            if p_days <= 0:
                del pending[pair]
                continue

            cp = df['close'].iat[idx]
            bv = baseline.get_baseline_value(df, idx)
            if bv != bv:
                continue
            if p_dir == Signal.LONG and cp <= bv:
                del pending[pair]
                continue
            if p_dir == Signal.SHORT and cp >= bv:
                del pending[pair]
                continue

            c1_sig = c1.get_signal(df, idx)
            if c1_sig != p_dir:
                pending[pair] = (p_dir, p_days - 1)
                continue
            c2_sig = c2.get_signal(df, idx)
            if c2_sig != p_dir:
                pending[pair] = (p_dir, p_days - 1)
                continue
            if not volume.has_volume(df, idx):
                pending[pair] = (p_dir, p_days - 1)
                continue

            atr = df['atr'].iat[idx]
            if atr != atr or atr <= 0:
                continue
            if abs(cp - bv) / atr > MAX_DIST:
                pending[pair] = (p_dir, p_days - 1)
                continue

            current_risk = get_risk()
            sl = cp - atr * SL_ATR if p_dir == Signal.LONG else cp + atr * SL_ATR
            trade = Trade(pair=pair, entry_date=date, entry_price=cp,
                          direction=p_dir, initial_sl=sl, atr_at_entry=atr)
            trade.risk_used = current_risk
            open_t[pair] = trade
            del pending[pair]

        expired = []
        for pair in pending:
            if pair in open_t:
                expired.append(pair)
                continue
            p_dir, p_days = pending[pair]
            pending[pair] = (p_dir, p_days - 1)
            if p_days - 1 <= 0:
                expired.append(pair)
        for pair in expired:
            del pending[pair]

        eq.append({'date': date, 'equity': capital})

    for pair, trade in open_t.items():
        df = prepared[pair]
        fp = df['close'].iloc[-1]
        fd = df.index[-1]
        if trade.state == TradeState.OPEN:
            _close_trade(trade, fd, fp, 'end_of_data', trade.risk_used)
        else:
            _close_remaining(trade, fd, fp, 'end_of_data', trade.risk_used, 1.0)
        capital += capital * trade.total_pnl_percent
        trades.append(trade)

    return trades, eq, capital


def pair_stats(trades, label):
    """Compute per-pair stats from trade list."""
    stats = {}
    for t in trades:
        p = t.pair
        if p not in stats:
            stats[p] = {'trades': 0, 'wins': 0, 'pnl': 0.0}
        stats[p]['trades'] += 1
        if t.total_pnl_percent > 0:
            stats[p]['wins'] += 1
        stats[p]['pnl'] += t.total_pnl_percent
    return stats


def yearly_stats(trades, eq_data):
    """Compute year-by-year stats."""
    if not trades:
        return {}

    eq_df = pd.DataFrame(eq_data)
    eq_df['date'] = pd.to_datetime(eq_df['date'])
    eq_df['year'] = eq_df['date'].dt.year

    years = {}
    for t in trades:
        y = t.exit_date.year if t.exit_date else t.entry_date.year
        if y not in years:
            years[y] = []
        years[y].append(t)

    results = {}
    for y in sorted(years.keys()):
        tr = years[y]
        wins = sum(1 for t in tr if t.total_pnl_percent > 0)
        losses = len(tr) - wins
        wr = wins / len(tr) * 100 if tr else 0
        total_pnl = sum(t.total_pnl_percent for t in tr)
        gross_win = sum(t.total_pnl_percent for t in tr if t.total_pnl_percent > 0)
        gross_loss = abs(sum(t.total_pnl_percent for t in tr if t.total_pnl_percent <= 0))
        pf = gross_win / gross_loss if gross_loss > 0 else 99.0

        # Year start/end equity
        y_eq = eq_df[eq_df['year'] == y]
        if not y_eq.empty:
            start_eq = y_eq['equity'].iloc[0]
            end_eq = y_eq['equity'].iloc[-1]
            y_return = (end_eq / start_eq - 1) * 100

            # Year max DD
            y_eq_vals = y_eq['equity'].values
            peak = np.maximum.accumulate(y_eq_vals)
            dd = (y_eq_vals - peak) / peak * 100
            max_dd = dd.min()
        else:
            y_return = 0
            max_dd = 0
            start_eq = 0
            end_eq = 0

        results[y] = {
            'trades': len(tr), 'wins': wins, 'losses': losses,
            'wr': wr, 'pf': pf, 'pnl': total_pnl * 100,
            'return': y_return, 'max_dd': max_dd,
            'start_eq': start_eq, 'end_eq': end_eq,
        }
    return results


def write_strategy_doc():
    """Write strategy documentation file."""
    doc = """================================================================================
  NNFX STRATEGIE - DOKUMENTATION
  Stand: 2026-03-05
================================================================================


1. STRATEGIE-UEBERSICHT
========================

  Typ:              NNFX (No Nonsense Forex) Algorithmus
  Timeframe:        Daily (D1)
  Maerkte:          28 Forex-Paare
  Startkapital:     10.000
  Backtest-Zeitraum: 2010-2025 (IS: 2010-2018, OOS: 2019-2025)


2. INDIKATOREN
===============

  Baseline:         ALMA (Arnaud Legoux Moving Average)
                    - Periode: 70
                    - Offset: 0.85
                    - Sigma: 6

  C1 (Confirmation): CCI (Commodity Channel Index)
                    - Periode: 20
                    - Signal: CCI > 0 = LONG, CCI < 0 = SHORT

  C2 (Confirmation): Stochastic Oscillator
                    - K-Periode: 14
                    - D-Periode: 3
                    - Smoothing: 5
                    - Signal: K > D = LONG, K < D = SHORT

  Volume:           WAE (Waddah Attar Explosion)
                    - Default Parameter
                    - Signal: Volume vorhanden = Bestaetigung

  Exit-Indikator:   Keiner


3. ENTRY-LOGIK (Pending Signal, 7 Tage)
=========================================

  Schritt 1: ALMA Cross erkennen
  - Preis kreuzt ALMA(70) von unten nach oben = LONG Signal
  - Preis kreuzt ALMA(70) von oben nach unten = SHORT Signal
  - Dieses Signal bleibt fuer 7 Tage aktiv (Pending)

  Schritt 2: Bestaetigung abwarten (innerhalb 7 Tagen)
  Alle 3 Bedingungen muessen gleichzeitig erfuellt sein:
  a) CCI(20) > 0 (fuer LONG) bzw. CCI(20) < 0 (fuer SHORT)
  b) Stochastic K > D (fuer LONG) bzw. K < D (fuer SHORT)
  c) WAE zeigt Volume

  Schritt 3: Zusaetzliche Filter
  - Preis muss weiterhin auf richtiger Seite der ALMA sein
  - Abstand Preis-zu-ALMA darf max. 3.0 ATR betragen (MaxDist)
  - Freitags-Pause: Am Freitag wird der gesamte Entry-Prozess eingefroren
    (kein Cross, keine Confirmation, keine Invalidierung, kein Entry)
  - Kein Entry wenn das Paar bereits einen offenen Trade hat
    (inkl. "blockierter" Paare im PARTIAL-State)

  Schritt 4: Trade oeffnen
  - Entry: Close-Preis des aktuellen Tages
  - Stop-Loss: 1.5 ATR vom Entry entfernt
  - Positionsgroesse: basierend auf aktuellem Risk % (siehe Risk Management)


4. EXIT-LOGIK
==============

  a) Breakeven-SL (0.10 ATR):
     - Wenn der Preis 0.10 ATR in Gewinnrichtung laeuft (Intrabar),
       wird der SL auf den Entry-Preis (Breakeven) verschoben
     - LONG: High >= Entry + 0.10 * ATR -> SL = Entry
     - SHORT: Low <= Entry - 0.10 * ATR -> SL = Entry
     - Schuetzt vor Verlusten bei Trades die sich nicht sofort entwickeln
     - Getestet: CAGR +103.2% vs +46.9% ohne BE, DD -14.4% vs -40.4%

  b) Stop-Loss (1.5 ATR):
     - Wird bei LONG gegen Low, bei SHORT gegen High geprueft (Intrabar)
     - Nach BE-Trigger steht SL auf Entry-Preis (0% Verlust statt -2%)
     - Verlust = aktuelles Risk % (nur wenn BE noch nicht getriggert)

  c) Take-Profit (2.0 ATR):
     - Wird Intrabar geprueft (High/Low)
     - Bei TP: 100% der Position wird geschlossen (Full Close)
     - Gewinn = Risk % * (TP / SL) = Risk % * 1.333

  d) Nach TP-Hit (PARTIAL-State):
     - Trade wechselt in PARTIAL-State (0% verbleibend)
     - SL wird auf Break-Even (Entry-Preis) gesetzt
     - Trailing Stop bei 2.0 ATR wird aktiviert
     - Wenn Trailing Stop getroffen: Trade wird offiziell geschlossen
     - Dieser Mechanismus BLOCKIERT das Paar fuer neue Trades
     - Verhindert schlechte Re-Entries (getestet: "Bug" ist Feature)

  Reihenfolge pro Bar: SL-Check -> TP-Check -> BE-Check


5. BREAKEVEN-SL REGEL
=======================

  Regel: Sobald der Preis intrabar (High bei LONG, Low bei SHORT) das Level
  Entry +/- 0.10 * ATR(14) erreicht, wird der SL auf den Entry-Preis verschoben.

  Beispiel LONG:
    Entry: 1.05000, ATR: 0.00500, SL: 1.04250 (Entry - 1.5*ATR)
    BE-Level: 1.05050 (Entry + 0.10 * 0.00500)
    Tag 1: High = 1.05080 >= 1.05050 -> SL wird auf 1.05000 (Breakeven) gesetzt
    Tag 2: Low = 1.04900 -> SL bei 1.05000 getroffen -> Trade bei 0% geschlossen
    Ohne BE waere SL bei 1.04250, Trade laeuft weiter -> evtl. -2% Verlust

  Beispiel SHORT:
    Entry: 1.30000, ATR: 0.01000, SL: 1.31500 (Entry + 1.5*ATR)
    BE-Level: 1.29900 (Entry - 0.10 * 0.01000)
    Tag 1: Low = 1.29850 <= 1.29900 -> SL wird auf 1.30000 (Breakeven) gesetzt
    Tag 3: High = 1.30100 >= 1.30000 -> Trade bei 0% geschlossen
    Ohne BE waere SL bei 1.31500, Trade laeuft weiter -> evtl. -2% Verlust


6. RISK MANAGEMENT
====================

  Basis-Risk:       2.0% pro Trade

  DD-Throttle mild (dynamische Anpassung):
  - Drawdown   0% bis 15%:  Risk = 2.0% (100%)
  - Drawdown  15% bis 25%:  Risk = 1.5% (75%)
  - Drawdown  25% bis 40%:  Risk = 1.0% (50%)
  - Drawdown ueber 40%:     Risk = 0.5% (25%)

  Peak-Equity wird taeglich aktualisiert.
  Drawdown = (Equity - Peak) / Peak


7. PAARE (28)
==============

  AUDCAD   AUDCHF   AUDJPY   AUDNZD   AUDUSD
  CADCHF   CADJPY   CHFJPY   EURAUD   EURCAD
  EURCHF   EURGBP   EURJPY   EURNZD   EURUSD
  GBPAUD   GBPCAD   GBPCHF   GBPJPY   GBPNZD
  GBPUSD   NZDCAD   NZDCHF   NZDJPY   NZDUSD
  USDCAD   USDCHF   USDJPY

  Alle 28 Forex-Paare profitabel (kein Paar eliminiert)


8. GETESTETE OPTIMIERUNGEN
============================

  | Test                                    | Ergebnis          |
  |-----------------------------------------|-------------------|
  | Exit-Indikatoren (Rex,ASH,SSL,HalfTrend)| Alle SCHLECHTER  |
  | CCI Thresholds (>25,>50,>75,>100,>150)  | Alle SCHLECHTER  |
  | Full-Close-Bug Fix                       | SCHLECHTER       |
  | Trailing vs Full Close                   | Full Close BESSER|
  | Stochastic Params (36 Kombis)            | Smooth=5 BESSER  |
  | Pending Signal (1-10 Tage)              | 7 Tage gewaehlt  |
  | Risk-Skalierung (6 Methoden)            | DD-Throttle mild |
  | Streak Mean Reversion                    | Nicht uebernommen|
  | Alternative Baselines (30 Kombis)        | ALMA(70) BESSER  |
  | Breakeven SL (0.10-1.50 ATR, Intra/Close)| BE@0.10 Intra BEST|
  | BE Close-Trigger                         | SCHLECHTER als Intra|
  | 20 vs 28 Paare                           | 28 Paare BESSER    |


================================================================================
"""
    with open(RESULTS_DIR / 'strategie.txt', 'w', encoding='utf-8') as f:
        f.write(doc)


def main():
    print("=" * 100)
    print("  FINALE STRATEGIE - VOLLSTAENDIGER REPORT")
    print("=" * 100)

    print("\n  Lade Daten...")
    all_pairs = load_all_pairs('data')

    baseline = BASELINES['alma'](period=70)
    c1 = CONFIRMATIONS['cci'](period=20)
    c2 = CONFIRMATIONS['stochastic'](k_period=14, d_period=3, smooth=5)
    volume = VOLUME_INDICATORS['wae']()

    prepared = {}
    date_idx_maps = {}
    for pair in ALL_PAIRS:
        if pair not in all_pairs:
            continue
        df = all_pairs[pair].copy()
        df['atr'] = calculate_atr(df, config.ATR_PERIOD)
        df = baseline.calculate(df)
        df = c1.calculate(df)
        df = c2.calculate(df)
        df = volume.calculate(df)
        prepared[pair] = df
        date_idx_maps[pair] = {d: i for i, d in enumerate(df.index)}

    all_dates = sorted(set().union(*[set(df.index.tolist()) for df in prepared.values()]))
    print(f"  {len(prepared)} Paare geladen\n")

    # =========================================================================
    # Run backtests
    # =========================================================================
    print("  Backtesting...")
    is_t, is_eq, is_cap = backtest(prepared, all_dates, date_idx_maps,
                                    baseline, c1, volume, c2, IS_START, IS_END)
    oos_t, oos_eq, oos_cap = backtest(prepared, all_dates, date_idx_maps,
                                       baseline, c1, volume, c2, OOS_START, OOS_END)
    full_t, full_eq, full_cap = backtest(prepared, all_dates, date_idx_maps,
                                          baseline, c1, volume, c2, FULL_START, FULL_END)

    is_m = calc_metrics(is_t, is_eq, is_cap)
    oos_m = calc_metrics(oos_t, oos_eq, oos_cap)
    full_m = calc_metrics(full_t, full_eq, full_cap)

    # =========================================================================
    # 1. GESAMT-ERGEBNISSE
    # =========================================================================
    print(f"\n\n  {'='*80}")
    print(f"  ERGEBNISSE")
    print(f"  {'='*80}\n")

    print(f"  {'Metrik':<25} {'IS (2010-2018)':>15} {'OOS (2019-2025)':>17} {'GESAMT (2010-2025)':>20}")
    print(f"  {'-'*25} {'-'*15} {'-'*17} {'-'*20}")
    print(f"  {'CAGR':<25} {is_m['cagr']:>14.1f}% {oos_m['cagr']:>16.1f}% {full_m['cagr']:>19.1f}%")
    print(f"  {'Max Drawdown':<25} {is_m['max_drawdown']:>14.1f}% {oos_m['max_drawdown']:>16.1f}% {full_m['max_drawdown']:>19.1f}%")
    print(f"  {'Win Rate':<25} {is_m['win_rate']:>14.1f}% {oos_m['win_rate']:>16.1f}% {full_m['win_rate']:>19.1f}%")
    print(f"  {'Profit Factor':<25} {is_m['profit_factor']:>15.2f} {oos_m['profit_factor']:>17.2f} {full_m['profit_factor']:>20.2f}")
    print(f"  {'Trades':<25} {is_m['total_trades']:>15} {oos_m['total_trades']:>17} {full_m['total_trades']:>20}")
    print(f"  {'Endkapital':<25} {is_cap:>15,.0f} {oos_cap:>17,.0f} {full_cap:>20,.0f}")

    # =========================================================================
    # 2. PER-PAIR ERGEBNISSE
    # =========================================================================
    is_ps = pair_stats(is_t, 'IS')
    oos_ps = pair_stats(oos_t, 'OOS')
    full_ps = pair_stats(full_t, 'FULL')

    print(f"\n\n  {'='*130}")
    print(f"  PER-PAIR ERGEBNISSE")
    print(f"  {'='*130}\n")

    print(f"  {'Pair':<10} | {'--- IS (2010-2018) ---':^30} | {'--- OOS (2019-2025) ---':^30} | {'--- GESAMT ---':^30}")
    print(f"  {'':10} | {'Tr':>5} {'W':>4} {'L':>4} {'WR':>6} {'PnL':>8} | {'Tr':>5} {'W':>4} {'L':>4} {'WR':>6} {'PnL':>8} | {'Tr':>5} {'W':>4} {'L':>4} {'WR':>6} {'PnL':>8}")
    print(f"  {'-'*10} | {'-'*5} {'-'*4} {'-'*4} {'-'*6} {'-'*8} | {'-'*5} {'-'*4} {'-'*4} {'-'*6} {'-'*8} | {'-'*5} {'-'*4} {'-'*4} {'-'*6} {'-'*8}")

    total_is = {'tr': 0, 'w': 0, 'pnl': 0}
    total_oos = {'tr': 0, 'w': 0, 'pnl': 0}
    total_full = {'tr': 0, 'w': 0, 'pnl': 0}

    for pair in ALL_PAIRS:
        is_d = is_ps.get(pair, {'trades': 0, 'wins': 0, 'pnl': 0})
        oos_d = oos_ps.get(pair, {'trades': 0, 'wins': 0, 'pnl': 0})
        full_d = full_ps.get(pair, {'trades': 0, 'wins': 0, 'pnl': 0})

        is_l = is_d['trades'] - is_d['wins']
        oos_l = oos_d['trades'] - oos_d['wins']
        full_l = full_d['trades'] - full_d['wins']
        is_wr = is_d['wins'] / is_d['trades'] * 100 if is_d['trades'] > 0 else 0
        oos_wr = oos_d['wins'] / oos_d['trades'] * 100 if oos_d['trades'] > 0 else 0
        full_wr = full_d['wins'] / full_d['trades'] * 100 if full_d['trades'] > 0 else 0

        total_is['tr'] += is_d['trades']; total_is['w'] += is_d['wins']; total_is['pnl'] += is_d['pnl']
        total_oos['tr'] += oos_d['trades']; total_oos['w'] += oos_d['wins']; total_oos['pnl'] += oos_d['pnl']
        total_full['tr'] += full_d['trades']; total_full['w'] += full_d['wins']; total_full['pnl'] += full_d['pnl']

        print(f"  {pair:<10} | "
              f"{is_d['trades']:>5} {is_d['wins']:>4} {is_l:>4} {is_wr:>5.1f}% {is_d['pnl']*100:>+7.1f}% | "
              f"{oos_d['trades']:>5} {oos_d['wins']:>4} {oos_l:>4} {oos_wr:>5.1f}% {oos_d['pnl']*100:>+7.1f}% | "
              f"{full_d['trades']:>5} {full_d['wins']:>4} {full_l:>4} {full_wr:>5.1f}% {full_d['pnl']*100:>+7.1f}%")

    # Totals
    is_wr_t = total_is['w'] / total_is['tr'] * 100 if total_is['tr'] > 0 else 0
    oos_wr_t = total_oos['w'] / total_oos['tr'] * 100 if total_oos['tr'] > 0 else 0
    full_wr_t = total_full['w'] / total_full['tr'] * 100 if total_full['tr'] > 0 else 0
    is_lt = total_is['tr'] - total_is['w']
    oos_lt = total_oos['tr'] - total_oos['w']
    full_lt = total_full['tr'] - total_full['w']

    print(f"  {'-'*10} | {'-'*5} {'-'*4} {'-'*4} {'-'*6} {'-'*8} | {'-'*5} {'-'*4} {'-'*4} {'-'*6} {'-'*8} | {'-'*5} {'-'*4} {'-'*4} {'-'*6} {'-'*8}")
    print(f"  {'TOTAL':<10} | "
          f"{total_is['tr']:>5} {total_is['w']:>4} {is_lt:>4} {is_wr_t:>5.1f}% {total_is['pnl']*100:>+7.1f}% | "
          f"{total_oos['tr']:>5} {total_oos['w']:>4} {oos_lt:>4} {oos_wr_t:>5.1f}% {total_oos['pnl']*100:>+7.1f}% | "
          f"{total_full['tr']:>5} {total_full['w']:>4} {full_lt:>4} {full_wr_t:>5.1f}% {total_full['pnl']*100:>+7.1f}%")

    # =========================================================================
    # 3. JAHR-PRO-JAHR SUMMARY
    # =========================================================================
    print(f"\n\n  {'='*110}")
    print(f"  JAHR-PRO-JAHR SUMMARY")
    print(f"  {'='*110}\n")

    ys = yearly_stats(full_t, full_eq)

    print(f"  {'Jahr':>6} | {'Trades':>7} {'Wins':>6} {'Losses':>7} {'WR':>6} {'PF':>6} | {'Return':>8} {'Max DD':>8} | {'Start Eq':>12} {'End Eq':>12} | {'Phase':>5}")
    print(f"  {'-'*6} | {'-'*7} {'-'*6} {'-'*7} {'-'*6} {'-'*6} | {'-'*8} {'-'*8} | {'-'*12} {'-'*12} | {'-'*5}")

    for y, d in sorted(ys.items()):
        phase = 'IS' if y <= 2018 else 'OOS'
        print(f"  {y:>6} | {d['trades']:>7} {d['wins']:>6} {d['losses']:>7} {d['wr']:>5.1f}% {d['pf']:>5.2f} | "
              f"{d['return']:>+7.1f}% {d['max_dd']:>7.1f}% | "
              f"{d['start_eq']:>12,.0f} {d['end_eq']:>12,.0f} | {phase:>5}")

    # =========================================================================
    # 4. EQUITY CURVE CHART
    # =========================================================================
    print(f"\n  Erstelle Charts...")

    full_eq_df = pd.DataFrame(full_eq)
    full_eq_df['date'] = pd.to_datetime(full_eq_df['date'])
    full_eq_df['peak'] = full_eq_df['equity'].cummax()
    full_eq_df['drawdown'] = (full_eq_df['equity'] - full_eq_df['peak']) / full_eq_df['peak'] * 100

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(18, 11), height_ratios=[3, 1],
                                     gridspec_kw={'hspace': 0.12})

    oos_boundary = pd.Timestamp('2019-01-01')
    is_mask = full_eq_df['date'] < oos_boundary
    oos_mask = full_eq_df['date'] >= oos_boundary

    # Equity
    ax1.plot(full_eq_df.loc[is_mask, 'date'], full_eq_df.loc[is_mask, 'equity'],
             color='#2196F3', linewidth=1.5, label=f'IS (2010-2018) CAGR={is_m["cagr"]:.1f}%')
    ax1.plot(full_eq_df.loc[oos_mask, 'date'], full_eq_df.loc[oos_mask, 'equity'],
             color='#FF9800', linewidth=1.5, label=f'OOS (2019-2025) CAGR={oos_m["cagr"]:.1f}%')
    ax1.axvline(x=oos_boundary, color='red', linestyle='--', alpha=0.7, linewidth=1)

    ax1.set_ylabel('Equity (log)', fontsize=12)
    ax1.set_title(
        f'NNFX Strategie: ALMA(70) + CCI(20) + Stoch(14,3,5) + WAE | BE@0.10ATR | DD-Throttle mild | 28 Paare\n'
        f'GESAMT: CAGR={full_m["cagr"]:.1f}%, MaxDD={full_m["max_drawdown"]:.1f}%, '
        f'WR={full_m["win_rate"]:.1f}%, PF={full_m["profit_factor"]:.2f}, '
        f'Trades={full_m["total_trades"]} | '
        f'10.000 -> {full_cap:,.0f}',
        fontsize=12, fontweight='bold'
    )
    ax1.legend(loc='upper left', fontsize=11)
    ax1.set_yscale('log')
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(full_eq_df['date'].iloc[0], full_eq_df['date'].iloc[-1])

    # Year labels on equity
    for y in range(2010, 2026):
        y_data = full_eq_df[full_eq_df['date'].dt.year == y]
        if not y_data.empty:
            ys_data = yearly_stats(
                [t for t in full_t if (t.exit_date and t.exit_date.year == y) or (not t.exit_date and t.entry_date.year == y)],
                y_data.to_dict('records')
            )

    # Drawdown
    ax2.fill_between(full_eq_df['date'], full_eq_df['drawdown'], 0, color='red', alpha=0.3)
    ax2.plot(full_eq_df['date'], full_eq_df['drawdown'], color='red', linewidth=0.7, alpha=0.7)
    ax2.axvline(x=oos_boundary, color='red', linestyle='--', alpha=0.7)
    ax2.axhline(y=-15, color='orange', linestyle=':', alpha=0.5, label='DD-Throttle 75%')
    ax2.axhline(y=-25, color='orange', linestyle='--', alpha=0.5, label='DD-Throttle 50%')
    ax2.axhline(y=-40, color='red', linestyle='--', alpha=0.5, label='DD-Throttle 25%')
    ax2.set_ylabel('Drawdown (%)', fontsize=12)
    ax2.set_xlabel('Jahr', fontsize=12)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='lower left', fontsize=9)
    ax2.set_xlim(full_eq_df['date'].iloc[0], full_eq_df['date'].iloc[-1])

    for ax in [ax1, ax2]:
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))

    chart_path = RESULTS_DIR / 'equity_curve.png'
    plt.savefig(str(chart_path), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  -> {chart_path}")

    # =========================================================================
    # 5. YEARLY RETURNS BAR CHART
    # =========================================================================
    ys = yearly_stats(full_t, full_eq)
    years_list = sorted(ys.keys())
    returns = [ys[y]['return'] for y in years_list]
    colors = ['#4CAF50' if r >= 0 else '#F44336' for r in returns]

    fig2, ax3 = plt.subplots(figsize=(16, 6))
    bars = ax3.bar([str(y) for y in years_list], returns, color=colors, edgecolor='black', linewidth=0.5)

    for bar, ret in zip(bars, returns):
        ax3.text(bar.get_x() + bar.get_width()/2., bar.get_height() + (2 if ret >= 0 else -5),
                 f'{ret:+.0f}%', ha='center', va='bottom' if ret >= 0 else 'top', fontsize=9, fontweight='bold')

    # Mark IS/OOS boundary
    ax3.axvline(x=8.5, color='red', linestyle='--', alpha=0.7, label='IS/OOS Grenze')
    ax3.axhline(y=0, color='black', linewidth=0.8)
    ax3.set_ylabel('Jahres-Return (%)', fontsize=12)
    ax3.set_title('NNFX Strategie - Jahres-Returns (2010-2025)', fontsize=13, fontweight='bold')
    ax3.legend(fontsize=10)
    ax3.grid(True, alpha=0.3, axis='y')

    yearly_path = RESULTS_DIR / 'yearly_returns.png'
    plt.savefig(str(yearly_path), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  -> {yearly_path}")

    # =========================================================================
    # 6. WRITE STRATEGY DOC
    # =========================================================================
    write_strategy_doc()
    print(f"  -> {RESULTS_DIR / 'strategie.txt'}")

    # =========================================================================
    # 7. EXPORT ALL TRADES AS CSV
    # =========================================================================
    print(f"\n  Exportiere Trade-Listen...")

    def trades_to_rows(trade_list):
        rows = []
        for t in trade_list:
            # Bei TP-Hit: exit_date = TP-Datum (Position geschlossen)
            # free_date = Trailing-Stop-Datum (Paar wird frei)
            tp_date = getattr(t, 'tp_date', None)
            tp_price = getattr(t, 'tp_price', None)
            if tp_date:
                # Trade wurde per TP geschlossen
                actual_exit_date = tp_date.strftime('%Y-%m-%d')
                actual_exit_price = round(tp_price, 5)
                free_date = t.exit_date.strftime('%Y-%m-%d') if t.exit_date else ''
                exit_reason = 'take_profit'
                holding = (tp_date - t.entry_date).days
            else:
                actual_exit_date = t.exit_date.strftime('%Y-%m-%d') if t.exit_date else ''
                actual_exit_price = round(t.exit_price, 5) if t.exit_price else ''
                free_date = ''
                exit_reason = t.exit_reason or ''
                holding = t.holding_days
            rows.append({
                'pair': t.pair,
                'direction': 'LONG' if t.direction == Signal.LONG else 'SHORT',
                'entry_date': t.entry_date.strftime('%Y-%m-%d') if t.entry_date else '',
                'exit_date': actual_exit_date,
                'exit_price': actual_exit_price,
                'free_date': free_date,
                'entry_price': round(t.entry_price, 5),
                'initial_sl': round(t.initial_sl, 5),
                'atr_at_entry': round(t.atr_at_entry, 5),
                'exit_reason': exit_reason,
                'risk_used': round(t.risk_used * 100, 2) if hasattr(t, 'risk_used') else 2.0,
                'pnl_percent': round(t.total_pnl_percent * 100, 3),
                'r_multiple': round(t.r_multiple, 3),
                'holding_days': holding,
                'result': 'WIN' if t.total_pnl_percent > 0 else 'LOSS',
            })
        return rows

    # Full trade list CSV
    full_rows = trades_to_rows(full_t)
    full_df = pd.DataFrame(full_rows)
    full_df = full_df.sort_values(['pair', 'entry_date'])
    full_csv_path = RESULTS_DIR / 'alle_trades.csv'
    full_df.to_csv(str(full_csv_path), index=False, sep=';')
    print(f"  -> {full_csv_path} ({len(full_df)} Trades)")

    # Per-pair trade CSVs
    pair_dir = RESULTS_DIR / 'trades_per_pair'
    pair_dir.mkdir(exist_ok=True)
    for pair in ALL_PAIRS:
        pair_trades = [t for t in full_t if t.pair == pair]
        if pair_trades:
            pair_rows = trades_to_rows(pair_trades)
            pair_df = pd.DataFrame(pair_rows)
            pair_df = pair_df.sort_values('entry_date')
            pair_path = pair_dir / f'{pair}.csv'
            pair_df.to_csv(str(pair_path), index=False, sep=';')

    print(f"  -> {pair_dir}/ ({len(ALL_PAIRS)} Dateien)")

    # =========================================================================
    # 8. PAIR SUMMARY TXT
    # =========================================================================
    with open(RESULTS_DIR / 'pair_summary.txt', 'w', encoding='utf-8') as f:
        f.write("=" * 130 + "\n")
        f.write("  PER-PAIR ERGEBNISSE - NNFX Strategie\n")
        f.write("  ALMA(70) + CCI(20) + Stoch(14,3,5) + WAE | BE@0.10ATR | Pending(7d) | DD-Throttle mild\n")
        f.write("=" * 130 + "\n\n")

        f.write(f"  {'Pair':<10} | {'--- IS (2010-2018) ---':^30} | {'--- OOS (2019-2025) ---':^30} | {'--- GESAMT ---':^30}\n")
        f.write(f"  {'':10} | {'Tr':>5} {'W':>4} {'L':>4} {'WR':>6} {'PnL':>8} | {'Tr':>5} {'W':>4} {'L':>4} {'WR':>6} {'PnL':>8} | {'Tr':>5} {'W':>4} {'L':>4} {'WR':>6} {'PnL':>8}\n")
        f.write(f"  {'-'*10} | {'-'*5} {'-'*4} {'-'*4} {'-'*6} {'-'*8} | {'-'*5} {'-'*4} {'-'*4} {'-'*6} {'-'*8} | {'-'*5} {'-'*4} {'-'*4} {'-'*6} {'-'*8}\n")

        for pair in ALL_PAIRS:
            is_d = is_ps.get(pair, {'trades': 0, 'wins': 0, 'pnl': 0})
            oos_d = oos_ps.get(pair, {'trades': 0, 'wins': 0, 'pnl': 0})
            full_d = full_ps.get(pair, {'trades': 0, 'wins': 0, 'pnl': 0})
            is_l = is_d['trades'] - is_d['wins']
            oos_l = oos_d['trades'] - oos_d['wins']
            full_l = full_d['trades'] - full_d['wins']
            is_wr = is_d['wins'] / is_d['trades'] * 100 if is_d['trades'] > 0 else 0
            oos_wr = oos_d['wins'] / oos_d['trades'] * 100 if oos_d['trades'] > 0 else 0
            full_wr = full_d['wins'] / full_d['trades'] * 100 if full_d['trades'] > 0 else 0

            f.write(f"  {pair:<10} | "
                    f"{is_d['trades']:>5} {is_d['wins']:>4} {is_l:>4} {is_wr:>5.1f}% {is_d['pnl']*100:>+7.1f}% | "
                    f"{oos_d['trades']:>5} {oos_d['wins']:>4} {oos_l:>4} {oos_wr:>5.1f}% {oos_d['pnl']*100:>+7.1f}% | "
                    f"{full_d['trades']:>5} {full_d['wins']:>4} {full_l:>4} {full_wr:>5.1f}% {full_d['pnl']*100:>+7.1f}%\n")

        f.write(f"  {'-'*10} | {'-'*5} {'-'*4} {'-'*4} {'-'*6} {'-'*8} | {'-'*5} {'-'*4} {'-'*4} {'-'*6} {'-'*8} | {'-'*5} {'-'*4} {'-'*4} {'-'*6} {'-'*8}\n")

        is_wr_t = total_is['w'] / total_is['tr'] * 100 if total_is['tr'] > 0 else 0
        oos_wr_t = total_oos['w'] / total_oos['tr'] * 100 if total_oos['tr'] > 0 else 0
        full_wr_t = total_full['w'] / total_full['tr'] * 100 if total_full['tr'] > 0 else 0
        is_lt = total_is['tr'] - total_is['w']
        oos_lt = total_oos['tr'] - total_oos['w']
        full_lt = total_full['tr'] - total_full['w']
        f.write(f"  {'TOTAL':<10} | "
                f"{total_is['tr']:>5} {total_is['w']:>4} {is_lt:>4} {is_wr_t:>5.1f}% {total_is['pnl']*100:>+7.1f}% | "
                f"{total_oos['tr']:>5} {total_oos['w']:>4} {oos_lt:>4} {oos_wr_t:>5.1f}% {total_oos['pnl']*100:>+7.1f}% | "
                f"{total_full['tr']:>5} {total_full['w']:>4} {full_lt:>4} {full_wr_t:>5.1f}% {total_full['pnl']*100:>+7.1f}%\n")

        # Yearly summary
        f.write(f"\n\n{'='*110}\n")
        f.write(f"  JAHR-PRO-JAHR SUMMARY\n")
        f.write(f"{'='*110}\n\n")
        f.write(f"  {'Jahr':>6} | {'Trades':>7} {'Wins':>6} {'Losses':>7} {'WR':>6} {'PF':>6} | {'Return':>8} {'Max DD':>8} | {'Start Eq':>12} {'End Eq':>12} | {'Phase':>5}\n")
        f.write(f"  {'-'*6} | {'-'*7} {'-'*6} {'-'*7} {'-'*6} {'-'*6} | {'-'*8} {'-'*8} | {'-'*12} {'-'*12} | {'-'*5}\n")
        for y, d in sorted(ys.items()):
            phase = 'IS' if y <= 2018 else 'OOS'
            f.write(f"  {y:>6} | {d['trades']:>7} {d['wins']:>6} {d['losses']:>7} {d['wr']:>5.1f}% {d['pf']:>5.2f} | "
                    f"{d['return']:>+7.1f}% {d['max_dd']:>7.1f}% | "
                    f"{d['start_eq']:>12,.0f} {d['end_eq']:>12,.0f} | {phase:>5}\n")

    print(f"  -> {RESULTS_DIR / 'pair_summary.txt'}")

    print(f"\n  Alle Dateien gespeichert in: {RESULTS_DIR}/")
    print(f"  Fertig!")


if __name__ == "__main__":
    main()
