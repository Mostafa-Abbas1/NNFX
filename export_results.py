"""
Export: Aktualisierte Ergebnisse mit News-Filter
==================================================
ALMA(70) + CCI(20) + Stoch(14,3,5) + WAE
SL=0.75 ATR, TP=2.0 ATR, BE(T=0.10, B=0.05, 06-24 UTC)
Pending(7d), Freitags-Pause, MaxDist=3.0 ATR
23 Paare, 2% flat Risk, KEIN DD-Throttle
News-Filter: Kein Entry am Tag von Zentralbank-Zinsentscheidungen oder NFP
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np
from datetime import datetime
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from data.loader import load_all_pairs
from indicators.base import Signal, calculate_atr
from indicators.baselines import BASELINES
from indicators.confirmations import CONFIRMATIONS
from indicators.volume import VOLUME_INDICATORS
from current_strategy_summary import Trade, TradeState, _close_trade, _close_remaining
from test_rsi_confirmation import calc_metrics
from test_baseline_fair_comparison import load_1h_with_hours, ALL_PAIRS, ACTIVE_PAIRS
import config

from test_news_filter import load_news_calendar, build_blocked_dates, is_blocked

SL_ATR = 0.75
TP_ATR = 2.0
MAX_DIST = 3.0
BASE_RISK = 0.02
PENDING_WINDOW = 7
BE_TRIGGER = 0.10
BE_BUFFER = 0.05
BE_START = 6
BE_END = 24

OUTPUT_DIR = Path('results') / 'ALMA70_CCI20_Stoch1435_WAE_Pending7d_DDThrottle'


def backtest_full(prepared, date_idx_maps, all_dates_global, h1_all, blocked_dates=None):
    """Full backtest ohne DD-Throttle, mit optionalem News-Filter."""
    capital = config.INITIAL_CAPITAL
    ts = pd.Timestamp('2010-01-01')
    te = pd.Timestamp('2025-12-31')
    trades = []
    eq = []
    open_t = {}
    pending = {}

    volume_ind = VOLUME_INDICATORS['wae']()

    for date in all_dates_global:
        if date < ts or date > te:
            continue

        # --- TRADE MANAGEMENT ---
        for pair in list(open_t.keys()):
            dim = date_idx_maps.get(pair, {})
            if date not in dim:
                continue
            idx = dim[date]
            df = prepared[pair]
            trade = open_t[pair]
            close_price = df['close'].iat[idx]
            cur_atr = df['atr'].iat[idx]
            if cur_atr != cur_atr:
                cur_atr = trade.atr_at_entry
            h1 = h1_all.get(pair, {}).get(date)

            if trade.state == TradeState.OPEN:
                if h1 is not None:
                    h_highs, h_lows, h_closes, h_hours = h1
                    n_candles = len(h_highs)
                    trade_closed = False
                    became_partial = False
                    for ci in range(n_candles):
                        hh = h_highs[ci]
                        hl = h_lows[ci]
                        hour = h_hours[ci]
                        be_allowed = BE_START <= hour < BE_END
                        if trade.direction == Signal.LONG:
                            if hl <= trade.current_sl:
                                _close_trade(trade, date, trade.current_sl, 'stop_loss', trade.risk_used)
                                capital += capital * trade.total_pnl_percent
                                trades.append(trade)
                                del open_t[pair]
                                trade_closed = True
                                break
                            tp = trade.entry_price + trade.atr_at_entry * TP_ATR
                            if hh >= tp:
                                sl_d = abs(trade.entry_price - trade.initial_sl)
                                r = (tp - trade.entry_price) / sl_d if sl_d > 0 else 0
                                trade.partial_pnl_percent = trade.risk_used * r * 1.0
                                trade.current_sl = trade.entry_price
                                trade.state = TradeState.PARTIAL
                                trade.tp_date = date
                                trade.tp_price = tp
                                became_partial = True
                                break
                            be_sl_target = trade.entry_price - BE_BUFFER * trade.atr_at_entry
                            if be_allowed and trade.current_sl < be_sl_target:
                                be_trig_price = trade.entry_price + BE_TRIGGER * trade.atr_at_entry
                                if hh >= be_trig_price:
                                    trade.current_sl = be_sl_target
                        else:
                            if hh >= trade.current_sl:
                                _close_trade(trade, date, trade.current_sl, 'stop_loss', trade.risk_used)
                                capital += capital * trade.total_pnl_percent
                                trades.append(trade)
                                del open_t[pair]
                                trade_closed = True
                                break
                            tp = trade.entry_price - trade.atr_at_entry * TP_ATR
                            if hl <= tp:
                                sl_d = abs(trade.entry_price - trade.initial_sl)
                                r = (trade.entry_price - tp) / sl_d if sl_d > 0 else 0
                                trade.partial_pnl_percent = trade.risk_used * r * 1.0
                                trade.current_sl = trade.entry_price
                                trade.state = TradeState.PARTIAL
                                trade.tp_date = date
                                trade.tp_price = tp
                                became_partial = True
                                break
                            be_sl_target = trade.entry_price + BE_BUFFER * trade.atr_at_entry
                            if be_allowed and trade.current_sl > be_sl_target:
                                be_trig_price = trade.entry_price - BE_TRIGGER * trade.atr_at_entry
                                if hl <= be_trig_price:
                                    trade.current_sl = be_sl_target
                    if trade_closed:
                        continue
                    if became_partial and pair in open_t:
                        tp_val = (trade.entry_price + trade.atr_at_entry * TP_ATR
                                  if trade.direction == Signal.LONG
                                  else trade.entry_price - trade.atr_at_entry * TP_ATR)
                        tp_ci = -1
                        for ci2 in range(n_candles):
                            if trade.direction == Signal.LONG and h_highs[ci2] >= tp_val:
                                tp_ci = ci2
                                break
                            elif trade.direction == Signal.SHORT and h_lows[ci2] <= tp_val:
                                tp_ci = ci2
                                break
                        if tp_ci >= 0:
                            for ci2 in range(tp_ci + 1, n_candles):
                                hh2 = h_highs[ci2]
                                hl2 = h_lows[ci2]
                                hc2 = h_closes[ci2]
                                if trade.direction == Signal.LONG:
                                    if hl2 <= trade.current_sl:
                                        _close_remaining(trade, date, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
                                        capital += capital * trade.total_pnl_percent
                                        trades.append(trade)
                                        del open_t[pair]
                                        break
                                    ns = hc2 - cur_atr * 2.0
                                    if ns > trade.current_sl:
                                        trade.current_sl = ns
                                else:
                                    if hh2 >= trade.current_sl:
                                        _close_remaining(trade, date, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
                                        capital += capital * trade.total_pnl_percent
                                        trades.append(trade)
                                        del open_t[pair]
                                        break
                                    ns = hc2 + cur_atr * 2.0
                                    if ns < trade.current_sl:
                                        trade.current_sl = ns
                else:
                    high = df['high'].iat[idx]
                    low = df['low'].iat[idx]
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

            elif trade.state == TradeState.PARTIAL:
                if h1 is not None:
                    h_highs, h_lows, h_closes = h1[0], h1[1], h1[2]
                    for ci in range(len(h_highs)):
                        hh = h_highs[ci]
                        hl = h_lows[ci]
                        hc = h_closes[ci]
                        if trade.direction == Signal.LONG:
                            if hl <= trade.current_sl:
                                _close_remaining(trade, date, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
                                capital += capital * trade.total_pnl_percent
                                trades.append(trade)
                                del open_t[pair]
                                break
                            ns = hc - cur_atr * 2.0
                            if ns > trade.current_sl:
                                trade.current_sl = ns
                        else:
                            if hh >= trade.current_sl:
                                _close_remaining(trade, date, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
                                capital += capital * trade.total_pnl_percent
                                trades.append(trade)
                                del open_t[pair]
                                break
                            ns = hc + cur_atr * 2.0
                            if ns < trade.current_sl:
                                trade.current_sl = ns
                else:
                    high = df['high'].iat[idx]
                    low = df['low'].iat[idx]
                    if trade.direction == Signal.LONG:
                        if low <= trade.current_sl:
                            _close_remaining(trade, date, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
                            capital += capital * trade.total_pnl_percent
                            trades.append(trade)
                            del open_t[pair]
                            continue
                        ns = close_price - cur_atr * 2.0
                        if ns > trade.current_sl:
                            trade.current_sl = ns
                    else:
                        if high >= trade.current_sl:
                            _close_remaining(trade, date, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
                            capital += capital * trade.total_pnl_percent
                            trades.append(trade)
                            del open_t[pair]
                            continue
                        ns = close_price + cur_atr * 2.0
                        if ns < trade.current_sl:
                            trade.current_sl = ns

        # --- ENTRY LOGIC ---
        for pair in ACTIVE_PAIRS:
            if pair not in prepared:
                continue
            if pair in open_t:
                continue
            dim = date_idx_maps.get(pair, {})
            if date not in dim:
                continue
            idx = dim[date]
            if idx < 70:
                continue
            df = prepared[pair]
            if date.dayofweek == 4:
                continue

            bl = df['alma_70']
            bs_now = df['close'].iat[idx]
            bs_prev = df['close'].iat[idx - 1]
            bl_now = bl.iat[idx]
            bl_prev = bl.iat[idx - 1]
            if pd.isna(bl_now) or pd.isna(bl_prev):
                continue
            bs = Signal.NEUTRAL
            if bs_prev <= bl_prev and bs_now > bl_now:
                bs = Signal.LONG
            elif bs_prev >= bl_prev and bs_now < bl_now:
                bs = Signal.SHORT

            if bs != Signal.NEUTRAL:
                pending[pair] = (bs, PENDING_WINDOW)
            if pair not in pending:
                continue
            p_dir, p_days = pending[pair]
            if p_days <= 0:
                del pending[pair]
                continue
            cp = df['close'].iat[idx]
            bv = bl.iat[idx]
            if bv != bv:
                continue
            if p_dir == Signal.LONG and cp <= bv:
                del pending[pair]
                continue
            if p_dir == Signal.SHORT and cp >= bv:
                del pending[pair]
                continue

            cci_val = df['cci'].iat[idx]
            if pd.isna(cci_val):
                pending[pair] = (p_dir, p_days - 1)
                continue
            c1_sig = Signal.LONG if cci_val > 0 else (Signal.SHORT if cci_val < 0 else Signal.NEUTRAL)
            if c1_sig != p_dir:
                pending[pair] = (p_dir, p_days - 1)
                continue

            stoch_k = df['stoch_k'].iat[idx] if 'stoch_k' in df.columns else None
            stoch_d = df['stoch_d'].iat[idx] if 'stoch_d' in df.columns else None
            if stoch_k is None or stoch_d is None or pd.isna(stoch_k) or pd.isna(stoch_d):
                pending[pair] = (p_dir, p_days - 1)
                continue
            if p_dir == Signal.LONG and not (stoch_k > stoch_d):
                pending[pair] = (p_dir, p_days - 1)
                continue
            if p_dir == Signal.SHORT and not (stoch_k < stoch_d):
                pending[pair] = (p_dir, p_days - 1)
                continue

            if not volume_ind.has_volume(df, idx):
                pending[pair] = (p_dir, p_days - 1)
                continue

            atr = df['atr'].iat[idx]
            if atr != atr or atr <= 0:
                continue

            if MAX_DIST > 0 and abs(cp - bv) / atr > MAX_DIST:
                pending[pair] = (p_dir, p_days - 1)
                continue

            # News-Filter: kein Entry am Tag von Zinsentscheidungen/NFP
            if blocked_dates is not None and is_blocked(pair, date, blocked_dates):
                pending[pair] = (p_dir, p_days - 1)
                continue

            sl = cp - atr * SL_ATR if p_dir == Signal.LONG else cp + atr * SL_ATR
            trade = Trade(pair=pair, entry_date=date, entry_price=cp,
                          direction=p_dir, initial_sl=sl, atr_at_entry=atr)
            trade.risk_used = BASE_RISK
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


def classify_result(trade):
    """Classify trade result."""
    pnl = trade.total_pnl_percent or 0
    if pnl > 0.001:
        return 'WIN'
    elif pnl < -0.001:
        return 'LOSS'
    else:
        return 'BE'


def export_alle_trades_csv(trades, filepath):
    """Export all trades as semicolon-separated CSV."""
    lines = ['pair;direction;entry_date;exit_date;exit_price;free_date;entry_price;initial_sl;atr_at_entry;exit_reason;risk_used;pnl_percent;r_multiple;holding_days;result']
    for t in sorted(trades, key=lambda x: (x.pair, x.entry_date)):
        direction = 'LONG' if t.direction == Signal.LONG else 'SHORT'
        entry_date = t.entry_date.strftime('%Y-%m-%d')
        exit_date = t.exit_date.strftime('%Y-%m-%d') if t.exit_date else ''
        exit_price = f'{t.exit_price}' if t.exit_price else ''
        entry_price = f'{t.entry_price}'
        initial_sl = f'{t.initial_sl}'
        atr = f'{t.atr_at_entry}'
        exit_reason = t.exit_reason or ''
        risk_used = f'{t.risk_used * 100:.1f}' if t.risk_used else '2.0'
        pnl = t.total_pnl_percent * 100 if t.total_pnl_percent else 0
        sl_dist = abs(t.entry_price - t.initial_sl)
        r_mult = pnl / (t.risk_used * 100) if t.risk_used and t.risk_used > 0 else 0
        holding = (t.exit_date - t.entry_date).days if t.exit_date else 0
        result = classify_result(t)
        lines.append(f'{t.pair};{direction};{entry_date};{exit_date};{exit_price};;{entry_price};{initial_sl};{atr};{exit_reason};{risk_used};{pnl:.1f};{r_mult:.1f};{holding};{result}')
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))


def export_pair_csv(trades, pair, filepath):
    """Export trades for a single pair."""
    pair_trades = [t for t in trades if t.pair == pair]
    export_alle_trades_csv(pair_trades, filepath)


def calc_yearly_stats(trades, eq):
    """Calculate yearly statistics."""
    yearly = {}
    # Group trades by year
    for t in trades:
        y = t.entry_date.year
        if y not in yearly:
            yearly[y] = {'trades': [], 'wins': 0, 'losses': 0}
        yearly[y]['trades'].append(t)
        pnl = t.total_pnl_percent or 0
        if pnl > 0.001:
            yearly[y]['wins'] += 1
        else:
            yearly[y]['losses'] += 1

    # Calculate equity at year boundaries from equity curve
    eq_df = pd.DataFrame(eq)
    eq_df['year'] = eq_df['date'].apply(lambda x: x.year)

    year_stats = []
    for y in sorted(yearly.keys()):
        info = yearly[y]
        n = len(info['trades'])
        w = info['wins']
        l = n - w
        wr = w / n * 100 if n > 0 else 0

        # PF
        total_win = sum((t.total_pnl_percent or 0) * 100 for t in info['trades'] if (t.total_pnl_percent or 0) > 0)
        total_loss = abs(sum((t.total_pnl_percent or 0) * 100 for t in info['trades'] if (t.total_pnl_percent or 0) <= 0))
        pf = total_win / total_loss if total_loss > 0 else 0

        # Equity at year start/end from eq curve
        year_eq = eq_df[eq_df['year'] == y]
        if len(year_eq) > 0:
            start_eq = year_eq['equity'].iloc[0]
            end_eq = year_eq['equity'].iloc[-1]
        else:
            start_eq = end_eq = 0

        ret = (end_eq / start_eq - 1) * 100 if start_eq > 0 else 0

        # Max DD within year
        peak = start_eq
        max_dd = 0
        for _, row in year_eq.iterrows():
            e = row['equity']
            if e > peak:
                peak = e
            dd = (e - peak) / peak * 100 if peak > 0 else 0
            max_dd = min(max_dd, dd)

        phase = 'IS' if y <= 2018 else 'OOS'
        year_stats.append({
            'year': y, 'trades': n, 'wins': w, 'losses': l,
            'wr': wr, 'pf': pf, 'return': ret, 'max_dd': max_dd,
            'start_eq': start_eq, 'end_eq': end_eq, 'phase': phase
        })

    return year_stats


def calc_pair_stats(trades):
    """Calculate per-pair statistics."""
    pair_data = {}
    for t in trades:
        if t.pair not in pair_data:
            pair_data[t.pair] = {'is': [], 'oos': []}
        phase = 'is' if t.entry_date.year <= 2018 else 'oos'
        pair_data[t.pair][phase].append(t)

    pair_stats = []
    for pair in sorted(pair_data.keys()):
        for phase_key, phase_trades in [('is', pair_data[pair]['is']), ('oos', pair_data[pair]['oos'])]:
            n = len(phase_trades)
            w = sum(1 for t in phase_trades if (t.total_pnl_percent or 0) > 0.001)
            l = n - w
            wr = w / n * 100 if n > 0 else 0
            pnl = sum((t.total_pnl_percent or 0) * 100 for t in phase_trades)
            pair_stats.append({
                'pair': pair, 'phase': phase_key,
                'trades': n, 'wins': w, 'losses': l,
                'wr': wr, 'pnl': pnl
            })

    return pair_stats


def write_strategie_txt(filepath):
    """Write strategy documentation."""
    lines = [
        '=' * 80,
        '  NNFX STRATEGIE - DOKUMENTATION',
        f'  Stand: {datetime.now().strftime("%Y-%m-%d")}',
        '=' * 80,
        '',
        '',
        '1. STRATEGIE-UEBERSICHT',
        '========================',
        '',
        '  Typ:              NNFX (No Nonsense Forex) Algorithmus',
        '  Timeframe:        Daily (D1) + 1H fuer BE/Intrabar',
        '  Maerkte:          23 Forex-Paare',
        '  Startkapital:     10.000',
        '  Backtest-Zeitraum: 2010-2025 (IS: 2010-2018, OOS: 2019-2025)',
        '',
        '',
        '2. INDIKATOREN',
        '===============',
        '',
        '  Baseline:         ALMA (Arnaud Legoux Moving Average)',
        '                    - Periode: 70',
        '                    - Offset: 0.85',
        '                    - Sigma: 6',
        '',
        '  C1 (Confirmation): CCI (Commodity Channel Index)',
        '                    - Periode: 20',
        '                    - Signal: CCI > 0 = LONG, CCI < 0 = SHORT',
        '',
        '  C2 (Confirmation): Stochastic Oscillator',
        '                    - K-Periode: 14',
        '                    - D-Periode: 3',
        '                    - Smoothing: 5',
        '                    - Signal: K > D = LONG, K < D = SHORT',
        '',
        '  Volume:           WAE (Waddah Attar Explosion)',
        '                    - Default Parameter',
        '                    - Signal: Volume vorhanden = Bestaetigung',
        '',
        '  Exit-Indikator:   Keiner',
        '',
        '',
        '3. ENTRY-LOGIK (Pending Signal, 7 Tage)',
        '=========================================',
        '',
        '  Schritt 1: ALMA Cross erkennen',
        '  - Preis kreuzt ALMA(70) von unten nach oben = LONG Signal',
        '  - Preis kreuzt ALMA(70) von oben nach unten = SHORT Signal',
        '  - Dieses Signal bleibt fuer 7 Tage aktiv (Pending)',
        '',
        '  Schritt 2: Bestaetigung abwarten (innerhalb 7 Tagen)',
        '  Alle 3 Bedingungen muessen gleichzeitig erfuellt sein:',
        '  a) CCI(20) > 0 (fuer LONG) bzw. CCI(20) < 0 (fuer SHORT)',
        '  b) Stochastic K > D (fuer LONG) bzw. K < D (fuer SHORT)',
        '  c) WAE zeigt Volume',
        '',
        '  Schritt 3: Zusaetzliche Filter',
        '  - Preis muss weiterhin auf richtiger Seite der ALMA sein',
        '  - Abstand Preis-zu-ALMA darf max. 3.0 ATR betragen (MaxDist)',
        '  - Freitags-Pause: Am Freitag wird der gesamte Entry-Prozess eingefroren',
        '    (kein Cross, keine Confirmation, keine Invalidierung, kein Entry)',
        '  - News-Filter: Kein Entry am Tag von Zentralbank-Zinsentscheidungen oder NFP',
        '    (FOMC, ECB, BOE, BOJ, RBA, RBNZ, BOC, SNB + Non-Farm Payrolls)',
        '    Nur betroffene Paare werden geblockt (Base oder Quote Waehrung)',
        '  - Kein Entry wenn das Paar bereits einen offenen Trade hat',
        '    (inkl. "blockierter" Paare im PARTIAL-State)',
        '',
        '  Schritt 4: Trade oeffnen',
        '  - Entry: Close-Preis des aktuellen Tages',
        '  - Stop-Loss: 0.75 ATR vom Entry entfernt',
        '  - Positionsgroesse: basierend auf 2% Risk (flat)',
        '',
        '',
        '4. EXIT-LOGIK',
        '==============',
        '',
        '  a) Breakeven-SL (0.10 ATR Trigger, 0.05 ATR Buffer):',
        '     - Nur aktiv zwischen 06:00 und 24:00 UTC (Session-Filter)',
        '     - Wenn Preis intrabar 0.10 ATR in Gewinnrichtung laeuft,',
        '       wird SL auf Entry - 0.05 ATR (LONG) bzw. Entry + 0.05 ATR (SHORT) gesetzt',
        '     - Buffer schuetzt vor Spread/Slippage-bedingtem BE-Exit',
        '',
        '  b) Stop-Loss (0.75 ATR):',
        '     - Wird intrabar geprueft (1H Kerzen wenn verfuegbar)',
        '     - LONG: Low <= SL, SHORT: High >= SL',
        '     - Verlust = -2% (Risk pro Trade)',
        '',
        '  c) Take-Profit (2.0 ATR):',
        '     - Wird intrabar geprueft',
        '     - Bei TP: 100% der Position wird geschlossen (Full Close)',
        '     - Gewinn = Risk * (TP / SL) = 2% * 2.67 = +5.33%',
        '',
        '  d) Nach TP-Hit (PARTIAL-State):',
        '     - Trade wechselt in PARTIAL-State (0% verbleibend)',
        '     - SL wird auf Break-Even (Entry-Preis) gesetzt',
        '     - Trailing Stop bei 2.0 ATR wird aktiviert',
        '     - Dieser Mechanismus BLOCKIERT das Paar fuer neue Trades',
        '     - Verhindert schlechte Re-Entries',
        '',
        '  Reihenfolge pro 1H-Kerze: SL-Check -> TP-Check -> BE-Check',
        '',
        '',
        '5. RISK MANAGEMENT',
        '====================',
        '',
        '  Risk pro Trade:   2.0% (flat, kein DD-Throttle)',
        '  Kein DD-Throttle: Analyse zeigte dass Trades im Drawdown BESSER performen',
        '                    (PF 1.47 im DD vs 1.32 ausserhalb)',
        '                    DD-Throttle schadet daher der Recovery',
        '',
        '',
        '6. PAARE (23)',
        '==============',
        '',
        '  AUDCAD   AUDJPY   AUDNZD   AUDUSD   CADCHF',
        '  CADJPY   CHFJPY   EURAUD   EURCAD   EURGBP',
        '  EURJPY   EURNZD   EURUSD   GBPAUD   GBPCAD',
        '  GBPCHF   GBPJPY   GBPNZD   NZDCHF   NZDJPY',
        '  NZDUSD   USDCAD   USDJPY',
        '',
        '  Eliminierte Paare (negativ oder zu schwach bei SL=0.75):',
        '  - NZDCAD: PnL -21.7%, PF=0.79',
        '  - EURCHF: PnL -12.0%, PF=0.86',
        '  - GBPUSD: PnL +7.2%, PF=1.09 (zu schwach)',
        '  - USDCHF: PnL +7.4%, PF=1.08 (zu schwach)',
        '  - AUDCHF: PnL +8.0%, PF=1.10 (zu schwach)',
        '',
        '',
        '7. GETESTETE OPTIMIERUNGEN',
        '============================',
        '',
        '  | Test                                    | Ergebnis           |',
        '  |-----------------------------------------|--------------------|',
        '  | Exit-Indikatoren (Rex,ASH,SSL,HalfTrend)| Alle SCHLECHTER    |',
        '  | CCI Thresholds (>25,>50,>75,>100,>150)  | Alle SCHLECHTER    |',
        '  | Full-Close-Bug Fix                       | SCHLECHTER         |',
        '  | Trailing vs Full Close                   | Full Close BESSER  |',
        '  | Stochastic Params (36 Kombis)            | Smooth=5 BESSER    |',
        '  | Pending Signal (1-10 Tage)              | 7 Tage gewaehlt    |',
        '  | Risk-Skalierung (6 Methoden)            | Flat 2% BESSER     |',
        '  | DD-Throttle (23 Varianten)               | Ohne BESSER        |',
        '  | Alternative Baselines (30 Kombis)        | ALMA(70) BESSER    |',
        '  | SL Optimierung (0.25-2.50 ATR)           | SL=0.75 optimal    |',
        '  | Breakeven SL (0.10-1.50 ATR)             | BE@0.10 Intra BEST |',
        '  | 1H BE Session-Filter (429 Configs)       | 06-24 UTC, Buf=0.05|',
        '  | ATR Period (5-20)                         | ATR(14) optimal    |',
        '  | Pair Correlation Risk                     | Nicht uebernommen  |',
        '  | 24 vs 28 Paare                           | 24 Paare BESSER    |',
        '  | Win-Based Risk (40 Configs)              | Flat 2% BESSER     |',
        '  | Gold/Silver                               | Nicht profitabel   |',
        '  | Pair Eliminierung Runde 2                 | 23 Paare optimal   |',
        '  | TP Re-Optimierung (SL=0.75)              | TP=2.0 bestaetigt  |',
        '  | Risk% Optimierung (0.25-3%)              | 2% bestaetigt      |',
        '  | SL/TP Grid ohne BE (35 Configs)           | Ohne BE schlechter |',
        '  | SL/TP Grid mit BE (41 Configs)            | SL=0.75/TP=2.0 opt|',
        '  | ALMA Exit + BE                            | Marginal, nicht ueb|',
        '  | Range-Bound Filter (35 Configs)           | Marginal, nicht ueb|',
        '  | MinDist Filter (15 Configs)               | Alle SCHLECHTER    |',
        '  | Saison-/Monatsfilter                      | Inkonsistent       |',
        '  | Max offene Trades (13 Configs)            | Nicht uebernommen  |',
        '  | News alle High Impact                     | Zu viel gefiltert  |',
        '  | News Rate+NFP nur News-Tag                | BESSER, uebernommen|',
        '',
        '',
        '=' * 80,
    ]
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))


def write_ergebnisse_txt(filepath, trades, eq, final_capital, year_stats, pair_stats):
    """Write results file."""
    # Overall metrics
    m = calc_metrics(trades, eq, final_capital)
    ratio = m['cagr'] / abs(m['max_drawdown']) if m['max_drawdown'] != 0 else 0

    # IS/OOS split
    is_trades = [t for t in trades if t.entry_date.year <= 2018]
    oos_trades = [t for t in trades if t.entry_date.year > 2018]

    # IS metrics
    is_eq_list = []
    is_cap = config.INITIAL_CAPITAL
    for t in sorted(is_trades, key=lambda x: x.entry_date):
        is_cap += is_cap * (t.total_pnl_percent or 0)
        is_eq_list.append({'date': t.entry_date, 'equity': is_cap})
    is_m = calc_metrics(is_trades, is_eq_list, is_cap) if is_trades else {}

    # OOS metrics (starting from IS end capital)
    oos_eq_list = []
    oos_cap = is_cap
    oos_start_cap = is_cap
    for t in sorted(oos_trades, key=lambda x: x.entry_date):
        oos_cap += oos_cap * (t.total_pnl_percent or 0)
        oos_eq_list.append({'date': t.entry_date, 'equity': oos_cap})

    # Count trade types
    tp_wins = sum(1 for t in trades if (t.total_pnl_percent or 0) > 0.001)
    sl_losses = sum(1 for t in trades if (t.total_pnl_percent or 0) < -0.001)
    be_exits = len(trades) - tp_wins - sl_losses

    # Per-pair PnL
    pair_pnls = {}
    for t in trades:
        if t.pair not in pair_pnls:
            pair_pnls[t.pair] = 0
        pair_pnls[t.pair] += (t.total_pnl_percent or 0) * 100
    best_pair = max(pair_pnls, key=pair_pnls.get)
    worst_pair = min(pair_pnls, key=pair_pnls.get)

    # Avg holding time
    holding_days = [(t.exit_date - t.entry_date).days for t in trades if t.exit_date]
    avg_hold = np.mean(holding_days) if holding_days else 0
    med_hold = np.median(holding_days) if holding_days else 0

    n_years = 16
    trades_per_year = len(trades) / n_years

    lines = [
        '=' * 80,
        '  NNFX STRATEGIE - ERGEBNISSE',
        f'  Stand: {datetime.now().strftime("%Y-%m-%d")}',
        '=' * 80,
        '',
        '',
        '1. STRATEGIE-KONFIGURATION',
        '============================',
        '',
        '  Baseline:         ALMA(70)',
        '  C1:               CCI(20)',
        '  C2:               Stochastic(14,3,5)',
        '  Volume:           WAE',
        '  Entry:            Pending(7d), Freitags-Pause, MaxDist 3.0 ATR, News-Filter',
        '  SL:               0.75 ATR',
        '  TP:               2.0 ATR (Full Close 100%)',
        '  Breakeven-SL:     0.10 ATR Trigger, 0.05 ATR Buffer, 06-24 UTC Session',
        '  Trailing:         2.0 ATR (nach TP-Hit, PARTIAL-State blockiert Paar)',
        '  Risk:             2.0% flat (kein DD-Throttle)',
        f'  Paare:            {len(ACTIVE_PAIRS)} Forex-Paare',
        '  Startkapital:     10.000',
        '',
        '',
        '2. GESAMT-ERGEBNISSE (2010-2025)',
        '=================================',
        '',
        f'  Metrik                        GESAMT (2010-2025)',
        f'  ----------------------       --------------------',
        f'  CAGR                              {m["cagr"]:+.1f}%',
        f'  Max Drawdown                      {m["max_drawdown"]:.1f}%',
        f'  CAGR/DD Ratio                      {ratio:.2f}',
        f'  Profit Factor                      {m["profit_factor"]:.2f}',
        f'  Win Rate                           {m["win_rate"]:.1f}%',
        f'  Trades                              {m["total_trades"]}',
        f'  Endkapital                   {final_capital:,.0f}',
        '',
        f'  TP Wins:          {tp_wins}  ({tp_wins/len(trades)*100:.1f}%)',
        f'  SL Losses:        {sl_losses}  ({sl_losses/len(trades)*100:.1f}%)',
        f'  BE Exits (0%):    {be_exits}  ({be_exits/len(trades)*100:.1f}%)',
        f'  Total:            {len(trades)}',
        '',
        f'  Bestes Paar:    {best_pair}  ({pair_pnls[best_pair]:+.1f}%)',
        f'  Schwaechstes:   {worst_pair}  ({pair_pnls[worst_pair]:+.1f}%)',
        '',
        '',
        '3. TRADE-STATISTIKEN',
        '======================',
        '',
        f'  Haltezeit:',
        f'    Durchschnitt:     {avg_hold:.1f} Tage',
        f'    Median:           {med_hold:.0f} Tage',
        '',
        f'  Frequenz:',
        f'    Pro Jahr:         {trades_per_year:.0f} Trades',
        f'    Pro Monat:        {trades_per_year/12:.1f} Trades',
        '',
        '',
        '4. JAHR-FUER-JAHR ERGEBNISSE',
        '==============================',
        '',
        f'    Jahr |  Trades   Wins  Losses     WR     PF |   Return   Max DD |     Start Eq       End Eq | Phase',
        f'  ------ | ------- ------ ------- ------ ------ | -------- -------- | ------------ ------------ | -----',
    ]

    for ys in year_stats:
        lines.append(
            f'    {ys["year"]} |  {ys["trades"]:>5}  {ys["wins"]:>5}  {ys["losses"]:>5}  '
            f'{ys["wr"]:>5.1f}%  {ys["pf"]:>4.2f} |  {ys["return"]:>+7.1f}%  {ys["max_dd"]:>+6.1f}% | '
            f'{ys["start_eq"]:>12,.0f} {ys["end_eq"]:>12,.0f} |   {ys["phase"]:>3s}'
        )

    pos_years = sum(1 for ys in year_stats if ys['return'] > 0)
    best_year = max(year_stats, key=lambda x: x['return'])
    worst_year = min(year_stats, key=lambda x: x['return'])
    is_avg = np.mean([ys['return'] for ys in year_stats if ys['phase'] == 'IS'])
    oos_avg = np.mean([ys['return'] for ys in year_stats if ys['phase'] == 'OOS'])

    lines.extend([
        '',
        f'  Positive Jahre:   {pos_years} von {len(year_stats)} ({pos_years/len(year_stats)*100:.0f}%)',
        f'  Bestes Jahr:      {best_year["year"]} ({best_year["return"]:+.1f}%)',
        f'  Schwaechstes:     {worst_year["year"]} ({worst_year["return"]:+.1f}%)',
        f'  Avg Return IS:    {is_avg:+.1f}% pro Jahr',
        f'  Avg Return OOS:   {oos_avg:+.1f}% pro Jahr',
        '',
        '',
        '5. PER-PAIR ERGEBNISSE',
        '========================',
        '',
        '  Pair       |     --- IS (2010-2018) ---     |    --- OOS (2019-2025) ---     |         --- GESAMT ---',
        '             |    Tr    W    L     WR      PnL |    Tr    W    L     WR      PnL |    Tr    W    L     WR      PnL',
        '  ---------- | ----- ---- ---- ------ -------- | ----- ---- ---- ------ -------- | ----- ---- ---- ------ --------',
    ])

    # Build per-pair table
    pair_is = {}
    pair_oos = {}
    for ps in pair_stats:
        if ps['phase'] == 'is':
            pair_is[ps['pair']] = ps
        else:
            pair_oos[ps['pair']] = ps

    total_is_tr = total_is_w = total_is_l = 0
    total_oos_tr = total_oos_w = total_oos_l = 0
    total_is_pnl = total_oos_pnl = 0

    for pair in sorted(ACTIVE_PAIRS):
        is_p = pair_is.get(pair, {'trades': 0, 'wins': 0, 'losses': 0, 'wr': 0, 'pnl': 0})
        oos_p = pair_oos.get(pair, {'trades': 0, 'wins': 0, 'losses': 0, 'wr': 0, 'pnl': 0})

        total_tr = is_p['trades'] + oos_p['trades']
        total_w = is_p['wins'] + oos_p['wins']
        total_l = is_p['losses'] + oos_p['losses']
        total_wr = total_w / total_tr * 100 if total_tr > 0 else 0
        total_pnl = is_p['pnl'] + oos_p['pnl']

        total_is_tr += is_p['trades']
        total_is_w += is_p['wins']
        total_is_l += is_p['losses']
        total_is_pnl += is_p['pnl']
        total_oos_tr += oos_p['trades']
        total_oos_w += oos_p['wins']
        total_oos_l += oos_p['losses']
        total_oos_pnl += oos_p['pnl']

        lines.append(
            f'  {pair:<9}  | {is_p["trades"]:>5} {is_p["wins"]:>4} {is_p["losses"]:>4} {is_p["wr"]:>5.1f}% {is_p["pnl"]:>+7.1f}% '
            f'| {oos_p["trades"]:>5} {oos_p["wins"]:>4} {oos_p["losses"]:>4} {oos_p["wr"]:>5.1f}% {oos_p["pnl"]:>+7.1f}% '
            f'| {total_tr:>5} {total_w:>4} {total_l:>4} {total_wr:>5.1f}% {total_pnl:>+7.1f}%'
        )

    total_tr_all = total_is_tr + total_oos_tr
    total_w_all = total_is_w + total_oos_w
    total_l_all = total_is_l + total_oos_l
    total_wr_is = total_is_w / total_is_tr * 100 if total_is_tr > 0 else 0
    total_wr_oos = total_oos_w / total_oos_tr * 100 if total_oos_tr > 0 else 0
    total_wr_all = total_w_all / total_tr_all * 100 if total_tr_all > 0 else 0

    lines.extend([
        '  ---------- | ----- ---- ---- ------ -------- | ----- ---- ---- ------ -------- | ----- ---- ---- ------ --------',
        f'  TOTAL      | {total_is_tr:>5} {total_is_w:>4} {total_is_l:>4} {total_wr_is:>5.1f}% {total_is_pnl:>+7.1f}% '
        f'| {total_oos_tr:>5} {total_oos_w:>4} {total_oos_l:>4} {total_wr_oos:>5.1f}% {total_oos_pnl:>+7.1f}% '
        f'| {total_tr_all:>5} {total_w_all:>4} {total_l_all:>4} {total_wr_all:>5.1f}% {total_is_pnl+total_oos_pnl:>+7.1f}%',
        '',
        '',
        '=' * 80,
    ])

    with open(filepath, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))


def write_pair_summary_txt(filepath, pair_stats, year_stats):
    """Write pair summary file."""
    lines = [
        '=' * 130,
        '  PER-PAIR ERGEBNISSE - NNFX Strategie',
        '  ALMA(70) + CCI(20) + Stoch(14,3,5) + WAE | SL=0.75 ATR | BE@0.10/0.05 06-24UTC | Pending(7d) | 2% flat Risk',
        '=' * 130,
        '',
        '  Pair       |     --- IS (2010-2018) ---     |    --- OOS (2019-2025) ---     |         --- GESAMT ---        ',
        '             |    Tr    W    L     WR      PnL |    Tr    W    L     WR      PnL |    Tr    W    L     WR      PnL',
        '  ---------- | ----- ---- ---- ------ -------- | ----- ---- ---- ------ -------- | ----- ---- ---- ------ --------',
    ]

    pair_is = {}
    pair_oos = {}
    for ps in pair_stats:
        if ps['phase'] == 'is':
            pair_is[ps['pair']] = ps
        else:
            pair_oos[ps['pair']] = ps

    total_is_tr = total_is_w = total_is_l = 0
    total_oos_tr = total_oos_w = total_oos_l = 0
    total_is_pnl = total_oos_pnl = 0

    for pair in sorted(ACTIVE_PAIRS):
        is_p = pair_is.get(pair, {'trades': 0, 'wins': 0, 'losses': 0, 'wr': 0, 'pnl': 0})
        oos_p = pair_oos.get(pair, {'trades': 0, 'wins': 0, 'losses': 0, 'wr': 0, 'pnl': 0})

        total_tr = is_p['trades'] + oos_p['trades']
        total_w = is_p['wins'] + oos_p['wins']
        total_l = is_p['losses'] + oos_p['losses']
        total_wr = total_w / total_tr * 100 if total_tr > 0 else 0
        total_pnl = is_p['pnl'] + oos_p['pnl']

        total_is_tr += is_p['trades']
        total_is_w += is_p['wins']
        total_is_l += is_p['losses']
        total_is_pnl += is_p['pnl']
        total_oos_tr += oos_p['trades']
        total_oos_w += oos_p['wins']
        total_oos_l += oos_p['losses']
        total_oos_pnl += oos_p['pnl']

        lines.append(
            f'  {pair:<9}  | {is_p["trades"]:>5} {is_p["wins"]:>4} {is_p["losses"]:>4} {is_p["wr"]:>5.1f}% {is_p["pnl"]:>+7.1f}% '
            f'| {oos_p["trades"]:>5} {oos_p["wins"]:>4} {oos_p["losses"]:>4} {oos_p["wr"]:>5.1f}% {oos_p["pnl"]:>+7.1f}% '
            f'| {total_tr:>5} {total_w:>4} {total_l:>4} {total_wr:>5.1f}% {total_pnl:>+7.1f}%'
        )

    total_tr_all = total_is_tr + total_oos_tr
    total_w_all = total_is_w + total_oos_w
    total_l_all = total_is_l + total_oos_l
    total_wr_is = total_is_w / total_is_tr * 100 if total_is_tr > 0 else 0
    total_wr_oos = total_oos_w / total_oos_tr * 100 if total_oos_tr > 0 else 0
    total_wr_all = total_w_all / total_tr_all * 100 if total_tr_all > 0 else 0

    lines.extend([
        '  ---------- | ----- ---- ---- ------ -------- | ----- ---- ---- ------ -------- | ----- ---- ---- ------ --------',
        f'  TOTAL      | {total_is_tr:>5} {total_is_w:>4} {total_is_l:>4} {total_wr_is:>5.1f}% {total_is_pnl:>+7.1f}% '
        f'| {total_oos_tr:>5} {total_oos_w:>4} {total_oos_l:>4} {total_wr_oos:>5.1f}% {total_oos_pnl:>+7.1f}% '
        f'| {total_tr_all:>5} {total_w_all:>4} {total_l_all:>4} {total_wr_all:>5.1f}% {total_is_pnl+total_oos_pnl:>+7.1f}%',
    ])

    # Add yearly summary
    lines.extend([
        '',
        '',
        '=' * 130,
        '  JAHR-PRO-JAHR SUMMARY',
        '=' * 130,
        '',
        f'    Jahr |  Trades   Wins  Losses     WR     PF |   Return   Max DD |     Start Eq       End Eq | Phase',
        f'  ------ | ------- ------ ------- ------ ------ | -------- -------- | ------------ ------------ | -----',
    ])

    for ys in year_stats:
        lines.append(
            f'    {ys["year"]} |  {ys["trades"]:>5}  {ys["wins"]:>5}  {ys["losses"]:>5}  '
            f'{ys["wr"]:>5.1f}%  {ys["pf"]:>4.2f} |  {ys["return"]:>+7.1f}%  {ys["max_dd"]:>+6.1f}% | '
            f'{ys["start_eq"]:>12,.0f} {ys["end_eq"]:>12,.0f} |   {ys["phase"]:>3s}'
        )

    lines.append('')

    with open(filepath, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))


def plot_equity_curve(eq, filepath):
    """Plot equity curve."""
    eq_df = pd.DataFrame(eq)
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.semilogy(eq_df['date'], eq_df['equity'], 'b-', linewidth=1)
    ax.set_title('Equity Curve - ALMA(70) + CCI(20) + Stoch(14,3,5) + WAE\n'
                 'SL=0.75 ATR | 23 Paare | 2% flat Risk | News-Filter', fontsize=12)
    ax.set_xlabel('Datum')
    ax.set_ylabel('Equity (log scale)')
    ax.grid(True, alpha=0.3)
    ax.axvline(pd.Timestamp('2019-01-01'), color='red', linestyle='--', alpha=0.5, label='IS/OOS Split')
    ax.legend()
    fig.tight_layout()
    fig.savefig(filepath, dpi=150)
    plt.close(fig)


def plot_yearly_returns(year_stats, filepath):
    """Plot yearly returns bar chart."""
    years = [ys['year'] for ys in year_stats]
    returns = [ys['return'] for ys in year_stats]
    colors = ['#2196F3' if ys['phase'] == 'IS' else '#FF9800' for ys in year_stats]

    fig, ax = plt.subplots(figsize=(14, 7))
    bars = ax.bar(years, returns, color=colors, edgecolor='black', linewidth=0.5)
    ax.set_title('Jaehrliche Returns - ALMA(70) + CCI(20) + Stoch(14,3,5) + WAE\n'
                 'SL=0.75 ATR | 23 Paare | 2% flat Risk | News-Filter', fontsize=12)
    ax.set_xlabel('Jahr')
    ax.set_ylabel('Return (%)')
    ax.grid(True, alpha=0.3, axis='y')
    ax.axhline(0, color='black', linewidth=0.5)

    # Add value labels
    for bar, ret in zip(bars, returns):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 2,
                f'{ret:+.0f}%', ha='center', va='bottom', fontsize=8)

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='#2196F3', label='IS (2010-2018)'),
                       Patch(facecolor='#FF9800', label='OOS (2019-2025)')]
    ax.legend(handles=legend_elements)

    fig.tight_layout()
    fig.savefig(filepath, dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    t0 = datetime.now()
    print('=' * 80)
    print('  EXPORT: Aktualisierte Ergebnisse (mit News-Filter)')
    print('=' * 80)

    print('\n[1] Lade Daten...')
    all_data = load_all_pairs('data')

    baseline = BASELINES['alma'](period=70)
    c1 = CONFIRMATIONS['cci'](period=20)
    c2 = CONFIRMATIONS['stochastic'](k_period=14, d_period=3, smooth=5)
    volume_ind = VOLUME_INDICATORS['wae']()

    all_dates_global = sorted(set().union(*[
        set(all_data[p].index.tolist()) for p in ALL_PAIRS if p in all_data
    ]))

    print('[2] Lade 1H Daten...')
    h1_all = load_1h_with_hours('data/1HCSV')
    print(f'  {len(h1_all)} Paare mit 1H Daten geladen')

    print('[3] Berechne Indikatoren...')
    prepared = {}
    date_idx_maps = {}
    for pair in ALL_PAIRS:
        if pair not in all_data:
            continue
        df = all_data[pair].copy()
        df['atr'] = calculate_atr(df, config.ATR_PERIOD)
        df = baseline.calculate(df)
        df = c1.calculate(df)
        df = c2.calculate(df)
        df = volume_ind.calculate(df)
        prepared[pair] = df
        date_idx_maps[pair] = {d: i for i, d in enumerate(df.index)}

    print('[4] Lade News-Kalender...')
    news_dates = load_news_calendar('data/forex_factory_calendar.csv', 'rate_nfp')
    blocked = build_blocked_dates(news_dates, days_before=0, days_after=0)
    total_news = sum(len(v) for v in news_dates.values())
    print(f'  {total_news} News-Tage geladen (Rate+NFP, nur News-Tag)')

    print('[5] Backtest (mit News-Filter)...')
    trades, eq, final_capital = backtest_full(prepared, date_idx_maps, all_dates_global, h1_all, blocked)
    m = calc_metrics(trades, eq, final_capital)
    ratio = m['cagr'] / abs(m['max_drawdown']) if m['max_drawdown'] != 0 else 0
    print(f'  CAGR={m["cagr"]:+.1f}% DD={m["max_drawdown"]:.1f}% PF={m["profit_factor"]:.2f} '
          f'C/D={ratio:.2f} Trades={m["total_trades"]} WR={m["win_rate"]:.1f}%')
    print(f'  Endkapital: {final_capital:,.0f}')

    print(f'\n[6] Exportiere Dateien nach {OUTPUT_DIR}...')
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Strategie
    write_strategie_txt(OUTPUT_DIR / 'strategie.txt')
    print('  strategie.txt geschrieben')

    # Yearly + Pair stats
    year_stats = calc_yearly_stats(trades, eq)
    pair_stats = calc_pair_stats(trades)

    # Ergebnisse
    write_ergebnisse_txt(OUTPUT_DIR / 'ergebnisse.txt', trades, eq, final_capital, year_stats, pair_stats)
    print('  ergebnisse.txt geschrieben')

    # Pair summary
    write_pair_summary_txt(OUTPUT_DIR / 'pair_summary.txt', pair_stats, year_stats)
    print('  pair_summary.txt geschrieben')

    # All trades CSV
    export_alle_trades_csv(trades, OUTPUT_DIR / 'alle_trades.csv')
    print(f'  alle_trades.csv geschrieben ({len(trades)} Trades)')

    # Per-pair CSVs
    trades_dir = OUTPUT_DIR / 'trades_per_pair'
    trades_dir.mkdir(parents=True, exist_ok=True)

    # Remove old CSVs for eliminated pairs
    for old_csv in trades_dir.glob('*.csv'):
        old_csv.unlink()

    for pair in sorted(ACTIVE_PAIRS):
        export_pair_csv(trades, pair, trades_dir / f'{pair}.csv')
    print(f'  {len(ACTIVE_PAIRS)} Paar-CSVs geschrieben')

    # Plots
    plot_equity_curve(eq, OUTPUT_DIR / 'equity_curve.png')
    print('  equity_curve.png geschrieben')

    plot_yearly_returns(year_stats, OUTPUT_DIR / 'yearly_returns.png')
    print('  yearly_returns.png geschrieben')

    elapsed = (datetime.now() - t0).total_seconds()
    print(f'\n  Gesamtzeit: {elapsed:.0f}s')
    print('=' * 80)
    print('  EXPORT ABGESCHLOSSEN')
    print('=' * 80)
