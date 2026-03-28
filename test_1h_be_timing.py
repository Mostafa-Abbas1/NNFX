"""
Analyse: WANN (Uhrzeit) passiert der BE-Trigger und BE-Stop?
=============================================================
Fuer die 574 Trades die Daily=Gewinn aber 1H=BE-Exit sind:
- Welche 1H-Candle triggert den BE (0.10 ATR)?
- Welche 1H-Candle stoppt den Trade bei BE?
- Hypothese: Asia Session (00:00-08:00 UTC) triggert BE,
  dann kommt der Preis zurueck, und London/NY treibt weiter
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np
from collections import defaultdict

from data.loader import load_all_pairs
from indicators.base import Signal, calculate_atr
from indicators.baselines import BASELINES
from indicators.confirmations import CONFIRMATIONS
from indicators.volume import VOLUME_INDICATORS
from current_strategy_summary import Trade, TradeState, _close_trade, _close_remaining
from test_rsi_confirmation import calc_metrics
import config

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
BE_TRIGGER = 0.10
BASE_RISK = 0.02
MAX_DIST = 3.0
PENDING_WINDOW = 7
DD_THRESHOLDS = [(-0.15, 0.75), (-0.25, 0.50), (-0.40, 0.25)]


def load_1h_raw(folder='data/1HCSV'):
    """Lade 1H CSV mit Zeitstempel pro Candle."""
    h1_data = {}
    p = Path(folder)
    for pair in ALL_PAIRS:
        f60 = p / f'{pair}60.csv'
        f240 = p / f'{pair}240.csv'
        fp = f60 if f60.exists() else (f240 if f240.exists() else None)
        if fp is None:
            continue
        df = pd.read_csv(fp, sep='\t', header=None,
                         names=['datetime', 'open', 'high', 'low', 'close', 'volume'])
        df['datetime'] = pd.to_datetime(df['datetime'])
        df['date'] = df['datetime'].dt.date
        # Gruppiere nach Datum, behalte datetime
        grouped = {}
        for date_val, group in df.groupby('date'):
            date_ts = pd.Timestamp(date_val)
            g = group.sort_values('datetime').reset_index(drop=True)
            grouped[date_ts] = g
        h1_data[pair] = grouped
    return h1_data


def run_daily_backtest(prepared, all_dates, date_idx_maps, baseline, c1, volume, c2):
    """Daily-only Backtest mit BE=0.10, gibt Trades zurueck."""
    capital = config.INITIAL_CAPITAL
    peak_equity = capital
    trades = []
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
                    elif trade.current_sl < trade.entry_price:
                        be_level = trade.entry_price + BE_TRIGGER * trade.atr_at_entry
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
                    elif trade.current_sl > trade.entry_price:
                        be_level = trade.entry_price - BE_TRIGGER * trade.atr_at_entry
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
            if c1.get_signal(df, idx) != p_dir:
                pending[pair] = (p_dir, p_days - 1)
                continue
            if c2.get_signal(df, idx) != p_dir:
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

    return trades


def analyze_be_timing(daily_trades, h1_raw, prepared, date_idx_maps):
    """
    Fuer jeden Daily-Gewinner: simuliere mit 1H und finde:
    1. Wann (Uhrzeit) wird BE getriggert?
    2. Wann (Uhrzeit) wird der Trade bei BE gestoppt?
    3. Was passiert DANACH - geht der Preis in unsere Richtung?
    """
    # Nur Gewinner-Trades (daily) die mit 1H als BE-Exit enden wuerden
    results = []

    for trade in daily_trades:
        if trade.total_pnl_percent <= 0:
            continue  # Nur Gewinner
        pair = trade.pair
        if pair not in h1_raw:
            continue

        entry_price = trade.entry_price
        atr = trade.atr_at_entry
        direction = trade.direction
        entry_date = trade.entry_date

        be_trigger_level = (entry_price + BE_TRIGGER * atr if direction == Signal.LONG
                            else entry_price - BE_TRIGGER * atr)

        # Simuliere Tag fuer Tag mit 1H
        # Fange am naechsten Tag an (Entry ist am Close)
        check_dates = sorted(h1_raw[pair].keys())
        check_dates = [d for d in check_dates if d > entry_date]

        current_sl = trade.initial_sl
        be_triggered = False
        be_trigger_hour = None
        be_trigger_date = None
        be_stop_hour = None
        be_stop_date = None
        trade_became_be = False

        for date in check_dates:
            h1_df = h1_raw[pair][date]

            for _, candle in h1_df.iterrows():
                hh = candle['high']
                hl = candle['low']
                hour = candle['datetime'].hour

                if direction == Signal.LONG:
                    # SL check
                    if hl <= current_sl:
                        if be_triggered:
                            # Gestoppt bei BE!
                            be_stop_hour = hour
                            be_stop_date = date
                            trade_became_be = True
                        break  # Trade geschlossen

                    # TP check
                    tp = entry_price + atr * TP_ATR
                    if hh >= tp:
                        break  # TP erreicht - kein BE problem

                    # BE trigger
                    if not be_triggered and current_sl < entry_price:
                        if hh >= be_trigger_level:
                            be_triggered = True
                            be_trigger_hour = hour
                            be_trigger_date = date
                            current_sl = entry_price
                else:
                    if hh >= current_sl:
                        if be_triggered:
                            be_stop_hour = hour
                            be_stop_date = date
                            trade_became_be = True
                        break

                    tp = entry_price - atr * TP_ATR
                    if hl <= tp:
                        break

                    if not be_triggered and current_sl > entry_price:
                        if hl <= be_trigger_level:
                            be_triggered = True
                            be_trigger_hour = hour
                            be_trigger_date = date
                            current_sl = entry_price

            if trade_became_be or (not be_triggered and date > entry_date):
                # Wenn TP erreicht oder SL ohne BE -> kein Problem
                pass
            if trade_became_be:
                break
            # Wenn TP erreicht (hh >= tp oder hl <= tp) -> nicht BE, skippen
            if not be_triggered:
                # Check ob TP erreicht wurde auf diesem Tag
                tp_hit = False
                for _, candle in h1_df.iterrows():
                    if direction == Signal.LONG and candle['high'] >= entry_price + atr * TP_ATR:
                        tp_hit = True
                        break
                    elif direction == Signal.SHORT and candle['low'] <= entry_price - atr * TP_ATR:
                        tp_hit = True
                        break
                if tp_hit:
                    break
            elif be_triggered and not trade_became_be:
                # BE getriggert aber noch nicht gestoppt - weiter checken
                pass

        if trade_became_be:
            days_to_trigger = (be_trigger_date - entry_date).days
            days_to_stop = (be_stop_date - entry_date).days
            same_day_trigger_stop = be_trigger_date == be_stop_date

            results.append({
                'pair': pair,
                'entry_date': entry_date,
                'direction': direction,
                'daily_pnl': trade.total_pnl_percent * 100,
                'trigger_date': be_trigger_date,
                'trigger_hour': be_trigger_hour,
                'stop_date': be_stop_date,
                'stop_hour': be_stop_hour,
                'days_to_trigger': days_to_trigger,
                'days_to_stop': days_to_stop,
                'same_day': same_day_trigger_stop,
            })

    return results


if __name__ == '__main__':
    print('Lade Daten...')
    all_data = load_all_pairs('data')

    baseline = BASELINES['alma'](period=70)
    c1 = CONFIRMATIONS['cci'](period=20)
    c2 = CONFIRMATIONS['stochastic'](k_period=14, d_period=3, smooth=5)
    volume = VOLUME_INDICATORS['wae']()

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
        df = volume.calculate(df)
        prepared[pair] = df
        date_idx_maps[pair] = {d: i for i, d in enumerate(df.index)}

    all_dates = sorted(set().union(*[set(df.index.tolist()) for df in prepared.values()]))

    print('Lade 1H Daten (mit Zeitstempel)...')
    h1_raw = load_1h_raw('data/1HCSV')
    print(f'{len(h1_raw)} Paare geladen')

    print('\nDaily Backtest laufen lassen...')
    daily_trades = run_daily_backtest(prepared, all_dates, date_idx_maps,
                                      baseline, c1, volume, c2)
    daily_wins = [t for t in daily_trades if t.total_pnl_percent > 0]
    print(f'{len(daily_wins)} Gewinner-Trades im Daily Backtest')

    print('\nAnalysiere BE-Timing fuer Gewinner-Trades...')
    timing = analyze_be_timing(daily_trades, h1_raw, prepared, date_idx_maps)
    print(f'{len(timing)} Trades die Daily=Gewinn aber 1H=BE-Exit sind')

    # ============================================================
    # ANALYSE 1: BE-TRIGGER Uhrzeit
    # ============================================================
    print()
    print('=' * 100)
    print('  ANALYSE 1: WANN wird BE getriggert? (Uhrzeit UTC)')
    print('=' * 100)

    trigger_hours = defaultdict(int)
    for t in timing:
        trigger_hours[t['trigger_hour']] += 1

    print(f'\n  {"Stunde UTC":<12s} {"Anzahl":>7s} {"Prozent":>8s}  {"Bar":40s}')
    total = len(timing)
    # Sessions markieren
    sessions = {
        (0, 8): 'ASIA',
        (8, 12): 'LONDON',
        (12, 17): 'NY',
        (17, 22): 'NY-CLOSE',
        (22, 24): 'ROLLOVER',
    }
    def get_session(h):
        for (s, e), name in sessions.items():
            if s <= h < e:
                return name
        return '?'

    asia = 0
    london = 0
    ny = 0
    ny_close = 0
    rollover = 0

    for h in range(24):
        cnt = trigger_hours.get(h, 0)
        pct = cnt / total * 100 if total > 0 else 0
        bar = '#' * int(pct)
        sess = get_session(h)
        print(f'  {h:02d}:00 UTC   {cnt:>7d} {pct:>7.1f}%  {bar:<40s}  {sess}')

        if 0 <= h < 8: asia += cnt
        elif 8 <= h < 12: london += cnt
        elif 12 <= h < 17: ny += cnt
        elif 17 <= h < 22: ny_close += cnt
        else: rollover += cnt

    print(f'\n  Session-Zusammenfassung:')
    print(f'    ASIA     (00-08 UTC): {asia:>4d} ({asia/total*100:.1f}%)')
    print(f'    LONDON   (08-12 UTC): {london:>4d} ({london/total*100:.1f}%)')
    print(f'    NY       (12-17 UTC): {ny:>4d} ({ny/total*100:.1f}%)')
    print(f'    NY-CLOSE (17-22 UTC): {ny_close:>4d} ({ny_close/total*100:.1f}%)')
    print(f'    ROLLOVER (22-24 UTC): {rollover:>4d} ({rollover/total*100:.1f}%)')

    # ============================================================
    # ANALYSE 2: BE-STOP Uhrzeit
    # ============================================================
    print()
    print('=' * 100)
    print('  ANALYSE 2: WANN wird bei BE gestoppt? (Uhrzeit UTC)')
    print('=' * 100)

    stop_hours = defaultdict(int)
    for t in timing:
        stop_hours[t['stop_hour']] += 1

    asia_s = london_s = ny_s = nyc_s = roll_s = 0

    for h in range(24):
        cnt = stop_hours.get(h, 0)
        pct = cnt / total * 100 if total > 0 else 0
        bar = '#' * int(pct)
        sess = get_session(h)
        print(f'  {h:02d}:00 UTC   {cnt:>7d} {pct:>7.1f}%  {bar:<40s}  {sess}')

        if 0 <= h < 8: asia_s += cnt
        elif 8 <= h < 12: london_s += cnt
        elif 12 <= h < 17: ny_s += cnt
        elif 17 <= h < 22: nyc_s += cnt
        else: roll_s += cnt

    print(f'\n  Session-Zusammenfassung:')
    print(f'    ASIA     (00-08 UTC): {asia_s:>4d} ({asia_s/total*100:.1f}%)')
    print(f'    LONDON   (08-12 UTC): {london_s:>4d} ({london_s/total*100:.1f}%)')
    print(f'    NY       (12-17 UTC): {ny_s:>4d} ({ny_s/total*100:.1f}%)')
    print(f'    NY-CLOSE (17-22 UTC): {nyc_s:>4d} ({nyc_s/total*100:.1f}%)')
    print(f'    ROLLOVER (22-24 UTC): {roll_s:>4d} ({roll_s/total*100:.1f}%)')

    # ============================================================
    # ANALYSE 3: Trigger->Stop auf selben Tag?
    # ============================================================
    print()
    print('=' * 100)
    print('  ANALYSE 3: Trigger und Stop am selben Tag?')
    print('=' * 100)

    same_day = sum(1 for t in timing if t['same_day'])
    diff_day = sum(1 for t in timing if not t['same_day'])
    print(f'  Selber Tag:      {same_day:>4d} ({same_day/total*100:.1f}%)')
    print(f'  Anderer Tag:     {diff_day:>4d} ({diff_day/total*100:.1f}%)')

    # Wenn selber Tag: Stunden-Differenz
    if same_day > 0:
        hour_diffs = []
        for t in timing:
            if t['same_day']:
                diff = t['stop_hour'] - t['trigger_hour']
                hour_diffs.append(diff)
        print(f'\n  Wenn selber Tag - Stunden zwischen Trigger und Stop:')
        print(f'    0h (selbe Candle):  {sum(1 for d in hour_diffs if d == 0)}')
        print(f'    1h:                 {sum(1 for d in hour_diffs if d == 1)}')
        print(f'    2-3h:               {sum(1 for d in hour_diffs if 2 <= d <= 3)}')
        print(f'    4-6h:               {sum(1 for d in hour_diffs if 4 <= d <= 6)}')
        print(f'    7-12h:              {sum(1 for d in hour_diffs if 7 <= d <= 12)}')
        print(f'    13+h:               {sum(1 for d in hour_diffs if d > 12)}')
        print(f'    Durchschnitt:       {np.mean(hour_diffs):.1f}h')

    # ============================================================
    # ANALYSE 4: Trigger-Stop Muster
    # ============================================================
    print()
    print('=' * 100)
    print('  ANALYSE 4: Haeufigste Trigger->Stop Muster')
    print('=' * 100)

    patterns = defaultdict(int)
    for t in timing:
        ts = get_session(t['trigger_hour'])
        ss = get_session(t['stop_hour'])
        sd = 'gleicherTag' if t['same_day'] else 'naechsterTag'
        pattern = f'{ts}->{ss} ({sd})'
        patterns[pattern] += 1

    for pattern, cnt in sorted(patterns.items(), key=lambda x: -x[1])[:15]:
        pct = cnt / total * 100
        print(f'    {pattern:<40s} {cnt:>4d} ({pct:.1f}%)')

    # ============================================================
    # ANALYSE 5: Pro Paar
    # ============================================================
    print()
    print('=' * 100)
    print('  ANALYSE 5: Betroffene Paare')
    print('=' * 100)

    pair_counts = defaultdict(int)
    pair_asia_trigger = defaultdict(int)
    for t in timing:
        pair_counts[t['pair']] += 1
        if t['trigger_hour'] < 8:
            pair_asia_trigger[t['pair']] += 1

    print(f'  {"Paar":<8s} {"Total":>6s} {"Asia-Trigger":>13s} {"Asia%":>6s}')
    for pair in sorted(pair_counts.keys()):
        tc = pair_counts[pair]
        ac = pair_asia_trigger.get(pair, 0)
        pct = ac / tc * 100 if tc > 0 else 0
        print(f'  {pair:<8s} {tc:>6d} {ac:>13d} {pct:>5.1f}%')

    print()
