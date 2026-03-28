"""
Test: Dynamischer Buffer pro Session-Segment (1H-Resolution)
=============================================================
Statt eines fixen Buffers fuer die ganze BE-Session (06-24 UTC)
werden zwei Sub-Sessions mit unterschiedlichen Buffern getestet.

Beispiel: 06-12 UTC -> Buf=0.03, 12-24 UTC -> Buf=0.07

Referenz: Statisch 06-24 Buf=0.05 -> CAGR +37.5%, DD -26.8%, C/D=1.40
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np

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

# Session-Grenzen (fix: 06-24 UTC = Asia Skip)
SESSION_START = 6
SESSION_END = 24


def load_1h_with_hours(folder='data/1HCSV'):
    """Lade 1H Daten mit Stunden-Info als numpy arrays."""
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
        df['hour'] = df['datetime'].dt.hour
        grouped = {}
        for date_val, group in df.groupby('date'):
            date_ts = pd.Timestamp(date_val)
            g = group.sort_values('datetime')
            grouped[date_ts] = (g['high'].values, g['low'].values,
                                g['close'].values, g['hour'].values)
        h1_data[pair] = grouped
    return h1_data


def get_dynamic_buffer(hour, split_hour, buf_early, buf_late):
    """Bestimme Buffer basierend auf Stunde und Split-Punkt."""
    if hour < SESSION_START or hour >= SESSION_END:
        return None  # Ausserhalb der BE-Session -> kein BE
    if hour < split_hour:
        return buf_early
    else:
        return buf_late


def backtest(prepared, all_dates, date_idx_maps, baseline, c1, volume, c2,
             trade_start, trade_end, split_hour, buf_early, buf_late, h1_all):
    """
    Backtest mit dynamischem Buffer pro Session-Segment.
    Session: 06-24 UTC (fix).
    split_hour: Trennstunde (z.B. 12 = 06-12 frueh, 12-24 spaet).
    buf_early: Buffer fuer fruehe Session (06 bis split).
    buf_late: Buffer fuer spaete Session (split bis 24).
    """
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

        # --- Offene Trades verwalten ---
        for pair in list(open_t.keys()):
            dim = date_idx_maps[pair]
            if date not in dim:
                continue
            idx = dim[date]
            df = prepared[pair]
            trade = open_t[pair]
            close = df['close'].iat[idx]
            cur_atr = df['atr'].iat[idx]
            if cur_atr != cur_atr:
                cur_atr = trade.atr_at_entry

            h1 = h1_all.get(pair, {}).get(date) if h1_all else None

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

                        # Dynamischer Buffer basierend auf Stunde
                        sl_buf = get_dynamic_buffer(hour, split_hour, buf_early, buf_late)
                        be_allowed = sl_buf is not None

                        if trade.direction == Signal.LONG:
                            # SL Check
                            if hl <= trade.current_sl:
                                _close_trade(trade, date, trade.current_sl, 'stop_loss', trade.risk_used)
                                capital += capital * trade.total_pnl_percent
                                trades.append(trade)
                                del open_t[pair]
                                trade_closed = True
                                break
                            # TP Check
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
                            # BE Check (dynamischer Buffer)
                            if be_allowed:
                                be_sl_target = trade.entry_price - sl_buf * trade.atr_at_entry
                                if trade.current_sl < be_sl_target:
                                    be_trigger = trade.entry_price + BE_TRIGGER * trade.atr_at_entry
                                    if hh >= be_trigger:
                                        trade.current_sl = be_sl_target
                        else:
                            # SL Check
                            if hh >= trade.current_sl:
                                _close_trade(trade, date, trade.current_sl, 'stop_loss', trade.risk_used)
                                capital += capital * trade.total_pnl_percent
                                trades.append(trade)
                                del open_t[pair]
                                trade_closed = True
                                break
                            # TP Check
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
                            # BE Check (dynamischer Buffer)
                            if be_allowed:
                                be_sl_target = trade.entry_price + sl_buf * trade.atr_at_entry
                                if trade.current_sl > be_sl_target:
                                    be_trigger = trade.entry_price - BE_TRIGGER * trade.atr_at_entry
                                    if hl <= be_trigger:
                                        trade.current_sl = be_sl_target

                    if trade_closed:
                        continue

                    # Falls TP innerhalb des Tages: restliche Kerzen fuer Trailing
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
                    # Daily fallback (keine 1H Daten)
                    high = df['high'].iat[idx]
                    low = df['low'].iat[idx]
                    # Daily: statischer Buffer (Mittelwert der beiden)
                    fallback_buf = (buf_early + buf_late) / 2.0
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
                        elif trade.current_sl < trade.entry_price - fallback_buf * trade.atr_at_entry:
                            be_trigger = trade.entry_price + BE_TRIGGER * trade.atr_at_entry
                            if high >= be_trigger:
                                trade.current_sl = trade.entry_price - fallback_buf * trade.atr_at_entry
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
                        elif trade.current_sl > trade.entry_price + fallback_buf * trade.atr_at_entry:
                            be_trigger = trade.entry_price - BE_TRIGGER * trade.atr_at_entry
                            if low <= be_trigger:
                                trade.current_sl = trade.entry_price + fallback_buf * trade.atr_at_entry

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

        # --- Neue Trades oeffnen ---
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

    print('Lade 1H Daten...')
    h1_all = load_1h_with_hours('data/1HCSV')
    print(f'{len(h1_all)} Paare geladen')

    # =====================================================
    # Test-Grid: Dynamischer Buffer
    # Session fix: 06-24 UTC
    # Split-Stunden: 8, 10, 12, 14, 16, 18, 20
    # Buffer-Werte: 0.00, 0.03, 0.05, 0.07, 0.10
    # =====================================================
    split_hours = [8, 10, 12, 14, 16, 18, 20]
    buffer_values = [0.00, 0.03, 0.05, 0.07, 0.10]

    # Dynamische Configs (nur wo buf_early != buf_late)
    configs = []
    for sp in split_hours:
        for be in buffer_values:
            for bl in buffer_values:
                if be == bl:
                    continue  # Statisch -> separat testen
                label = f'S{sp:02d} E={be:.2f} L={bl:.2f}'
                configs.append((sp, be, bl, label))

    # Statische Referenz-Configs (buf_early == buf_late)
    static_configs = []
    for buf in buffer_values:
        label = f'STAT 06-24 B={buf:.2f}'
        static_configs.append((12, buf, buf, label))  # split irrelevant

    all_configs = static_configs + configs
    total = len(all_configs)
    print(f'\n{total} Konfigurationen ({len(static_configs)} statisch + {len(configs)} dynamisch)')
    print('=' * 140)

    results = []

    for i, (sp, be, bl, label) in enumerate(all_configs):
        if (i + 1) % 25 == 0 or i == 0:
            print(f'  [{i+1}/{total}] {label}...', flush=True)

        t, e, cap = backtest(prepared, all_dates, date_idx_maps,
                             baseline, c1, volume, c2,
                             '2010-01-01', '2025-12-31',
                             sp, be, bl, h1_all)

        m = calc_metrics(t, e, cap)
        wins = sum(1 for x in t if x.total_pnl_percent > 0)
        losses = sum(1 for x in t if x.total_pnl_percent < 0)
        be_exits = sum(1 for x in t if x.total_pnl_percent == 0)

        pair_pnl = {}
        for x in t:
            pair_pnl[x.pair] = pair_pnl.get(x.pair, 0) + x.total_pnl_percent * 100
        pos_p = sum(1 for v in pair_pnl.values() if v > 0)

        ratio = m['cagr'] / abs(m['max_drawdown']) if m['max_drawdown'] != 0 else 0
        is_static = be == bl

        results.append({
            'label': label, 'split': sp, 'buf_early': be, 'buf_late': bl,
            'static': is_static,
            'cagr': m['cagr'], 'dd': m['max_drawdown'], 'pf': m['profit_factor'],
            'wins': wins, 'losses': losses, 'be': be_exits,
            'trades': m['total_trades'], 'wr': m['win_rate'],
            'pos_p': pos_p, 'ratio': ratio, 'cap': cap,
        })

    # =====================================================
    # Ergebnis-Tabelle: Top 40
    # =====================================================
    results_sorted = sorted(results, key=lambda x: x['ratio'], reverse=True)

    print()
    print('=' * 140)
    print('  TOP 40 KONFIGURATIONEN (sortiert nach C/D)')
    print('=' * 140)
    print(f'  {"#":>3s} {"Config":<24s} {"CAGR":>8s} {"MaxDD":>8s} {"PF":>6s} '
          f'{"W":>5s} {"L":>5s} {"BE":>5s} {"WR":>5s} '
          f'{"+P":>3s} {"C/D":>7s} {"Endkapital":>16s} {"Typ":>6s}')
    print(f'  {"---":>3s} {"-"*24} {"-"*8} {"-"*8} {"-"*6} '
          f'{"-"*5} {"-"*5} {"-"*5} {"-"*5} '
          f'{"-"*3} {"-"*7} {"-"*16} {"-"*6}')

    for rank, r in enumerate(results_sorted[:40], 1):
        typ = 'STAT' if r['static'] else 'DYN'
        print(f'  {rank:>3d} {r["label"]:<24s} {r["cagr"]:>+7.1f}% {r["dd"]:>7.1f}% {r["pf"]:>5.2f} '
              f'{r["wins"]:>5d} {r["losses"]:>5d} {r["be"]:>5d} {r["wr"]:>4.1f}% '
              f'{r["pos_p"]:>3d} {r["ratio"]:>6.2f} {r["cap"]:>16,.0f} {typ:>6s}')

    # =====================================================
    # Statische Referenz separat
    # =====================================================
    print()
    print('=' * 140)
    print('  STATISCHE REFERENZ (fixer Buffer, 06-24 UTC)')
    print('=' * 140)
    stat = [r for r in results if r['static']]
    stat_sorted = sorted(stat, key=lambda x: x['ratio'], reverse=True)
    for r in stat_sorted:
        print(f'  {r["label"]:<24s} CAGR={r["cagr"]:>+7.1f}% DD={r["dd"]:>7.1f}% '
              f'C/D={r["ratio"]:.2f} PF={r["pf"]:.2f} W={r["wins"]} L={r["losses"]} '
              f'+P={r["pos_p"]}/28 Cap={r["cap"]:>16,.0f}')

    # =====================================================
    # Beste dynamische Config vs beste statische
    # =====================================================
    best_stat = max(stat, key=lambda x: x['ratio'])
    dyn = [r for r in results if not r['static']]
    best_dyn = max(dyn, key=lambda x: x['ratio']) if dyn else None

    print()
    print('=' * 140)
    print('  VERGLEICH: BESTE STATISCH vs BESTE DYNAMISCH')
    print('=' * 140)
    print(f'  Beste STATISCH: {best_stat["label"]:<24s} CAGR={best_stat["cagr"]:>+7.1f}% '
          f'DD={best_stat["dd"]:>7.1f}% C/D={best_stat["ratio"]:.2f}')
    if best_dyn:
        print(f'  Beste DYNAMISCH: {best_dyn["label"]:<24s} CAGR={best_dyn["cagr"]:>+7.1f}% '
              f'DD={best_dyn["dd"]:>7.1f}% C/D={best_dyn["ratio"]:.2f}')
        delta_cagr = best_dyn['cagr'] - best_stat['cagr']
        delta_dd = best_dyn['dd'] - best_stat['dd']
        delta_cd = best_dyn['ratio'] - best_stat['ratio']
        print(f'  Delta:           {"":24s} CAGR={delta_cagr:>+7.1f}pp '
              f'DD={delta_dd:>+7.1f}pp C/D={delta_cd:>+.2f}')

    # =====================================================
    # Heatmap pro Split-Stunde: Beste Config
    # =====================================================
    print()
    print('=' * 140)
    print('  BESTE DYNAMISCHE CONFIG PRO SPLIT-STUNDE')
    print('=' * 140)
    for sp in split_hours:
        sp_results = [r for r in dyn if r['split'] == sp]
        if not sp_results:
            continue
        best = max(sp_results, key=lambda x: x['ratio'])
        print(f'  Split={sp:02d}: {best["label"]:<24s} CAGR={best["cagr"]:>+7.1f}% '
              f'DD={best["dd"]:>7.1f}% C/D={best["ratio"]:.2f} PF={best["pf"]:.2f}')

    # =====================================================
    # Heatmap: Split=12 (Morgen/Nachmittag), C/D nach Buffer-Kombination
    # =====================================================
    print()
    print('=' * 140)
    print('  HEATMAP: Split=12 (06-12 vs 12-24) - C/D nach Buffer-Kombi')
    print('=' * 140)
    sp12 = [r for r in results if r['split'] == 12]
    header = '  Early\\Late'
    for bl in buffer_values:
        header += f' {bl:>7.2f}'
    print(header)
    print('  ' + '-' * (12 + 8 * len(buffer_values)))
    for be in buffer_values:
        row = f'  {be:>7.2f}    '
        for bl in buffer_values:
            match = [r for r in sp12 if abs(r['buf_early'] - be) < 0.001
                     and abs(r['buf_late'] - bl) < 0.001]
            if match:
                val = match[0]['ratio']
                row += f' {val:>7.2f}'
            else:
                row += '       -'
        print(row)

    # =====================================================
    # Top 10 dynamische mit C/D > beste statische
    # =====================================================
    if best_dyn and best_dyn['ratio'] > best_stat['ratio']:
        improvements = [r for r in dyn if r['ratio'] > best_stat['ratio']]
        print()
        print('=' * 140)
        print(f'  DYNAMISCHE CONFIGS BESSER ALS BESTE STATISCHE (C/D > {best_stat["ratio"]:.2f}): {len(improvements)} gefunden')
        print('=' * 140)
        improvements.sort(key=lambda x: x['ratio'], reverse=True)
        for rank, r in enumerate(improvements[:10], 1):
            print(f'  {rank:>3d} {r["label"]:<24s} CAGR={r["cagr"]:>+7.1f}% DD={r["dd"]:>7.1f}% '
                  f'C/D={r["ratio"]:.2f} PF={r["pf"]:.2f}')
    else:
        print()
        print('  >>> KEIN dynamischer Buffer schlaegt den besten statischen Buffer!')

    print()
    print('  REFERENZ (aus Memory): 06-24 Buf=0.05 -> CAGR=+37.5%, DD=-26.8%, C/D=1.40')
    print('  REFERENZ: KEIN BE (1H) -> CAGR=+45.8%, DD=-50.5%, C/D=0.91')
    print()
