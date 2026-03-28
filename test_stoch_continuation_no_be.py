"""
Stochastic Continuation OHNE BE Regel - SL x TP Grid
=====================================================
Logik:
  1. Normaler Entry: ALMA Cross -> Pending(7d) -> C1+C2+WAE -> Entry
  2. Nach TP: Continuation-Pending auf das Paar
  3. Warte auf Stoch K/D Cross GEGEN unsere Richtung (Pullback)
  4. Dann warte auf Stoch K/D Cross ZURUECK in unsere Richtung
  5. Wenn CCI + WAE bestaetigen UND Preis auf richtiger Seite ALMA -> Re-Entry
  6. KEIN BE aktiv

Teste auf verschiedenen SL x TP ATR Levels.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np
from datetime import datetime

from data.loader import load_all_pairs
from indicators.base import Signal, calculate_atr
from indicators.baselines import BASELINES
from indicators.confirmations import CONFIRMATIONS
from indicators.volume import VOLUME_INDICATORS
from current_strategy_summary import Trade, TradeState, _close_trade, _close_remaining
from test_rsi_confirmation import calc_metrics
import config

ACTIVE_PAIRS = sorted([
    "EURUSD", "AUDUSD", "NZDUSD", "USDCAD", "USDJPY",
    "EURGBP", "EURAUD", "EURNZD", "EURCAD", "EURJPY",
    "GBPAUD", "GBPNZD", "GBPCAD", "GBPCHF", "GBPJPY",
    "AUDNZD", "AUDCAD", "AUDJPY",
    "NZDCHF", "NZDJPY",
    "CADCHF", "CADJPY", "CHFJPY",
    "NZDUSD",
])

ALL_PAIRS = sorted([
    "EURUSD", "GBPUSD", "AUDUSD", "NZDUSD", "USDCAD", "USDCHF", "USDJPY",
    "EURGBP", "EURAUD", "EURNZD", "EURCAD", "EURCHF", "EURJPY",
    "GBPAUD", "GBPNZD", "GBPCAD", "GBPCHF", "GBPJPY",
    "AUDNZD", "AUDCAD", "AUDCHF", "AUDJPY",
    "NZDCAD", "NZDCHF", "NZDJPY",
    "CADCHF", "CADJPY", "CHFJPY",
])

BASE_RISK = 0.02
TRAIL_ATR = 2.0
MAX_DIST = 3.0
PENDING_WINDOW = 7
DD_THRESHOLDS = [(-0.15, 0.75), (-0.25, 0.50), (-0.40, 0.25)]


def stoch_cross(df, idx):
    """Detect Stochastic K/D crossover at index.
    Returns Signal.LONG if K crosses above D,
    Signal.SHORT if K crosses below D,
    Signal.NEUTRAL otherwise.
    Ignores level (no 20/80 filter).
    """
    if idx < 1:
        return Signal.NEUTRAL
    k_now = df['stoch_k'].iloc[idx]
    d_now = df['stoch_d'].iloc[idx]
    k_prev = df['stoch_k'].iloc[idx - 1]
    d_prev = df['stoch_d'].iloc[idx - 1]

    if pd.isna(k_now) or pd.isna(d_now) or pd.isna(k_prev) or pd.isna(d_prev):
        return Signal.NEUTRAL

    # K crosses above D = bullish
    if k_prev <= d_prev and k_now > d_now:
        return Signal.LONG
    # K crosses below D = bearish
    elif k_prev >= d_prev and k_now < d_now:
        return Signal.SHORT
    return Signal.NEUTRAL


def backtest_stoch_cont_no_be(prepared, all_dates, date_idx_maps, baseline,
                               c1, c2, volume, sl_atr, tp_atr,
                               use_continuation=True):
    """Backtest OHNE BE, mit optionalem Stoch Continuation System."""
    capital = config.INITIAL_CAPITAL
    peak_equity = capital
    ts = pd.Timestamp('2010-01-01')
    te = pd.Timestamp('2025-12-31')
    trades = []
    eq = []
    open_t = {}
    pending = {}

    # Continuation state:
    # cont[pair] = {'dir': Signal, 'phase': 0/1/2, 'days': int}
    # phase 0: waiting for opposite stoch cross (pullback)
    # phase 1: got opposite cross, waiting for cross back in our direction
    # phase 2: not used (enter immediately when phase 1 triggers)
    cont = {}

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

        # --- TRADE MANAGEMENT (NO BE) ---
        for pair in list(open_t.keys()):
            dim = date_idx_maps[pair]
            if date not in dim:
                continue
            idx = dim[date]
            df = prepared[pair]
            trade = open_t[pair]
            high = df['high'].iat[idx]
            low = df['low'].iat[idx]
            close_price = df['close'].iat[idx]

            if trade.state == TradeState.OPEN:
                if trade.direction == Signal.LONG:
                    if low <= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, 'stop_loss', trade.risk_used)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        if pair in cont:
                            del cont[pair]
                        del open_t[pair]
                        continue
                    tp = trade.entry_price + trade.atr_at_entry * tp_atr
                    if high >= tp:
                        sl_d = abs(trade.entry_price - trade.initial_sl)
                        r = (tp - trade.entry_price) / sl_d if sl_d > 0 else 0
                        trade.partial_pnl_percent = trade.risk_used * r * 1.0
                        # Full close at TP
                        _close_remaining(trade, date, tp, 'tp_full_close', trade.risk_used, 1.0)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        # Setup continuation
                        if use_continuation:
                            cont[pair] = {'dir': trade.direction, 'phase': 0, 'days': 0}
                        del open_t[pair]
                        continue
                else:
                    if high >= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, 'stop_loss', trade.risk_used)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        if pair in cont:
                            del cont[pair]
                        del open_t[pair]
                        continue
                    tp = trade.entry_price - trade.atr_at_entry * tp_atr
                    if low <= tp:
                        sl_d = abs(trade.entry_price - trade.initial_sl)
                        r = (trade.entry_price - tp) / sl_d if sl_d > 0 else 0
                        trade.partial_pnl_percent = trade.risk_used * r * 1.0
                        _close_remaining(trade, date, tp, 'tp_full_close', trade.risk_used, 1.0)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        if use_continuation:
                            cont[pair] = {'dir': trade.direction, 'phase': 0, 'days': 0}
                        del open_t[pair]
                        continue

            elif trade.state == TradeState.PARTIAL:
                # Shouldn't happen with full close, but safety
                if trade.direction == Signal.LONG:
                    if low <= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue
                    ns = close_price - trade.atr_at_entry * TRAIL_ATR
                    if ns > trade.current_sl:
                        trade.current_sl = ns
                else:
                    if high >= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue
                    ns = close_price + trade.atr_at_entry * TRAIL_ATR
                    if ns < trade.current_sl:
                        trade.current_sl = ns

        if capital > peak_equity:
            peak_equity = capital

        # --- ENTRY LOGIC ---
        for pair in ACTIVE_PAIRS:
            if pair not in prepared:
                continue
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

            cp = df['close'].iat[idx]
            atr = df['atr'].iat[idx]
            if atr != atr or atr <= 0:
                continue
            bv = baseline.get_baseline_value(df, idx)
            if bv != bv:
                continue

            # --- CONTINUATION CHECK ---
            if use_continuation and pair in cont:
                cs = cont[pair]
                cs['days'] += 1
                cont_dir = cs['dir']

                # Check trend still intact
                trend_ok = (cont_dir == Signal.LONG and cp > bv) or \
                           (cont_dir == Signal.SHORT and cp < bv)

                if not trend_ok or cs['days'] > 30:
                    del cont[pair]
                    # Fall through to normal entry
                else:
                    # Stoch cross detection
                    sc = stoch_cross(df, idx)

                    if cs['phase'] == 0:
                        # Phase 0: waiting for opposite stoch cross (pullback signal)
                        if cont_dir == Signal.LONG and sc == Signal.SHORT:
                            cs['phase'] = 1  # Got pullback, now wait for return
                        elif cont_dir == Signal.SHORT and sc == Signal.LONG:
                            cs['phase'] = 1
                    elif cs['phase'] == 1:
                        # Phase 1: waiting for stoch cross back in our direction
                        if sc == cont_dir:
                            # Stoch crossed back! Check other confirmations
                            if (c1.get_signal(df, idx) == cont_dir and
                                volume.has_volume(df, idx) and
                                abs(cp - bv) / atr <= MAX_DIST):
                                # Enter continuation trade
                                current_risk = get_risk()
                                sl = cp - atr * sl_atr if cont_dir == Signal.LONG else cp + atr * sl_atr
                                trade = Trade(pair=pair, entry_date=date, entry_price=cp,
                                              direction=cont_dir, initial_sl=sl, atr_at_entry=atr)
                                trade.risk_used = current_risk
                                open_t[pair] = trade
                                del cont[pair]
                                continue
                    continue  # Skip normal entry while in continuation state

            # --- NORMAL ENTRY ---
            bs = baseline.get_signal(df, idx)
            if bs != Signal.NEUTRAL:
                pending[pair] = (bs, PENDING_WINDOW)
                if pair in cont:
                    del cont[pair]

            if pair not in pending:
                continue
            p_dir, p_days = pending[pair]
            if p_days <= 0:
                del pending[pair]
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
            if abs(cp - bv) / atr > MAX_DIST:
                pending[pair] = (p_dir, p_days - 1)
                continue

            current_risk = get_risk()
            sl = cp - atr * sl_atr if p_dir == Signal.LONG else cp + atr * sl_atr
            trade = Trade(pair=pair, entry_date=date, entry_price=cp,
                          direction=p_dir, initial_sl=sl, atr_at_entry=atr)
            trade.risk_used = current_risk
            open_t[pair] = trade
            del pending[pair]

        # Expire pending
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

    # Close remaining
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
    t0 = datetime.now()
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

    # =====================================================
    # SL x TP Grid OHNE BE
    # =====================================================
    sl_values = [0.50, 0.75, 1.00, 1.25, 1.50, 2.00]
    tp_values = [1.00, 1.50, 2.00, 2.50, 3.00]

    # First: Baseline ohne Continuation, ohne BE
    print(f'\n{"="*130}')
    print(f'  PHASE 1: OHNE BE, OHNE Continuation - SL x TP Grid (Referenz)')
    print(f'{"="*130}')

    ref_results = []
    total = len(sl_values) * len(tp_values)
    cnt = 0
    for sl in sl_values:
        for tp in tp_values:
            cnt += 1
            print(f'  [{cnt}/{total}] SL={sl:.2f} TP={tp:.2f}...', end=' ', flush=True)
            t, e, cap = backtest_stoch_cont_no_be(prepared, all_dates, date_idx_maps,
                                                   baseline, c1, c2, volume, sl, tp,
                                                   use_continuation=False)
            m = calc_metrics(t, e, cap)
            ratio = m['cagr'] / abs(m['max_drawdown']) if m['max_drawdown'] != 0 else 0
            ref_results.append({
                'sl': sl, 'tp': tp, 'cagr': m['cagr'], 'dd': m['max_drawdown'],
                'pf': m['profit_factor'], 'ratio': ratio,
                'trades': m['total_trades'], 'wr': m['win_rate'],
            })
            print(f'PF={m["profit_factor"]:.2f} C/D={ratio:.2f} CAGR={m["cagr"]:+.1f}% DD={m["max_drawdown"]:.1f}%')

    # Second: MIT Stoch Continuation, ohne BE
    print(f'\n{"="*130}')
    print(f'  PHASE 2: OHNE BE, MIT Stoch Continuation - SL x TP Grid')
    print(f'{"="*130}')

    cont_results = []
    cnt = 0
    for sl in sl_values:
        for tp in tp_values:
            cnt += 1
            print(f'  [{cnt}/{total}] SL={sl:.2f} TP={tp:.2f}...', end=' ', flush=True)
            t, e, cap = backtest_stoch_cont_no_be(prepared, all_dates, date_idx_maps,
                                                   baseline, c1, c2, volume, sl, tp,
                                                   use_continuation=True)
            m = calc_metrics(t, e, cap)
            ratio = m['cagr'] / abs(m['max_drawdown']) if m['max_drawdown'] != 0 else 0
            cont_results.append({
                'sl': sl, 'tp': tp, 'cagr': m['cagr'], 'dd': m['max_drawdown'],
                'pf': m['profit_factor'], 'ratio': ratio,
                'trades': m['total_trades'], 'wr': m['win_rate'],
            })
            print(f'PF={m["profit_factor"]:.2f} C/D={ratio:.2f} CAGR={m["cagr"]:+.1f}% DD={m["max_drawdown"]:.1f}% Tr={m["total_trades"]}')

    # =====================================================
    # Comparison: Delta PF (Continuation - Referenz)
    # =====================================================
    print(f'\n{"="*130}')
    print(f'  HEATMAP: PF OHNE Continuation (Referenz)')
    print(f'{"="*130}')
    sl_tp_label = 'SL / TP'
    header = f'  {sl_tp_label:>10s}'
    for tp in tp_values:
        header += f'  TP={tp:.1f}'
    print(header)
    print('  ' + '-' * (10 + 8 * len(tp_values)))
    for sl in sl_values:
        row = f'  SL={sl:.2f}  '
        for tp in tp_values:
            match = [r for r in ref_results if r['sl'] == sl and r['tp'] == tp]
            if match:
                row += f'  {match[0]["pf"]:>5.2f} '
            else:
                row += '       -'
        print(row)

    print(f'\n  HEATMAP: PF MIT Stoch Continuation')
    print('  ' + '-' * (10 + 8 * len(tp_values)))
    header = f'  {sl_tp_label:>10s}'
    for tp in tp_values:
        header += f'  TP={tp:.1f}'
    print(header)
    print('  ' + '-' * (10 + 8 * len(tp_values)))
    for sl in sl_values:
        row = f'  SL={sl:.2f}  '
        for tp in tp_values:
            match = [r for r in cont_results if r['sl'] == sl and r['tp'] == tp]
            if match:
                row += f'  {match[0]["pf"]:>5.2f} '
            else:
                row += '       -'
        print(row)

    print(f'\n  HEATMAP: DELTA PF (Continuation - Referenz)')
    print('  ' + '-' * (10 + 8 * len(tp_values)))
    header = f'  {sl_tp_label:>10s}'
    for tp in tp_values:
        header += f'  TP={tp:.1f}'
    print(header)
    print('  ' + '-' * (10 + 8 * len(tp_values)))
    for sl in sl_values:
        row = f'  SL={sl:.2f}  '
        for tp in tp_values:
            ref = [r for r in ref_results if r['sl'] == sl and r['tp'] == tp]
            con = [r for r in cont_results if r['sl'] == sl and r['tp'] == tp]
            if ref and con:
                delta = con[0]['pf'] - ref[0]['pf']
                sign = '+' if delta >= 0 else ''
                row += f'  {sign}{delta:>4.2f} '
            else:
                row += '       -'
        print(row)

    # Top 10 Continuation nach PF
    cont_sorted = sorted(cont_results, key=lambda x: x['pf'], reverse=True)
    ref_sorted = sorted(ref_results, key=lambda x: x['pf'], reverse=True)

    print(f'\n{"="*130}')
    print(f'  TOP 10: MIT Continuation (nach PF)')
    print(f'{"="*130}')
    print(f'  {"#":>3s} {"SL":>6s} {"TP":>6s} {"CAGR":>8s} {"MaxDD":>8s} {"PF":>6s} '
          f'{"C/D":>7s} {"Trades":>7s} {"WR":>6s} {"vs Ref":>8s}')
    print(f'  {"---":>3s} {"-"*6} {"-"*6} {"-"*8} {"-"*8} {"-"*6} {"-"*7} {"-"*7} {"-"*6} {"-"*8}')

    for rank, r in enumerate(cont_sorted[:10], 1):
        ref = [x for x in ref_results if x['sl'] == r['sl'] and x['tp'] == r['tp']]
        delta_pf = r['pf'] - ref[0]['pf'] if ref else 0
        sign = '+' if delta_pf >= 0 else ''
        rr = r['tp'] / r['sl'] if r['sl'] > 0 else 0
        print(f'  {rank:>3d} {r["sl"]:>5.2f} {r["tp"]:>5.2f} {r["cagr"]:>+7.1f}% {r["dd"]:>7.1f}% '
              f'{r["pf"]:>5.2f} {r["ratio"]:>6.2f} {r["trades"]:>7d} {r["wr"]:>5.1f}% {sign}{delta_pf:>6.2f}')

    print(f'\n  TOP 10: OHNE Continuation (Referenz, nach PF)')
    print(f'  {"#":>3s} {"SL":>6s} {"TP":>6s} {"CAGR":>8s} {"MaxDD":>8s} {"PF":>6s} '
          f'{"C/D":>7s} {"Trades":>7s} {"WR":>6s}')
    print(f'  {"---":>3s} {"-"*6} {"-"*6} {"-"*8} {"-"*8} {"-"*6} {"-"*7} {"-"*7} {"-"*6}')

    for rank, r in enumerate(ref_sorted[:10], 1):
        print(f'  {rank:>3d} {r["sl"]:>5.2f} {r["tp"]:>5.2f} {r["cagr"]:>+7.1f}% {r["dd"]:>7.1f}% '
              f'{r["pf"]:>5.2f} {r["ratio"]:>6.2f} {r["trades"]:>7d} {r["wr"]:>5.1f}%')

    # Vergleich mit aktueller Strategie (mit BE)
    print(f'\n{"="*130}')
    print(f'  VERGLEICH MIT AKTUELLER STRATEGIE (ALMA70 + BE)')
    print(f'{"="*130}')
    best_cont = cont_sorted[0]
    best_ref = ref_sorted[0]
    print(f'  Aktuell (mit BE, SL=0.75 TP=2.0):  PF=1.44  C/D=1.77  CAGR=+67.6%  DD=-38.1%')
    print(f'  Ohne BE, ohne Cont (best):          PF={best_ref["pf"]:.2f}  C/D={best_ref["ratio"]:.2f}  '
          f'CAGR={best_ref["cagr"]:+.1f}%  DD={best_ref["dd"]:.1f}%  SL={best_ref["sl"]} TP={best_ref["tp"]}')
    print(f'  Ohne BE, MIT Cont (best):           PF={best_cont["pf"]:.2f}  C/D={best_cont["ratio"]:.2f}  '
          f'CAGR={best_cont["cagr"]:+.1f}%  DD={best_cont["dd"]:.1f}%  SL={best_cont["sl"]} TP={best_cont["tp"]}')

    elapsed = (datetime.now() - t0).total_seconds()
    print(f'\n  Gesamtzeit: {elapsed:.0f}s')
