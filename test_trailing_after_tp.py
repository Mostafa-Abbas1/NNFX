"""
Test: Statt bei TP (2.0 ATR) zu schliessen, Trailing SL aktivieren.
Trailing SL = Close - X * ATR (LONG) bzw. Close + X * ATR (SHORT)
SL bewegt sich nur in Gewinnrichtung (ratchet).
Teste verschiedene Trail-Distanzen.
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
BE_ATR = 0.10
BASE_RISK = 0.02
MAX_DIST = 3.0
PENDING_WINDOW = 7
DD_THRESHOLDS = [(-0.15, 0.75), (-0.25, 0.50), (-0.40, 0.25)]


def backtest(prepared, all_dates, date_idx_maps, baseline, c1, volume, c2,
             trade_start, trade_end, trail_atr, use_trailing=True):
    """
    use_trailing=True: Bei TP-Hit -> Trailing SL statt Close
    use_trailing=False: Baseline (aktuell) -> Full Close bei TP
    trail_atr: Distanz des Trailing SL vom Close in ATR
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

        # --- Manage open trades ---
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
                    # SL check
                    if low <= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, 'stop_loss', trade.risk_used)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue

                    tp_level = trade.entry_price + trade.atr_at_entry * TP_ATR
                    if high >= tp_level:
                        if use_trailing:
                            # TP hit -> activate trailing, DON'T close
                            # Set initial trailing SL based on close
                            new_sl = close - trail_atr * cur_atr
                            # SL must be at least at entry (we hit TP, so we're in profit)
                            if new_sl < trade.entry_price:
                                new_sl = trade.entry_price
                            trade.current_sl = new_sl
                            trade.state = TradeState.PARTIAL
                            trade.tp_date = date
                            trade.tp_price = tp_level
                            # Store partial PnL as 0 - we track everything at close
                            trade.partial_pnl_percent = 0
                        else:
                            # Baseline: full close at TP
                            sl_d = abs(trade.entry_price - trade.initial_sl)
                            r = (tp_level - trade.entry_price) / sl_d if sl_d > 0 else 0
                            trade.partial_pnl_percent = trade.risk_used * r * 1.0
                            trade.current_sl = trade.entry_price
                            trade.state = TradeState.PARTIAL
                            trade.tp_date = date
                            trade.tp_price = tp_level

                    elif trade.current_sl < trade.entry_price:
                        # BE check
                        be_level = trade.entry_price + BE_ATR * trade.atr_at_entry
                        if high >= be_level:
                            trade.current_sl = trade.entry_price

                else:  # SHORT
                    if high >= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, 'stop_loss', trade.risk_used)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue

                    tp_level = trade.entry_price - trade.atr_at_entry * TP_ATR
                    if low <= tp_level:
                        if use_trailing:
                            new_sl = close + trail_atr * cur_atr
                            if new_sl > trade.entry_price:
                                new_sl = trade.entry_price
                            trade.current_sl = new_sl
                            trade.state = TradeState.PARTIAL
                            trade.tp_date = date
                            trade.tp_price = tp_level
                            trade.partial_pnl_percent = 0
                        else:
                            sl_d = abs(trade.entry_price - trade.initial_sl)
                            r = (trade.entry_price - tp_level) / sl_d if sl_d > 0 else 0
                            trade.partial_pnl_percent = trade.risk_used * r * 1.0
                            trade.current_sl = trade.entry_price
                            trade.state = TradeState.PARTIAL
                            trade.tp_date = date
                            trade.tp_price = tp_level

                    elif trade.current_sl > trade.entry_price:
                        be_level = trade.entry_price - BE_ATR * trade.atr_at_entry
                        if low <= be_level:
                            trade.current_sl = trade.entry_price

            elif trade.state == TradeState.PARTIAL:
                if use_trailing:
                    # Trailing mode: SL check, then update trailing SL from close
                    if trade.direction == Signal.LONG:
                        if low <= trade.current_sl:
                            # Closed by trailing SL
                            sl_d = abs(trade.entry_price - trade.initial_sl)
                            actual_exit = trade.current_sl
                            r = (actual_exit - trade.entry_price) / sl_d if sl_d > 0 else 0
                            trade.partial_pnl_percent = trade.risk_used * r
                            _close_remaining(trade, date, actual_exit, 'trailing_stop', trade.risk_used, 1.0)
                            capital += capital * trade.total_pnl_percent
                            trades.append(trade)
                            del open_t[pair]
                            continue
                        # Update trailing SL based on close (only move up)
                        new_sl = close - trail_atr * cur_atr
                        if new_sl > trade.current_sl:
                            trade.current_sl = new_sl
                    else:  # SHORT
                        if high >= trade.current_sl:
                            sl_d = abs(trade.entry_price - trade.initial_sl)
                            actual_exit = trade.current_sl
                            r = (trade.entry_price - actual_exit) / sl_d if sl_d > 0 else 0
                            trade.partial_pnl_percent = trade.risk_used * r
                            _close_remaining(trade, date, actual_exit, 'trailing_stop', trade.risk_used, 1.0)
                            capital += capital * trade.total_pnl_percent
                            trades.append(trade)
                            del open_t[pair]
                            continue
                        new_sl = close + trail_atr * cur_atr
                        if new_sl < trade.current_sl:
                            trade.current_sl = new_sl
                else:
                    # Baseline: PARTIAL state blocks pair (full close already happened)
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

        # --- Entry logic ---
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

        # Expire pending signals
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

    # Close remaining trades at end of data
    for pair, trade in open_t.items():
        df = prepared[pair]
        fp = df['close'].iloc[-1]
        fd = df.index[-1]
        if trade.state == TradeState.OPEN:
            _close_trade(trade, fd, fp, 'end_of_data', trade.risk_used)
        else:
            if use_trailing:
                sl_d = abs(trade.entry_price - trade.initial_sl)
                r = (fp - trade.entry_price) / sl_d if sl_d > 0 and trade.direction == Signal.LONG else 0
                if trade.direction == Signal.SHORT:
                    r = (trade.entry_price - fp) / sl_d if sl_d > 0 else 0
                trade.partial_pnl_percent = trade.risk_used * r
            _close_remaining(trade, fd, fp, 'end_of_data', trade.risk_used, 1.0)
        capital += capital * trade.total_pnl_percent
        trades.append(trade)

    return trades, eq, capital


def analyze_trades(trades):
    """Analyze trade outcomes in detail."""
    tp_then_trail = 0
    sl_losses = 0
    be_exits = 0
    trail_wins = 0
    trail_losses = 0

    win_rs = []
    loss_rs = []

    for t in trades:
        pnl = t.total_pnl_percent
        if t.exit_type == 'trailing_stop' and hasattr(t, 'tp_date') and t.tp_date:
            tp_then_trail += 1
            if pnl > 0:
                trail_wins += 1
            else:
                trail_losses += 1
        elif pnl > 0:
            trail_wins += 1  # TP without trailing
        elif pnl < 0:
            sl_losses += 1
        else:
            be_exits += 1

        sl_d = abs(t.entry_price - t.initial_sl)
        if sl_d > 0:
            if t.direction == Signal.LONG:
                r = ((t.exit_price if hasattr(t, 'exit_price') and t.exit_price else t.entry_price) - t.entry_price) / sl_d
            else:
                r = (t.entry_price - (t.exit_price if hasattr(t, 'exit_price') and t.exit_price else t.entry_price)) / sl_d
            if pnl > 0:
                win_rs.append(r)
            elif pnl < 0:
                loss_rs.append(r)

    avg_win_r = np.mean(win_rs) if win_rs else 0
    avg_loss_r = np.mean(loss_rs) if loss_rs else 0

    return {
        'tp_then_trail': tp_then_trail,
        'sl_losses': sl_losses,
        'be_exits': be_exits,
        'wins': len(win_rs),
        'losses': sl_losses,
        'avg_win_r': avg_win_r,
        'avg_loss_r': avg_loss_r,
    }


if __name__ == '__main__':
    print('=' * 140)
    print('  TEST: TRAILING SL NACH TP-HIT (statt Full Close)')
    print('  Bei TP (2.0 ATR) Hit: Position bleibt offen, Trailing SL = Close +/- X*ATR')
    print('  SL bewegt sich nur in Gewinnrichtung (ratchet)')
    print('=' * 140)

    print('\n  Lade Daten...')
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
    print(f'  {len(prepared)} Paare geladen\n')

    # Trail distances to test
    trail_values = [0.50, 0.75, 1.00, 1.25, 1.50, 1.75, 2.00, 2.50, 3.00]

    results = []

    # First: Baseline (current strategy - Full Close at TP)
    print('  Testing: BASELINE (Full Close bei TP)...')
    is_t, is_eq, is_cap = backtest(prepared, all_dates, date_idx_maps,
                                    baseline, c1, volume, c2,
                                    '2010-01-01', '2018-12-31', 2.0, use_trailing=False)
    oos_t, oos_eq, oos_cap = backtest(prepared, all_dates, date_idx_maps,
                                       baseline, c1, volume, c2,
                                       '2019-01-01', '2025-12-31', 2.0, use_trailing=False)
    full_t, full_eq, full_cap = backtest(prepared, all_dates, date_idx_maps,
                                          baseline, c1, volume, c2,
                                          '2010-01-01', '2025-12-31', 2.0, use_trailing=False)

    is_m = calc_metrics(is_t, is_eq, is_cap)
    oos_m = calc_metrics(oos_t, oos_eq, oos_cap)
    full_m = calc_metrics(full_t, full_eq, full_cap)

    wins = sum(1 for t in full_t if t.total_pnl_percent > 0)
    losses = sum(1 for t in full_t if t.total_pnl_percent < 0)
    be = sum(1 for t in full_t if t.total_pnl_percent == 0)

    # Avg hold time
    hold_days = []
    for t in full_t:
        if hasattr(t, 'exit_date') and t.exit_date and t.entry_date:
            hd = (t.exit_date - t.entry_date).days
            hold_days.append(hd)
    avg_hold = np.mean(hold_days) if hold_days else 0

    results.append({
        'label': 'BASELINE (Full Close)',
        'trail': 0,
        'is': is_m, 'oos': oos_m, 'full': full_m,
        'wins': wins, 'losses': losses, 'be': be,
        'avg_hold': avg_hold,
    })

    # Test each trail distance
    for trail in trail_values:
        label = f'Trail {trail:.2f} ATR'
        print(f'  Testing: {label}...')

        is_t, is_eq, is_cap = backtest(prepared, all_dates, date_idx_maps,
                                        baseline, c1, volume, c2,
                                        '2010-01-01', '2018-12-31', trail, use_trailing=True)
        oos_t, oos_eq, oos_cap = backtest(prepared, all_dates, date_idx_maps,
                                           baseline, c1, volume, c2,
                                           '2019-01-01', '2025-12-31', trail, use_trailing=True)
        full_t, full_eq, full_cap = backtest(prepared, all_dates, date_idx_maps,
                                              baseline, c1, volume, c2,
                                              '2010-01-01', '2025-12-31', trail, use_trailing=True)

        is_m = calc_metrics(is_t, is_eq, is_cap)
        oos_m = calc_metrics(oos_t, oos_eq, oos_cap)
        full_m = calc_metrics(full_t, full_eq, full_cap)

        wins = sum(1 for t in full_t if t.total_pnl_percent > 0)
        losses = sum(1 for t in full_t if t.total_pnl_percent < 0)
        be = sum(1 for t in full_t if t.total_pnl_percent == 0)

        hold_days = []
        for t in full_t:
            if hasattr(t, 'exit_date') and t.exit_date and t.entry_date:
                hd = (t.exit_date - t.entry_date).days
                hold_days.append(hd)
        avg_hold = np.mean(hold_days) if hold_days else 0

        # Avg R of winners
        win_rs = []
        for t in full_t:
            if t.total_pnl_percent > 0:
                sl_d = abs(t.entry_price - t.initial_sl)
                if sl_d > 0:
                    if t.direction == Signal.LONG:
                        r = (t.exit_price - t.entry_price) / sl_d if hasattr(t, 'exit_price') else 0
                    else:
                        r = (t.entry_price - t.exit_price) / sl_d if hasattr(t, 'exit_price') else 0
                    win_rs.append(r)
        avg_win_r = np.mean(win_rs) if win_rs else 0

        results.append({
            'label': label,
            'trail': trail,
            'is': is_m, 'oos': oos_m, 'full': full_m,
            'wins': wins, 'losses': losses, 'be': be,
            'avg_hold': avg_hold,
            'avg_win_r': avg_win_r,
        })

    # Print results
    print('\n\n')
    print('=' * 160)
    print('  ERGEBNISSE: TRAILING SL NACH TP-HIT vs FULL CLOSE')
    print('  SL=1.5 ATR | TP-Trigger=2.0 ATR | BE@0.10 ATR | 28 Paare')
    print('=' * 160)

    print(f"\n  {'Variante':<25s} | {'CAGR IS':>9} {'CAGR OOS':>10} {'CAGR Ges':>10} | {'DD IS':>7} {'DD OOS':>8} {'DD Ges':>8} | {'PF':>6} {'WR':>6} {'Trades':>7} | {'W':>5} {'L':>5} {'BE':>5} | {'CAGR/DD':>8} {'Hold':>6} {'AvgWinR':>8}")
    print(f"  {'-'*25} | {'-'*9} {'-'*10} {'-'*10} | {'-'*7} {'-'*8} {'-'*8} | {'-'*6} {'-'*6} {'-'*7} | {'-'*5} {'-'*5} {'-'*5} | {'-'*8} {'-'*6} {'-'*8}")

    for r in results:
        oos_ratio = r['oos']['cagr'] / abs(r['oos']['max_drawdown']) if r['oos']['max_drawdown'] != 0 else 0
        avg_wr = r.get('avg_win_r', 0)
        marker = ' <-AKT' if r['trail'] == 0 else ''
        print(f"  {r['label']:<25s} | "
              f"{r['is']['cagr']:>+8.1f}% {r['oos']['cagr']:>+9.1f}% {r['full']['cagr']:>+9.1f}% | "
              f"{r['is']['max_drawdown']:>6.1f}% {r['oos']['max_drawdown']:>7.1f}% {r['full']['max_drawdown']:>7.1f}% | "
              f"{r['full']['profit_factor']:>6.2f} {r['full']['win_rate']:>5.1f}% {r['full']['total_trades']:>7d} | "
              f"{r['wins']:>5d} {r['losses']:>5d} {r['be']:>5d} | "
              f"{oos_ratio:>8.2f} {r['avg_hold']:>5.1f}d {avg_wr:>+7.2f}R{marker}")

    # Best by OOS CAGR/DD
    print('\n\n  Ranking nach OOS CAGR/DD:')
    ranked = sorted(results, key=lambda r: r['oos']['cagr'] / abs(r['oos']['max_drawdown']) if r['oos']['max_drawdown'] != 0 else 0, reverse=True)
    for i, r in enumerate(ranked[:5]):
        oos_ratio = r['oos']['cagr'] / abs(r['oos']['max_drawdown']) if r['oos']['max_drawdown'] != 0 else 0
        print(f"    {i+1}. {r['label']:<25s}  OOS: CAGR={r['oos']['cagr']:>+7.1f}%  DD={r['oos']['max_drawdown']:>6.1f}%  CAGR/DD={oos_ratio:.2f}  PF={r['oos']['profit_factor']:.2f}")

    print('\n  Ranking nach OOS CAGR:')
    ranked = sorted(results, key=lambda r: r['oos']['cagr'], reverse=True)
    for i, r in enumerate(ranked[:5]):
        oos_ratio = r['oos']['cagr'] / abs(r['oos']['max_drawdown']) if r['oos']['max_drawdown'] != 0 else 0
        print(f"    {i+1}. {r['label']:<25s}  OOS: CAGR={r['oos']['cagr']:>+7.1f}%  DD={r['oos']['max_drawdown']:>6.1f}%  CAGR/DD={oos_ratio:.2f}  PF={r['oos']['profit_factor']:.2f}")

    print()
