"""
TOP 20 - STREAK-BASIERTE RISK-SKALIERUNG
==========================================
Basis: ALMA(60) + CCI(20) + Stochastic(14,3,5) + WAE
SL=1.5, TP=2.0, Risk=2.0%, Full Close, MaxDist=3.0, Pending(7d)
DD-Throttle mild als Basis

Mean-Reversion Ansatz:
- Nach X Gewinnen in Folge: Risk SENKEN (erwarte Verlierer)
- Nach X Verlusten in Folge: Risk ERHOEHEN (erwarte Gewinner)

Teste verschiedene Streak-Laengen und Skalierungen.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np
from collections import deque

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

TOP_20 = sorted([
    "GBPJPY", "AUDNZD", "USDCHF", "EURAUD", "NZDCAD", "NZDJPY", "AUDJPY",
    "AUDUSD", "GBPCAD", "NZDUSD", "CADJPY", "AUDCAD", "USDCAD", "EURNZD",
    "EURCAD", "GBPNZD", "EURGBP", "CADCHF", "GBPCHF", "EURUSD",
])

SL_ATR = 1.5
TP_ATR = 2.0
BASE_RISK = 0.02
MAX_DIST = 3.0
PENDING_WINDOW = 7

# DD-Throttle mild thresholds (new standard)
DD_THRESHOLDS = [(-0.15, 0.75), (-0.25, 0.50), (-0.40, 0.25)]


def backtest_streak(prepared, all_dates, date_idx_maps, baseline, c1, volume, c2,
                    trade_start, trade_end, streak_config):
    """
    Backtest with streak-based risk scaling + DD-Throttle mild.

    streak_config dict:
      'use_dd_throttle': bool - apply DD-Throttle mild as base
      'win_streak_len': int - after this many consecutive wins, adjust risk
      'win_streak_scale': float - multiply risk by this after win streak (< 1.0 = reduce)
      'loss_streak_len': int - after this many consecutive losses, adjust risk
      'loss_streak_scale': float - multiply risk by this after loss streak (> 1.0 = increase)
      'max_risk': float - cap maximum risk (e.g., 0.03 = 3%)
      'min_risk': float - floor minimum risk (e.g., 0.005 = 0.5%)
    """
    use_dd = streak_config.get('use_dd_throttle', True)
    win_len = streak_config.get('win_streak_len', 3)
    win_scale = streak_config.get('win_streak_scale', 0.5)
    loss_len = streak_config.get('loss_streak_len', 3)
    loss_scale = streak_config.get('loss_streak_scale', 1.5)
    max_risk = streak_config.get('max_risk', 0.04)
    min_risk = streak_config.get('min_risk', 0.005)

    capital = config.INITIAL_CAPITAL
    peak_equity = capital
    ts = pd.Timestamp(trade_start)
    te = pd.Timestamp(trade_end)
    trades = []
    eq = []
    open_t = {}
    pending = {}

    # Track consecutive results (positive = win, negative = loss)
    consecutive_wins = 0
    consecutive_losses = 0

    def get_current_risk():
        nonlocal capital, peak_equity

        risk = BASE_RISK

        # Step 1: DD-Throttle mild adjustment
        if use_dd:
            dd = (capital - peak_equity) / peak_equity if peak_equity > 0 else 0
            for dd_level, risk_scale in DD_THRESHOLDS:
                if dd < dd_level:
                    risk = risk * risk_scale
                    break

        # Step 2: Streak adjustment
        if consecutive_wins >= win_len:
            risk = risk * win_scale
        elif consecutive_losses >= loss_len:
            risk = risk * loss_scale

        # Clamp
        risk = max(min_risk, min(max_risk, risk))
        return risk

    def record_result(pnl):
        nonlocal consecutive_wins, consecutive_losses
        if pnl > 0:
            consecutive_wins += 1
            consecutive_losses = 0
        elif pnl < 0:
            consecutive_losses += 1
            consecutive_wins = 0
        # pnl == 0: don't reset streaks

    for date in all_dates:
        if date < ts or date > te:
            continue

        # === MANAGE OPEN TRADES ===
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
                        record_result(trade.total_pnl_percent)
                        del open_t[pair]
                        continue
                    tp = trade.entry_price + trade.atr_at_entry * TP_ATR
                    if high >= tp:
                        sl_d = abs(trade.entry_price - trade.initial_sl)
                        r = (tp - trade.entry_price) / sl_d if sl_d > 0 else 0
                        trade.partial_pnl_percent = trade.risk_used * r * 1.0
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL
                else:
                    if high >= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, 'stop_loss', trade.risk_used)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        record_result(trade.total_pnl_percent)
                        del open_t[pair]
                        continue
                    tp = trade.entry_price - trade.atr_at_entry * TP_ATR
                    if low <= tp:
                        sl_d = abs(trade.entry_price - trade.initial_sl)
                        r = (trade.entry_price - tp) / sl_d if sl_d > 0 else 0
                        trade.partial_pnl_percent = trade.risk_used * r * 1.0
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL

            elif trade.state == TradeState.PARTIAL:
                if trade.direction == Signal.LONG:
                    if low <= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        record_result(trade.total_pnl_percent)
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
                        record_result(trade.total_pnl_percent)
                        del open_t[pair]
                        continue
                    ns = close + cur_atr * 2.0
                    if ns < trade.current_sl:
                        trade.current_sl = ns

        if capital > peak_equity:
            peak_equity = capital

        # === CHECK FOR NEW ENTRIES ===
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

            current_risk = get_current_risk()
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


def main():
    print("=" * 130)
    print("  STREAK-BASIERTE RISK-SKALIERUNG (Mean Reversion)")
    print("  ALMA(60) + CCI(20) + Stochastic(14,3,5) + WAE | SL=1.5, TP=2.0, Pending(7d)")
    print("  Top 20 Paare | DD-Throttle mild als Basis")
    print("=" * 130)

    print("\n  Lade Daten...")
    all_pairs = load_all_pairs('data')

    baseline = BASELINES['alma'](period=60)
    c1 = CONFIRMATIONS['cci'](period=20)
    c2 = CONFIRMATIONS['stochastic'](k_period=14, d_period=3, smooth=5)
    volume = VOLUME_INDICATORS['wae']()

    prepared = {}
    date_idx_maps = {}
    for pair in TOP_20:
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
    # Test configs
    # =========================================================================
    configs = [
        # Reference: DD-Throttle mild only (no streak logic)
        ('DD-Throt. mild only', {
            'use_dd_throttle': True,
            'win_streak_len': 999, 'win_streak_scale': 1.0,
            'loss_streak_len': 999, 'loss_streak_scale': 1.0,
        }),

        # Reference: Fixed 2% (no DD throttle, no streak)
        ('Fixed 2.0%', {
            'use_dd_throttle': False,
            'win_streak_len': 999, 'win_streak_scale': 1.0,
            'loss_streak_len': 999, 'loss_streak_scale': 1.0,
        }),

        # === STREAK ONLY (no DD throttle) ===
        # After 2 wins: reduce to 50%, after 2 losses: increase to 150%
        ('Streak(2) 50/150', {
            'use_dd_throttle': False,
            'win_streak_len': 2, 'win_streak_scale': 0.5,
            'loss_streak_len': 2, 'loss_streak_scale': 1.5,
            'max_risk': 0.03,
        }),
        ('Streak(3) 50/150', {
            'use_dd_throttle': False,
            'win_streak_len': 3, 'win_streak_scale': 0.5,
            'loss_streak_len': 3, 'loss_streak_scale': 1.5,
            'max_risk': 0.03,
        }),
        ('Streak(4) 50/150', {
            'use_dd_throttle': False,
            'win_streak_len': 4, 'win_streak_scale': 0.5,
            'loss_streak_len': 4, 'loss_streak_scale': 1.5,
            'max_risk': 0.03,
        }),
        ('Streak(5) 50/150', {
            'use_dd_throttle': False,
            'win_streak_len': 5, 'win_streak_scale': 0.5,
            'loss_streak_len': 5, 'loss_streak_scale': 1.5,
            'max_risk': 0.03,
        }),

        # Different scales
        ('Streak(3) 75/125', {
            'use_dd_throttle': False,
            'win_streak_len': 3, 'win_streak_scale': 0.75,
            'loss_streak_len': 3, 'loss_streak_scale': 1.25,
            'max_risk': 0.03,
        }),
        ('Streak(3) 50/200', {
            'use_dd_throttle': False,
            'win_streak_len': 3, 'win_streak_scale': 0.5,
            'loss_streak_len': 3, 'loss_streak_scale': 2.0,
            'max_risk': 0.04,
        }),

        # Only after losses increase (no win reduction)
        ('Loss(3) +50%', {
            'use_dd_throttle': False,
            'win_streak_len': 999, 'win_streak_scale': 1.0,
            'loss_streak_len': 3, 'loss_streak_scale': 1.5,
            'max_risk': 0.03,
        }),
        ('Loss(2) +50%', {
            'use_dd_throttle': False,
            'win_streak_len': 999, 'win_streak_scale': 1.0,
            'loss_streak_len': 2, 'loss_streak_scale': 1.5,
            'max_risk': 0.03,
        }),

        # Only after wins reduce (no loss increase)
        ('Win(3) -50%', {
            'use_dd_throttle': False,
            'win_streak_len': 3, 'win_streak_scale': 0.5,
            'loss_streak_len': 999, 'loss_streak_scale': 1.0,
        }),

        # === STREAK + DD-THROTTLE KOMBINIERT ===
        ('DD+Streak(3) 50/150', {
            'use_dd_throttle': True,
            'win_streak_len': 3, 'win_streak_scale': 0.5,
            'loss_streak_len': 3, 'loss_streak_scale': 1.5,
            'max_risk': 0.03,
        }),
        ('DD+Streak(4) 50/150', {
            'use_dd_throttle': True,
            'win_streak_len': 4, 'win_streak_scale': 0.5,
            'loss_streak_len': 4, 'loss_streak_scale': 1.5,
            'max_risk': 0.03,
        }),
        ('DD+Streak(3) 75/125', {
            'use_dd_throttle': True,
            'win_streak_len': 3, 'win_streak_scale': 0.75,
            'loss_streak_len': 3, 'loss_streak_scale': 1.25,
            'max_risk': 0.03,
        }),
        ('DD+Loss(3) +50%', {
            'use_dd_throttle': True,
            'win_streak_len': 999, 'win_streak_scale': 1.0,
            'loss_streak_len': 3, 'loss_streak_scale': 1.5,
            'max_risk': 0.03,
        }),
    ]

    print(f"  Teste {len(configs)} Konfigurationen...\n")

    results = []
    for label, cfg in configs:
        is_t, is_eq, is_cap = backtest_streak(prepared, all_dates, date_idx_maps,
                                               baseline, c1, volume, c2,
                                               IS_START, IS_END, cfg)
        oos_t, oos_eq, oos_cap = backtest_streak(prepared, all_dates, date_idx_maps,
                                                   baseline, c1, volume, c2,
                                                   OOS_START, OOS_END, cfg)
        is_m = calc_metrics(is_t, is_eq, is_cap)
        oos_m = calc_metrics(oos_t, oos_eq, oos_cap)

        is_risks = [t.risk_used for t in is_t if hasattr(t, 'risk_used')]
        oos_risks = [t.risk_used for t in oos_t if hasattr(t, 'risk_used')]
        is_avg_r = np.mean(is_risks) * 100 if is_risks else 2.0
        oos_avg_r = np.mean(oos_risks) * 100 if oos_risks else 2.0

        results.append({
            'label': label,
            'is_tr': is_m['total_trades'], 'is_wr': is_m['win_rate'],
            'is_pf': is_m['profit_factor'], 'is_cagr': is_m['cagr'],
            'is_dd': is_m['max_drawdown'], 'is_avg_r': is_avg_r,
            'oos_tr': oos_m['total_trades'], 'oos_wr': oos_m['win_rate'],
            'oos_pf': oos_m['profit_factor'], 'oos_cagr': oos_m['cagr'],
            'oos_dd': oos_m['max_drawdown'], 'oos_avg_r': oos_avg_r,
        })

        print(f"  {label:<22} IS: CAGR={is_m['cagr']:>5.1f}%, DD={is_m['max_drawdown']:>5.1f}%, AvgR={is_avg_r:.2f}%  |  "
              f"OOS: CAGR={oos_m['cagr']:>5.1f}%, DD={oos_m['max_drawdown']:>5.1f}%, AvgR={oos_avg_r:.2f}%")

    # =========================================================================
    # Results table
    # =========================================================================
    print(f"\n\n  {'='*145}")
    print(f"  ERGEBNISSE (sortiert nach OOS CAGR)")
    print(f"  {'='*145}\n")

    results.sort(key=lambda x: x['oos_cagr'], reverse=True)

    print(f"  {'#':>2} {'Config':<22} | {'IS Tr':>5} {'IS WR':>6} {'IS PF':>6} {'IS CAGR':>8} {'IS DD':>7} {'AvgR':>5} | "
          f"{'OOS Tr':>6} {'OOS WR':>7} {'OOS PF':>7} {'OOS CAGR':>9} {'OOS DD':>7} {'AvgR':>5}")
    print(f"  -- {'-'*22} | {'-'*5} {'-'*6} {'-'*6} {'-'*8} {'-'*7} {'-'*5} | "
          f"{'-'*6} {'-'*7} {'-'*7} {'-'*9} {'-'*7} {'-'*5}")

    for i, r in enumerate(results, 1):
        marker = ''
        if r['label'] == 'DD-Throt. mild only':
            marker = ' <<< STD'
        elif r['label'] == 'Fixed 2.0%':
            marker = ' <<< FIX'
        elif i == 1 and 'Streak' in r['label']:
            marker = ' <<< BEST'
        print(f"  {i:>2} {r['label']:<22} | "
              f"{r['is_tr']:>5} {r['is_wr']:>5.1f}% {r['is_pf']:>6.2f} {r['is_cagr']:>7.1f}% {r['is_dd']:>6.1f}% {r['is_avg_r']:>4.1f}% | "
              f"{r['oos_tr']:>6} {r['oos_wr']:>6.1f}% {r['oos_pf']:>7.2f} {r['oos_cagr']:>8.1f}% {r['oos_dd']:>6.1f}% {r['oos_avg_r']:>4.1f}%{marker}")

    # =========================================================================
    # CAGR/DD Ratio
    # =========================================================================
    print(f"\n\n  {'='*100}")
    print(f"  RISIKO-ADJUSTIERT (OOS CAGR / |OOS DD|)")
    print(f"  {'='*100}\n")

    for r in results:
        r['ratio'] = r['oos_cagr'] / abs(r['oos_dd']) if r['oos_dd'] != 0 else 0

    results_ra = sorted(results, key=lambda x: x['ratio'], reverse=True)

    print(f"  {'#':>2} {'Config':<22} | {'OOS CAGR':>9} {'OOS DD':>7} {'Ratio':>7} | {'IS CAGR':>8} {'IS DD':>7}")
    print(f"  -- {'-'*22} | {'-'*9} {'-'*7} {'-'*7} | {'-'*8} {'-'*7}")

    for i, r in enumerate(results_ra, 1):
        marker = ''
        if r['label'] == 'DD-Throt. mild only':
            marker = ' <<< STD'
        elif r['label'] == 'Fixed 2.0%':
            marker = ' <<< FIX'
        print(f"  {i:>2} {r['label']:<22} | "
              f"{r['oos_cagr']:>8.1f}% {r['oos_dd']:>6.1f}% {r['ratio']:>6.3f} | "
              f"{r['is_cagr']:>7.1f}% {r['is_dd']:>6.1f}%{marker}")

    # =========================================================================
    # Vergleich vs DD-Throttle mild
    # =========================================================================
    ref = [r for r in results if r['label'] == 'DD-Throt. mild only'][0]
    print(f"\n\n  {'='*100}")
    print(f"  VERGLEICH vs DD-Throttle mild (Standard)")
    print(f"  {'='*100}\n")

    for r in sorted(results, key=lambda x: x['oos_cagr'], reverse=True):
        cagr_d = r['oos_cagr'] - ref['oos_cagr']
        dd_d = r['oos_dd'] - ref['oos_dd']
        print(f"  {r['label']:<22} OOS CAGR: {r['oos_cagr']:>5.1f}% ({cagr_d:>+5.1f}%)  "
              f"OOS DD: {r['oos_dd']:>5.1f}% ({dd_d:>+5.1f}%)")


if __name__ == "__main__":
    main()
