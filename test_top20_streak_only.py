"""
TOP 20 - STREAK MEAN REVERSION (nur Streak, kein DD-Throttle)
==============================================================
Basis: ALMA(60) + CCI(20) + Stochastic(14,3,5) + WAE
SL=1.5, TP=2.0, Risk=2.0%, Full Close, MaxDist=3.0, Pending(7d)

Mean-Reversion Streak-Logik:
- Nach X Gewinnen: Risk SENKEN (erwarte Verlierer-Phase)
- Nach X Verlusten: Risk ERHOEHEN (erwarte Gewinner-Phase)

Variante A: Risk darf ueber 2% gehen (bis max_risk Cap)
Variante B: Risk max 2% (nur Reduktion nach Wins, Erhoehung nur zurueck auf 2%)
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


def backtest_streak(prepared, all_dates, date_idx_maps, baseline, c1, volume, c2,
                    trade_start, trade_end, cfg):
    win_len = cfg.get('win_streak_len', 999)
    win_scale = cfg.get('win_streak_scale', 1.0)
    loss_len = cfg.get('loss_streak_len', 999)
    loss_scale = cfg.get('loss_streak_scale', 1.0)
    max_risk = cfg.get('max_risk', 0.04)
    min_risk = cfg.get('min_risk', 0.005)

    capital = config.INITIAL_CAPITAL
    ts = pd.Timestamp(trade_start)
    te = pd.Timestamp(trade_end)
    trades = []
    eq = []
    open_t = {}
    pending = {}
    consecutive_wins = 0
    consecutive_losses = 0

    def get_risk():
        risk = BASE_RISK
        if consecutive_wins >= win_len:
            risk = risk * win_scale
        elif consecutive_losses >= loss_len:
            risk = risk * loss_scale
        return max(min_risk, min(max_risk, risk))

    def record(pnl):
        nonlocal consecutive_wins, consecutive_losses
        if pnl > 0:
            consecutive_wins += 1
            consecutive_losses = 0
        elif pnl < 0:
            consecutive_losses += 1
            consecutive_wins = 0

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
                        record(trade.total_pnl_percent)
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
                        record(trade.total_pnl_percent)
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
                        record(trade.total_pnl_percent)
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
                        record(trade.total_pnl_percent)
                        del open_t[pair]
                        continue
                    ns = close + cur_atr * 2.0
                    if ns < trade.current_sl:
                        trade.current_sl = ns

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
    print("  STREAK MEAN REVERSION - NUR STREAK (kein DD-Throttle)")
    print("  ALMA(60) + CCI(20) + Stochastic(14,3,5) + WAE | SL=1.5, TP=2.0, Pending(7d)")
    print("  Top 20 Paare | Full Close | MaxDist=3.0")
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
    # Variante A: Risk darf ueber 2% (mit Cap)
    # Variante B: Risk max 2% (nur Reduktion moeglich)
    # =========================================================================
    configs = [
        # Reference
        ('Fixed 2.0%', {
            'win_streak_len': 999, 'loss_streak_len': 999,
        }),

        # ======= VARIANTE A: Risk darf ueber 2% =======
        # Streak(2)
        ('A: Str(2) 50/150', {
            'win_streak_len': 2, 'win_streak_scale': 0.5,
            'loss_streak_len': 2, 'loss_streak_scale': 1.5,
            'max_risk': 0.03,
        }),
        ('A: Str(3) 50/150', {
            'win_streak_len': 3, 'win_streak_scale': 0.5,
            'loss_streak_len': 3, 'loss_streak_scale': 1.5,
            'max_risk': 0.03,
        }),
        ('A: Str(4) 50/150', {
            'win_streak_len': 4, 'win_streak_scale': 0.5,
            'loss_streak_len': 4, 'loss_streak_scale': 1.5,
            'max_risk': 0.03,
        }),
        ('A: Str(5) 50/150', {
            'win_streak_len': 5, 'win_streak_scale': 0.5,
            'loss_streak_len': 5, 'loss_streak_scale': 1.5,
            'max_risk': 0.03,
        }),
        ('A: Str(3) 75/125', {
            'win_streak_len': 3, 'win_streak_scale': 0.75,
            'loss_streak_len': 3, 'loss_streak_scale': 1.25,
            'max_risk': 0.03,
        }),
        ('A: Str(3) 50/200', {
            'win_streak_len': 3, 'win_streak_scale': 0.5,
            'loss_streak_len': 3, 'loss_streak_scale': 2.0,
            'max_risk': 0.04,
        }),
        ('A: Str(4) 75/150', {
            'win_streak_len': 4, 'win_streak_scale': 0.75,
            'loss_streak_len': 4, 'loss_streak_scale': 1.5,
            'max_risk': 0.03,
        }),

        # ======= VARIANTE B: Risk max 2% (nur runter, nie hoch) =======
        ('B: Str(2) 50/100', {
            'win_streak_len': 2, 'win_streak_scale': 0.5,
            'loss_streak_len': 2, 'loss_streak_scale': 1.0,
            'max_risk': 0.02,
        }),
        ('B: Str(3) 50/100', {
            'win_streak_len': 3, 'win_streak_scale': 0.5,
            'loss_streak_len': 3, 'loss_streak_scale': 1.0,
            'max_risk': 0.02,
        }),
        ('B: Str(4) 50/100', {
            'win_streak_len': 4, 'win_streak_scale': 0.5,
            'loss_streak_len': 4, 'loss_streak_scale': 1.0,
            'max_risk': 0.02,
        }),
        ('B: Str(5) 50/100', {
            'win_streak_len': 5, 'win_streak_scale': 0.5,
            'loss_streak_len': 5, 'loss_streak_scale': 1.0,
            'max_risk': 0.02,
        }),
        ('B: Str(3) 75/100', {
            'win_streak_len': 3, 'win_streak_scale': 0.75,
            'loss_streak_len': 3, 'loss_streak_scale': 1.0,
            'max_risk': 0.02,
        }),
        ('B: Str(4) 75/100', {
            'win_streak_len': 4, 'win_streak_scale': 0.75,
            'loss_streak_len': 4, 'loss_streak_scale': 1.0,
            'max_risk': 0.02,
        }),
        ('B: Str(2) 75/100', {
            'win_streak_len': 2, 'win_streak_scale': 0.75,
            'loss_streak_len': 2, 'loss_streak_scale': 1.0,
            'max_risk': 0.02,
        }),
        ('B: Str(3) 25/100', {
            'win_streak_len': 3, 'win_streak_scale': 0.25,
            'loss_streak_len': 3, 'loss_streak_scale': 1.0,
            'max_risk': 0.02,
        }),
    ]

    print(f"  Teste {len(configs)} Konfigurationen...\n")
    print(f"  Variante A = Risk darf ueber 2% (nach Verlust-Streak erhoehen)")
    print(f"  Variante B = Risk max 2% (nach Gewinn-Streak nur senken)\n")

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

        var = label[0] if label[0] in ('A', 'B') else ' '
        print(f"  {label:<22} IS: CAGR={is_m['cagr']:>6.1f}%, DD={is_m['max_drawdown']:>5.1f}%, AvgR={is_avg_r:.2f}%  |  "
              f"OOS: CAGR={oos_m['cagr']:>5.1f}%, DD={oos_m['max_drawdown']:>5.1f}%, AvgR={oos_avg_r:.2f}%")

    # =========================================================================
    # Variante A Ergebnisse
    # =========================================================================
    a_results = [r for r in results if r['label'].startswith('A:')]
    b_results = [r for r in results if r['label'].startswith('B:')]
    ref = [r for r in results if r['label'] == 'Fixed 2.0%'][0]

    for group_name, group in [('VARIANTE A: Risk darf ueber 2%', a_results),
                               ('VARIANTE B: Risk max 2% (nur Reduktion)', b_results)]:
        group.sort(key=lambda x: x['oos_cagr'], reverse=True)
        print(f"\n\n  {'='*140}")
        print(f"  {group_name} (sortiert nach OOS CAGR)")
        print(f"  {'='*140}\n")

        print(f"  {'#':>2} {'Config':<22} | {'IS Tr':>5} {'IS WR':>6} {'IS PF':>6} {'IS CAGR':>8} {'IS DD':>7} {'AvgR':>5} | "
              f"{'OOS Tr':>6} {'OOS WR':>7} {'OOS PF':>7} {'OOS CAGR':>9} {'OOS DD':>7} {'AvgR':>5} | vs Fix")
        print(f"  -- {'-'*22} | {'-'*5} {'-'*6} {'-'*6} {'-'*8} {'-'*7} {'-'*5} | "
              f"{'-'*6} {'-'*7} {'-'*7} {'-'*9} {'-'*7} {'-'*5} | {'-'*6}")

        # Print ref first
        r = ref
        print(f"  -- {r['label']:<22} | "
              f"{r['is_tr']:>5} {r['is_wr']:>5.1f}% {r['is_pf']:>6.2f} {r['is_cagr']:>7.1f}% {r['is_dd']:>6.1f}% {r['is_avg_r']:>4.1f}% | "
              f"{r['oos_tr']:>6} {r['oos_wr']:>6.1f}% {r['oos_pf']:>7.2f} {r['oos_cagr']:>8.1f}% {r['oos_dd']:>6.1f}% {r['oos_avg_r']:>4.1f}% |   REF")

        for i, r in enumerate(group, 1):
            cagr_d = r['oos_cagr'] - ref['oos_cagr']
            dd_d = r['oos_dd'] - ref['oos_dd']
            print(f"  {i:>2} {r['label']:<22} | "
                  f"{r['is_tr']:>5} {r['is_wr']:>5.1f}% {r['is_pf']:>6.2f} {r['is_cagr']:>7.1f}% {r['is_dd']:>6.1f}% {r['is_avg_r']:>4.1f}% | "
                  f"{r['oos_tr']:>6} {r['oos_wr']:>6.1f}% {r['oos_pf']:>7.2f} {r['oos_cagr']:>8.1f}% {r['oos_dd']:>6.1f}% {r['oos_avg_r']:>4.1f}% | {cagr_d:>+5.1f}%")

    # =========================================================================
    # Risk-adjusted ranking across all
    # =========================================================================
    print(f"\n\n  {'='*110}")
    print(f"  RISIKO-ADJUSTIERT (OOS CAGR / |OOS DD|) - ALLE")
    print(f"  {'='*110}\n")

    for r in results:
        r['ratio'] = r['oos_cagr'] / abs(r['oos_dd']) if r['oos_dd'] != 0 else 0

    all_sorted = sorted(results, key=lambda x: x['ratio'], reverse=True)

    print(f"  {'#':>2} {'Config':<22} | {'OOS CAGR':>9} {'OOS DD':>7} {'Ratio':>7} {'AvgR':>5} | {'IS CAGR':>8} {'IS DD':>7}")
    print(f"  -- {'-'*22} | {'-'*9} {'-'*7} {'-'*7} {'-'*5} | {'-'*8} {'-'*7}")

    for i, r in enumerate(all_sorted, 1):
        marker = ' <<< REF' if r['label'] == 'Fixed 2.0%' else ''
        print(f"  {i:>2} {r['label']:<22} | "
              f"{r['oos_cagr']:>8.1f}% {r['oos_dd']:>6.1f}% {r['ratio']:>6.3f} {r['oos_avg_r']:>4.1f}% | "
              f"{r['is_cagr']:>7.1f}% {r['is_dd']:>6.1f}%{marker}")


if __name__ == "__main__":
    main()
