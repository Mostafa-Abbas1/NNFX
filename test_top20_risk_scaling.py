"""
TOP 20 - RISK-SKALIERUNG TEST
================================
Basis: ALMA(60) + CCI(20) + Stochastic(14,3,5) + WAE
SL=1.5, TP=2.0, Risk=2.0%, Full Close, MaxDist=3.0, Pending(7d)
Top 20 Paare

Teste verschiedene dynamische Risk-Skalierungen:
1. Fixed 2% (Referenz)
2. DD Throttle (stufenweise Reduktion bei Drawdown)
3. Proportional (Risk skaliert mit Equity/Peak)
4. Equity MA (unter 50-Tage-MA: halbes Risk)
5. Max Concurrent Trades (begrenzt Gesamtexposure)
6. Anti-Martingale (nach Verlusten weniger, nach Gewinnen mehr)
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


def backtest_risk_scaling(prepared, all_dates, date_idx_maps, baseline, c1, volume, c2,
                          trade_start, trade_end, risk_mode, risk_params=None):
    """
    Backtest with dynamic risk scaling.

    risk_mode:
      'fixed'          - always BASE_RISK
      'dd_throttle'    - reduce risk in steps based on drawdown
      'proportional'   - risk = BASE_RISK * (equity / peak)
      'equity_ma'      - if equity < MA(N): half risk
      'max_concurrent' - limit max open trades
      'anti_martingale'- reduce after losses, increase after wins
    """
    if risk_params is None:
        risk_params = {}

    capital = config.INITIAL_CAPITAL
    peak_equity = capital
    ts = pd.Timestamp(trade_start)
    te = pd.Timestamp(trade_end)
    trades = []
    eq = []
    open_t = {}
    pending = {}

    # For equity MA tracking
    equity_history = deque(maxlen=risk_params.get('ma_period', 50))
    equity_history.append(capital)

    # For anti-martingale tracking
    recent_results = deque(maxlen=risk_params.get('lookback', 5))

    # Max concurrent trades limit
    max_open = risk_params.get('max_open', 999)

    def get_current_risk():
        """Calculate current risk based on risk_mode."""
        nonlocal capital, peak_equity

        if risk_mode == 'fixed':
            return BASE_RISK

        elif risk_mode == 'dd_throttle':
            dd = (capital - peak_equity) / peak_equity if peak_equity > 0 else 0
            # dd is negative (e.g., -0.15 = 15% drawdown)
            thresholds = risk_params.get('thresholds', [
                (-0.10, 0.75),   # DD > 10%: 75% of base risk
                (-0.20, 0.50),   # DD > 20%: 50% of base risk
                (-0.30, 0.25),   # DD > 30%: 25% of base risk
            ])
            scale = 1.0
            for dd_level, risk_scale in thresholds:
                if dd < dd_level:  # dd is negative, so < means deeper drawdown
                    scale = risk_scale
            return BASE_RISK * scale

        elif risk_mode == 'proportional':
            ratio = capital / peak_equity if peak_equity > 0 else 1.0
            min_scale = risk_params.get('min_scale', 0.25)
            scale = max(ratio, min_scale)
            return BASE_RISK * scale

        elif risk_mode == 'equity_ma':
            if len(equity_history) < 10:
                return BASE_RISK
            ma = np.mean(equity_history)
            if capital < ma:
                return BASE_RISK * risk_params.get('below_ma_scale', 0.5)
            return BASE_RISK

        elif risk_mode == 'anti_martingale':
            if len(recent_results) == 0:
                return BASE_RISK
            losses = sum(1 for r in recent_results if r < 0)
            wins = sum(1 for r in recent_results if r > 0)
            lookback = len(recent_results)
            # Scale based on recent win ratio
            if lookback >= 3:
                loss_ratio = losses / lookback
                if loss_ratio >= 0.6:  # 60%+ losses recently
                    return BASE_RISK * risk_params.get('losing_scale', 0.5)
                elif loss_ratio <= 0.3:  # 70%+ wins recently
                    return BASE_RISK * risk_params.get('winning_scale', 1.5)
            return BASE_RISK

        return BASE_RISK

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
                        recent_results.append(trade.total_pnl_percent)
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
                        recent_results.append(trade.total_pnl_percent)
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
                        recent_results.append(trade.total_pnl_percent)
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
                        recent_results.append(trade.total_pnl_percent)
                        del open_t[pair]
                        continue
                    ns = close + cur_atr * 2.0
                    if ns < trade.current_sl:
                        trade.current_sl = ns

        # Update peak equity
        if capital > peak_equity:
            peak_equity = capital

        # === CHECK FOR NEW ENTRIES ===
        for pair in prepared:
            if pair in open_t:
                continue
            # Max concurrent check
            if risk_mode == 'max_concurrent' and len(open_t) >= max_open:
                break
            dim = date_idx_maps[pair]
            if date not in dim:
                continue
            idx = dim[date]
            if idx < 70:
                continue
            df = prepared[pair]
            if date.dayofweek == 4:
                continue

            # Check for new ALMA cross
            bs = baseline.get_signal(df, idx)
            if bs != Signal.NEUTRAL:
                pending[pair] = (bs, PENDING_WINDOW)

            if pair not in pending:
                continue

            p_dir, p_days = pending[pair]
            if p_days <= 0:
                del pending[pair]
                continue

            # Price must be on correct side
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

            # Max concurrent check (recheck after loop iteration)
            if risk_mode == 'max_concurrent' and len(open_t) >= max_open:
                continue

            # Get dynamic risk for this trade
            current_risk = get_current_risk()

            sl = cp - atr * SL_ATR if p_dir == Signal.LONG else cp + atr * SL_ATR
            trade = Trade(pair=pair, entry_date=date, entry_price=cp,
                          direction=p_dir, initial_sl=sl, atr_at_entry=atr)
            # Store the risk used for this specific trade
            trade.risk_used = current_risk
            open_t[pair] = trade
            del pending[pair]

        # Decrement pending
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

        equity_history.append(capital)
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
    print("  RISK-SKALIERUNG TEST")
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
    # Define all risk scaling modes to test
    # =========================================================================
    test_configs = [
        ('fixed', 'Fixed 2.0%', {}),

        # DD Throttle variants
        ('dd_throttle', 'DD-Throttle mild', {
            'thresholds': [(-0.15, 0.75), (-0.25, 0.50), (-0.40, 0.25)]
        }),
        ('dd_throttle', 'DD-Throttle streng', {
            'thresholds': [(-0.10, 0.75), (-0.20, 0.50), (-0.30, 0.25)]
        }),
        ('dd_throttle', 'DD-Throttle aggr', {
            'thresholds': [(-0.10, 0.50), (-0.20, 0.25)]
        }),

        # Proportional
        ('proportional', 'Proportional', {'min_scale': 0.25}),
        ('proportional', 'Proport. min50%', {'min_scale': 0.50}),

        # Equity MA
        ('equity_ma', 'EqMA(30) 50%', {'ma_period': 30, 'below_ma_scale': 0.5}),
        ('equity_ma', 'EqMA(50) 50%', {'ma_period': 50, 'below_ma_scale': 0.5}),
        ('equity_ma', 'EqMA(50) 25%', {'ma_period': 50, 'below_ma_scale': 0.25}),

        # Max concurrent trades
        ('max_concurrent', 'Max 3 Trades', {'max_open': 3}),
        ('max_concurrent', 'Max 5 Trades', {'max_open': 5}),
        ('max_concurrent', 'Max 8 Trades', {'max_open': 8}),
        ('max_concurrent', 'Max 10 Trades', {'max_open': 10}),

        # Anti-Martingale
        ('anti_martingale', 'AntiMart(5) 50/150', {
            'lookback': 5, 'losing_scale': 0.5, 'winning_scale': 1.5
        }),
        ('anti_martingale', 'AntiMart(5) 50/120', {
            'lookback': 5, 'losing_scale': 0.5, 'winning_scale': 1.2
        }),
        ('anti_martingale', 'AntiMart(10) 50/150', {
            'lookback': 10, 'losing_scale': 0.5, 'winning_scale': 1.5
        }),
    ]

    print(f"  Teste {len(test_configs)} Risk-Skalierungen...\n")

    results = []
    for mode, label, params in test_configs:
        is_t, is_eq, is_cap = backtest_risk_scaling(prepared, all_dates, date_idx_maps,
                                                     baseline, c1, volume, c2,
                                                     IS_START, IS_END, mode, params)
        oos_t, oos_eq, oos_cap = backtest_risk_scaling(prepared, all_dates, date_idx_maps,
                                                        baseline, c1, volume, c2,
                                                        OOS_START, OOS_END, mode, params)
        is_m = calc_metrics(is_t, is_eq, is_cap)
        oos_m = calc_metrics(oos_t, oos_eq, oos_cap)

        # Calc avg risk used
        is_risks = [t.risk_used for t in is_t if hasattr(t, 'risk_used')]
        oos_risks = [t.risk_used for t in oos_t if hasattr(t, 'risk_used')]
        is_avg_risk = np.mean(is_risks) * 100 if is_risks else 2.0
        oos_avg_risk = np.mean(oos_risks) * 100 if oos_risks else 2.0

        results.append({
            'label': label, 'mode': mode,
            'is_tr': is_m['total_trades'], 'is_wr': is_m['win_rate'],
            'is_pf': is_m['profit_factor'], 'is_cagr': is_m['cagr'],
            'is_dd': is_m['max_drawdown'], 'is_avg_risk': is_avg_risk,
            'oos_tr': oos_m['total_trades'], 'oos_wr': oos_m['win_rate'],
            'oos_pf': oos_m['profit_factor'], 'oos_cagr': oos_m['cagr'],
            'oos_dd': oos_m['max_drawdown'], 'oos_avg_risk': oos_avg_risk,
        })

        print(f"  {label:<22} IS: Tr={is_m['total_trades']:>5}, CAGR={is_m['cagr']:>5.1f}%, DD={is_m['max_drawdown']:>5.1f}%, "
              f"AvgR={is_avg_risk:.2f}%  |  "
              f"OOS: Tr={oos_m['total_trades']:>5}, CAGR={oos_m['cagr']:>5.1f}%, DD={oos_m['max_drawdown']:>5.1f}%, "
              f"AvgR={oos_avg_risk:.2f}%")

    # =========================================================================
    # Results sorted by OOS CAGR
    # =========================================================================
    print(f"\n\n  {'='*140}")
    print(f"  ERGEBNISSE (sortiert nach OOS CAGR)")
    print(f"  {'='*140}\n")

    results.sort(key=lambda x: x['oos_cagr'], reverse=True)

    print(f"  {'#':>2} {'Config':<22} | {'IS Tr':>5} {'IS WR':>6} {'IS PF':>6} {'IS CAGR':>8} {'IS DD':>7} {'AvgR':>5} | "
          f"{'OOS Tr':>6} {'OOS WR':>7} {'OOS PF':>7} {'OOS CAGR':>9} {'OOS DD':>7} {'AvgR':>5}")
    print(f"  -- {'-'*22} | {'-'*5} {'-'*6} {'-'*6} {'-'*8} {'-'*7} {'-'*5} | "
          f"{'-'*6} {'-'*7} {'-'*7} {'-'*9} {'-'*7} {'-'*5}")

    for i, r in enumerate(results, 1):
        marker = ' <<< REF' if r['mode'] == 'fixed' else ''
        if i == 1 and r['mode'] != 'fixed':
            marker = ' <<< BEST'
        print(f"  {i:>2} {r['label']:<22} | "
              f"{r['is_tr']:>5} {r['is_wr']:>5.1f}% {r['is_pf']:>6.2f} {r['is_cagr']:>7.1f}% {r['is_dd']:>6.1f}% {r['is_avg_risk']:>4.1f}% | "
              f"{r['oos_tr']:>6} {r['oos_wr']:>6.1f}% {r['oos_pf']:>7.2f} {r['oos_cagr']:>8.1f}% {r['oos_dd']:>6.1f}% {r['oos_avg_risk']:>4.1f}%{marker}")

    # =========================================================================
    # DD-adjusted ranking: CAGR/DD ratio
    # =========================================================================
    print(f"\n\n  {'='*140}")
    print(f"  RISIKO-ADJUSTIERT (OOS CAGR / |OOS DD| Ratio = hoeher ist besser)")
    print(f"  {'='*140}\n")

    for r in results:
        r['risk_adj'] = r['oos_cagr'] / abs(r['oos_dd']) if r['oos_dd'] != 0 else 0

    results_ra = sorted(results, key=lambda x: x['risk_adj'], reverse=True)

    print(f"  {'#':>2} {'Config':<22} | {'OOS CAGR':>9} {'OOS DD':>7} {'CAGR/DD':>8} | {'IS CAGR':>8} {'IS DD':>7}")
    print(f"  -- {'-'*22} | {'-'*9} {'-'*7} {'-'*8} | {'-'*8} {'-'*7}")

    for i, r in enumerate(results_ra, 1):
        marker = ' <<< REF' if r['mode'] == 'fixed' else ''
        print(f"  {i:>2} {r['label']:<22} | "
              f"{r['oos_cagr']:>8.1f}% {r['oos_dd']:>6.1f}% {r['risk_adj']:>7.3f} | "
              f"{r['is_cagr']:>7.1f}% {r['is_dd']:>6.1f}%{marker}")

    # =========================================================================
    # Category summary
    # =========================================================================
    print(f"\n\n  {'='*100}")
    print(f"  ZUSAMMENFASSUNG nach Kategorie")
    print(f"  {'='*100}\n")

    categories = {
        'Fixed': [r for r in results if r['mode'] == 'fixed'],
        'DD Throttle': [r for r in results if r['mode'] == 'dd_throttle'],
        'Proportional': [r for r in results if r['mode'] == 'proportional'],
        'Equity MA': [r for r in results if r['mode'] == 'equity_ma'],
        'Max Concurrent': [r for r in results if r['mode'] == 'max_concurrent'],
        'Anti-Martingale': [r for r in results if r['mode'] == 'anti_martingale'],
    }

    ref = [r for r in results if r['mode'] == 'fixed'][0]
    for cat_name, cat_results in categories.items():
        best = max(cat_results, key=lambda x: x['oos_cagr'])
        best_ra = max(cat_results, key=lambda x: x['risk_adj'])
        print(f"  {cat_name}:")
        print(f"    Bester CAGR: {best['label']} -> OOS CAGR={best['oos_cagr']:.1f}%, DD={best['oos_dd']:.1f}% "
              f"(vs Fixed: {best['oos_cagr']-ref['oos_cagr']:+.1f}%)")
        if best_ra != best:
            print(f"    Bester CAGR/DD: {best_ra['label']} -> OOS CAGR={best_ra['oos_cagr']:.1f}%, DD={best_ra['oos_dd']:.1f}%, "
                  f"Ratio={best_ra['risk_adj']:.3f}")
        print()


if __name__ == "__main__":
    main()
