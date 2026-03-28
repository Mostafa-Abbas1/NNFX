"""
FINALE STRATEGIE - VOLLSTAENDIGER BACKTEST + EQUITY CURVE
===========================================================
ALMA(70) + CCI(20) + Stochastic(14,3,5) + WAE
SL=1.5, TP=2.0, Risk=2.0%, DD-Throttle mild, Pending(7d)
Full Close, MaxDist=3.0, Top 20 Paare

Testet IS (2010-2018), OOS (2019-2025) und GESAMT (2010-2025)
Erzeugt Equity-Curve als PNG.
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
from datetime import datetime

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
DD_THRESHOLDS = [(-0.15, 0.75), (-0.25, 0.50), (-0.40, 0.25)]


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
    print("=" * 100)
    print("  FINALE STRATEGIE - VOLLSTAENDIGER BACKTEST")
    print("=" * 100)

    print("\n  === STRATEGIE-ZUSAMMENFASSUNG ===\n")
    print("  Baseline:      ALMA(70)")
    print("  C1:            CCI(20) > 0 = LONG, < 0 = SHORT")
    print("  C2:            Stochastic(K=14, D=3, Smooth=5)")
    print("  Volume:        WAE (default)")
    print("  Exit:          Keiner (nur SL/Trailing)")
    print("  Entry:         Pending(7d) - ALMA Cross + 7 Tage Bestaetigung")
    print("  SL:            1.5 ATR")
    print("  TP:            2.0 ATR (Full Close 100%)")
    print("  Trail:         2.0 ATR (nach TP-Hit, PARTIAL blockiert Paar)")
    print("  Risk:          2.0% pro Trade")
    print("  Risk-Skalierung: DD-Throttle mild")
    print("                   DD > 15%: Risk 1.5% (75%)")
    print("                   DD > 25%: Risk 1.0% (50%)")
    print("                   DD > 40%: Risk 0.5% (25%)")
    print("  MaxDist:       3.0 ATR")
    print("  Friday:        Kein Entry am Freitag")
    print("  Paare:         20 (Top 20 Score)")
    print("  Startkapital:  10.000")

    print("\n  Lade Daten...")
    all_pairs = load_all_pairs('data')

    baseline = BASELINES['alma'](period=70)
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
    # Run IS, OOS, and FULL backtests
    # =========================================================================
    print("  Backtesting...\n")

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
    # Print results
    # =========================================================================
    print(f"  {'='*80}")
    print(f"  ERGEBNISSE")
    print(f"  {'='*80}\n")

    print(f"  {'Metrik':<25} {'IS (2010-2018)':>15} {'OOS (2019-2025)':>17} {'GESAMT (2010-2025)':>20}")
    print(f"  {'-'*25} {'-'*15} {'-'*17} {'-'*20}")
    print(f"  {'Trades':<25} {is_m['total_trades']:>15} {oos_m['total_trades']:>17} {full_m['total_trades']:>20}")
    print(f"  {'Win Rate':<25} {is_m['win_rate']:>14.1f}% {oos_m['win_rate']:>16.1f}% {full_m['win_rate']:>19.1f}%")
    print(f"  {'Profit Factor':<25} {is_m['profit_factor']:>15.2f} {oos_m['profit_factor']:>17.2f} {full_m['profit_factor']:>20.2f}")
    print(f"  {'CAGR':<25} {is_m['cagr']:>14.1f}% {oos_m['cagr']:>16.1f}% {full_m['cagr']:>19.1f}%")
    print(f"  {'Max Drawdown':<25} {is_m['max_drawdown']:>14.1f}% {oos_m['max_drawdown']:>16.1f}% {full_m['max_drawdown']:>19.1f}%")
    print(f"  {'Endkapital':<25} {is_cap:>15,.0f} {oos_cap:>17,.0f} {full_cap:>20,.0f}")

    # Avg risk used
    is_risks = [t.risk_used for t in is_t if hasattr(t, 'risk_used')]
    oos_risks = [t.risk_used for t in oos_t if hasattr(t, 'risk_used')]
    full_risks = [t.risk_used for t in full_t if hasattr(t, 'risk_used')]
    print(f"  {'Avg Risk pro Trade':<25} {np.mean(is_risks)*100:>14.2f}% {np.mean(oos_risks)*100:>16.2f}% {np.mean(full_risks)*100:>19.2f}%")

    # Win/Loss breakdown
    is_wins = sum(1 for t in is_t if t.total_pnl_percent > 0)
    is_losses = sum(1 for t in is_t if t.total_pnl_percent <= 0)
    oos_wins = sum(1 for t in oos_t if t.total_pnl_percent > 0)
    oos_losses = sum(1 for t in oos_t if t.total_pnl_percent <= 0)
    full_wins = sum(1 for t in full_t if t.total_pnl_percent > 0)
    full_losses = sum(1 for t in full_t if t.total_pnl_percent <= 0)
    print(f"  {'Wins / Losses':<25} {is_wins:>7} / {is_losses:<6} {oos_wins:>9} / {oos_losses:<6} {full_wins:>11} / {full_losses:<6}")

    # Avg win / avg loss
    is_avg_win = np.mean([t.total_pnl_percent for t in is_t if t.total_pnl_percent > 0]) * 100 if is_wins else 0
    is_avg_loss = np.mean([t.total_pnl_percent for t in is_t if t.total_pnl_percent <= 0]) * 100 if is_losses else 0
    oos_avg_win = np.mean([t.total_pnl_percent for t in oos_t if t.total_pnl_percent > 0]) * 100 if oos_wins else 0
    oos_avg_loss = np.mean([t.total_pnl_percent for t in oos_t if t.total_pnl_percent <= 0]) * 100 if oos_losses else 0
    full_avg_win = np.mean([t.total_pnl_percent for t in full_t if t.total_pnl_percent > 0]) * 100 if full_wins else 0
    full_avg_loss = np.mean([t.total_pnl_percent for t in full_t if t.total_pnl_percent <= 0]) * 100 if full_losses else 0
    print(f"  {'Avg Win':<25} {is_avg_win:>14.2f}% {oos_avg_win:>16.2f}% {full_avg_win:>19.2f}%")
    print(f"  {'Avg Loss':<25} {is_avg_loss:>14.2f}% {oos_avg_loss:>16.2f}% {full_avg_loss:>19.2f}%")

    # Avg holding days
    is_hold = np.mean([t.holding_days for t in is_t]) if is_t else 0
    oos_hold = np.mean([t.holding_days for t in oos_t]) if oos_t else 0
    full_hold = np.mean([t.holding_days for t in full_t]) if full_t else 0
    print(f"  {'Avg Holding (Tage)':<25} {is_hold:>15.1f} {oos_hold:>17.1f} {full_hold:>20.1f}")

    # CAGR/DD ratio
    is_ratio = is_m['cagr'] / abs(is_m['max_drawdown']) if is_m['max_drawdown'] != 0 else 0
    oos_ratio = oos_m['cagr'] / abs(oos_m['max_drawdown']) if oos_m['max_drawdown'] != 0 else 0
    full_ratio = full_m['cagr'] / abs(full_m['max_drawdown']) if full_m['max_drawdown'] != 0 else 0
    print(f"  {'CAGR/DD Ratio':<25} {is_ratio:>15.3f} {oos_ratio:>17.3f} {full_ratio:>20.3f}")

    # =========================================================================
    # Generate Equity Curve PNG
    # =========================================================================
    print(f"\n  Erstelle Equity-Curve Graph...")

    full_eq_df = pd.DataFrame(full_eq)
    full_eq_df['date'] = pd.to_datetime(full_eq_df['date'])

    # Calculate drawdown series
    full_eq_df['peak'] = full_eq_df['equity'].cummax()
    full_eq_df['drawdown'] = (full_eq_df['equity'] - full_eq_df['peak']) / full_eq_df['peak'] * 100

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10), height_ratios=[3, 1],
                                     gridspec_kw={'hspace': 0.15})

    # === Equity Curve ===
    oos_boundary = pd.Timestamp('2019-01-01')
    is_mask = full_eq_df['date'] < oos_boundary
    oos_mask = full_eq_df['date'] >= oos_boundary

    ax1.plot(full_eq_df.loc[is_mask, 'date'], full_eq_df.loc[is_mask, 'equity'],
             color='#2196F3', linewidth=1.5, label='IS (2010-2018)')
    ax1.plot(full_eq_df.loc[oos_mask, 'date'], full_eq_df.loc[oos_mask, 'equity'],
             color='#FF9800', linewidth=1.5, label='OOS (2019-2025)')

    ax1.axvline(x=oos_boundary, color='red', linestyle='--', alpha=0.7, label='IS/OOS Grenze')

    ax1.set_ylabel('Equity', fontsize=12)
    ax1.set_title(
        f'NNFX Strategie: ALMA(70) + CCI(20) + Stoch(14,3,5) + WAE\n'
        f'SL=1.5 TP=2.0 Risk=2% DD-Throttle | Pending(7d) | 20 Paare\n'
        f'GESAMT: CAGR={full_m["cagr"]:.1f}%, DD={full_m["max_drawdown"]:.1f}%, '
        f'WR={full_m["win_rate"]:.1f}%, PF={full_m["profit_factor"]:.2f}, '
        f'Trades={full_m["total_trades"]} | '
        f'Endkapital: {full_cap:,.0f}',
        fontsize=11, fontweight='bold'
    )
    ax1.legend(loc='upper left', fontsize=10)
    ax1.set_yscale('log')
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(full_eq_df['date'].iloc[0], full_eq_df['date'].iloc[-1])

    # Add IS/OOS annotations
    is_y = full_eq_df.loc[is_mask, 'equity'].iloc[-1] if is_mask.any() else 0
    ax1.annotate(f'IS Ende: {is_cap:,.0f}\nCAGR={is_m["cagr"]:.1f}%',
                 xy=(oos_boundary, is_y), xytext=(-120, 30),
                 textcoords='offset points', fontsize=9,
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='lightblue', alpha=0.8),
                 arrowprops=dict(arrowstyle='->', color='gray'))

    # === Drawdown Chart ===
    ax2.fill_between(full_eq_df['date'], full_eq_df['drawdown'], 0,
                     color='red', alpha=0.3)
    ax2.plot(full_eq_df['date'], full_eq_df['drawdown'],
             color='red', linewidth=0.8, alpha=0.7)
    ax2.axvline(x=oos_boundary, color='red', linestyle='--', alpha=0.7)
    ax2.set_ylabel('Drawdown (%)', fontsize=12)
    ax2.set_xlabel('Jahr', fontsize=12)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(full_eq_df['date'].iloc[0], full_eq_df['date'].iloc[-1])

    # Format x-axis
    for ax in [ax1, ax2]:
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))

    plt.tight_layout()
    out_path = str(Path(__file__).parent / 'final_strategy_equity.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Graph gespeichert: {out_path}")

    # =========================================================================
    # Trade exit reasons
    # =========================================================================
    print(f"\n\n  {'='*60}")
    print(f"  EXIT-GRUENDE (GESAMT)")
    print(f"  {'='*60}\n")

    reasons = {}
    for t in full_t:
        r = t.exit_reason or 'unknown'
        if r not in reasons:
            reasons[r] = {'count': 0, 'wins': 0, 'total_pnl': 0}
        reasons[r]['count'] += 1
        if t.total_pnl_percent > 0:
            reasons[r]['wins'] += 1
        reasons[r]['total_pnl'] += t.total_pnl_percent

    for reason, data in sorted(reasons.items(), key=lambda x: x[1]['count'], reverse=True):
        wr = data['wins'] / data['count'] * 100 if data['count'] > 0 else 0
        print(f"  {reason:<20} {data['count']:>5} Trades  WR={wr:>5.1f}%  "
              f"Total PnL={data['total_pnl']*100:>+7.1f}%")

    print(f"\n\n  {'='*60}")
    print(f"  PAARE (GESAMT)")
    print(f"  {'='*60}\n")

    pair_stats = {}
    for t in full_t:
        if t.pair not in pair_stats:
            pair_stats[t.pair] = {'count': 0, 'wins': 0, 'total_pnl': 0}
        pair_stats[t.pair]['count'] += 1
        if t.total_pnl_percent > 0:
            pair_stats[t.pair]['wins'] += 1
        pair_stats[t.pair]['total_pnl'] += t.total_pnl_percent

    print(f"  {'Pair':<10} {'Trades':>7} {'Wins':>6} {'WR':>6} {'Total PnL':>10}")
    print(f"  {'-'*10} {'-'*7} {'-'*6} {'-'*6} {'-'*10}")
    for pair in sorted(pair_stats.keys()):
        d = pair_stats[pair]
        wr = d['wins'] / d['count'] * 100 if d['count'] > 0 else 0
        print(f"  {pair:<10} {d['count']:>7} {d['wins']:>6} {wr:>5.1f}% {d['total_pnl']*100:>+9.1f}%")


if __name__ == "__main__":
    main()
