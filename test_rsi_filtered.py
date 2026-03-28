"""
RSI + FILTER TEST
==================
RSI(14) [55/45] mit zusaetzlichen Filtern vs ohne Filter.

Filter:
  1. ADX(14) > 20 - nur trendstarke Maerkte
  2. Trendfilter - Preis ueber/unter ALMA(50) bestaetigt Richtung
  3. Volumenfilter - Tagesvolumen > 14-Tage Durchschnitt

IS: 2010-2018 | OOS: 2019-2025
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np
from typing import Dict, List
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from data.loader import load_all_pairs, filter_date_range
from indicators.base import Signal, calculate_atr, calculate_rsi
from indicators.baselines import BASELINES
from indicators.volume import VOLUME_INDICATORS
from indicators.confirmations import CONFIRMATIONS
from current_strategy_summary import (
    STRATEGY_CONFIG, Trade, TradeState, _close_trade, _close_remaining
)
from test_rsi_confirmation import run_strategy_with_rsi, calc_metrics
import config


IS_START = '2010-01-01'
IS_END = '2018-12-31'
OOS_START = '2019-01-01'
OOS_END = '2025-12-31'

RSI_PERIOD = 14
RSI_LONG_THRESHOLD = 55
RSI_SHORT_THRESHOLD = 45

ADX_PERIOD = 14
ADX_THRESHOLD = 20
VOL_MA_PERIOD = 14


def run_rsi_filtered(pairs_data: Dict[str, pd.DataFrame]) -> tuple:
    """RSI-Strategie mit ADX + Trend + Volumen Filtern."""

    cfg = STRATEGY_CONFIG
    partial_close_pct = 0.5
    initial_capital = config.INITIAL_CAPITAL

    baseline = BASELINES['alma'](period=cfg['baseline']['period'])
    volume = VOLUME_INDICATORS['wae']()
    adx = CONFIRMATIONS['adx'](period=ADX_PERIOD, threshold=ADX_THRESHOLD)

    prepared_data = {}
    for pair, df in pairs_data.items():
        df = df.copy()
        df['atr'] = calculate_atr(df, config.ATR_PERIOD)
        df = baseline.calculate(df)
        df = volume.calculate(df)
        df = adx.calculate(df)
        df['rsi'] = calculate_rsi(df['close'], RSI_PERIOD)
        # Volumen-Durchschnitt
        df['vol_ma'] = df['volume'].rolling(window=VOL_MA_PERIOD).mean()
        prepared_data[pair] = df

    trades: List[Trade] = []
    equity_curve = []
    capital = initial_capital
    filter_stats = {'adx_filtered': 0, 'trend_filtered': 0, 'vol_filtered': 0, 'passed': 0}

    all_dates = sorted(set().union(*[set(df.index.tolist()) for df in prepared_data.values()]))
    open_trades: Dict[str, Trade] = {}

    for date in all_dates:
        # ================================================================
        # PROCESS OPEN TRADES (identisch zur Base RSI)
        # ================================================================
        for pair in list(open_trades.keys()):
            if pair not in prepared_data:
                continue
            df = prepared_data[pair]
            if date not in df.index:
                continue

            idx = df.index.get_loc(date)
            trade = open_trades[pair]
            high = df['high'].iloc[idx]
            low = df['low'].iloc[idx]
            close = df['close'].iloc[idx]
            current_atr = df['atr'].iloc[idx] if not pd.isna(df['atr'].iloc[idx]) else trade.atr_at_entry

            if trade.state == TradeState.OPEN:
                if trade.direction == Signal.LONG:
                    if low <= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, "stop_loss", cfg['risk_per_trade'])
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue

                    tp_level = trade.entry_price + (trade.atr_at_entry * cfg['partial_tp_atr'])
                    if high >= tp_level:
                        sl_dist = abs(trade.entry_price - trade.initial_sl)
                        profit_dist = tp_level - trade.entry_price
                        r_mult = profit_dist / sl_dist if sl_dist > 0 else 0
                        trade.partial_pnl_percent = (cfg['risk_per_trade'] * r_mult) * partial_close_pct
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL
                        new_trailing_sl = close - (current_atr * cfg['trailing_sl_atr'])
                        if new_trailing_sl > trade.current_sl:
                            trade.current_sl = new_trailing_sl

                else:  # SHORT
                    if high >= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, "stop_loss", cfg['risk_per_trade'])
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue

                    tp_level = trade.entry_price - (trade.atr_at_entry * cfg['partial_tp_atr'])
                    if low <= tp_level:
                        sl_dist = abs(trade.entry_price - trade.initial_sl)
                        profit_dist = trade.entry_price - tp_level
                        r_mult = profit_dist / sl_dist if sl_dist > 0 else 0
                        trade.partial_pnl_percent = (cfg['risk_per_trade'] * r_mult) * partial_close_pct
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL
                        new_trailing_sl = close + (current_atr * cfg['trailing_sl_atr'])
                        if new_trailing_sl < trade.current_sl:
                            trade.current_sl = new_trailing_sl

            elif trade.state == TradeState.PARTIAL:
                if trade.direction == Signal.LONG:
                    if low <= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, "trailing_stop", cfg['risk_per_trade'], partial_close_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue
                    new_trailing_sl = close - (current_atr * cfg['trailing_sl_atr'])
                    if new_trailing_sl > trade.current_sl:
                        trade.current_sl = new_trailing_sl
                else:
                    if high >= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, "trailing_stop", cfg['risk_per_trade'], partial_close_pct)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_trades[pair]
                        continue
                    new_trailing_sl = close + (current_atr * cfg['trailing_sl_atr'])
                    if new_trailing_sl < trade.current_sl:
                        trade.current_sl = new_trailing_sl

        # ================================================================
        # ENTRY SIGNALS - RSI + 3 Filter
        # ================================================================
        for pair, df in prepared_data.items():
            if pair in open_trades:
                continue
            if date not in df.index:
                continue

            idx = df.index.get_loc(date)
            if idx < 50:
                continue

            # Skip Friday
            if cfg.get('skip_friday_signals', False) and date.dayofweek == 4:
                continue

            # 1. Baseline Cross (Trigger)
            baseline_signal = baseline.get_signal(df, idx)
            if baseline_signal == Signal.NEUTRAL:
                continue

            # 2. RSI Confirmation
            rsi_val = df['rsi'].iloc[idx]
            if pd.isna(rsi_val):
                continue

            if baseline_signal == Signal.LONG and rsi_val <= RSI_LONG_THRESHOLD:
                continue
            if baseline_signal == Signal.SHORT and rsi_val >= RSI_SHORT_THRESHOLD:
                continue

            # 3. WAE Volume (bestehend)
            if not volume.has_volume(df, idx):
                continue

            # === NEUE FILTER ===

            # 4. ADX Filter: nur trendstarke Maerkte (ADX > 20)
            adx_val = df['adx'].iloc[idx]
            if pd.isna(adx_val) or adx_val <= ADX_THRESHOLD:
                filter_stats['adx_filtered'] += 1
                continue

            # 5. Trendfilter: Preis muss Richtung bestaetigen
            trend = baseline.get_trend(df, idx)
            if baseline_signal == Signal.LONG and trend != Signal.LONG:
                filter_stats['trend_filtered'] += 1
                continue
            if baseline_signal == Signal.SHORT and trend != Signal.SHORT:
                filter_stats['trend_filtered'] += 1
                continue

            # 6. Volumenfilter: Tagesvolumen > 14-Tage Durchschnitt
            current_vol = df['volume'].iloc[idx]
            vol_ma = df['vol_ma'].iloc[idx]
            if pd.isna(vol_ma) or current_vol <= vol_ma:
                filter_stats['vol_filtered'] += 1
                continue

            filter_stats['passed'] += 1

            # Baseline Distance Filter (bestehend)
            close_price = df['close'].iloc[idx]
            atr = df['atr'].iloc[idx]
            if pd.isna(atr) or atr <= 0:
                continue

            baseline_value = baseline.get_baseline_value(df, idx)
            if pd.isna(baseline_value):
                continue

            distance_atr = abs(close_price - baseline_value) / atr
            if distance_atr > cfg['max_baseline_distance_atr']:
                continue

            # Open trade
            if baseline_signal == Signal.LONG:
                sl = close_price - (atr * cfg['sl_atr'])
            else:
                sl = close_price + (atr * cfg['sl_atr'])

            open_trades[pair] = Trade(
                pair=pair,
                entry_date=date,
                entry_price=close_price,
                direction=baseline_signal,
                initial_sl=sl,
                atr_at_entry=atr
            )

        equity_curve.append({'date': date, 'equity': capital})

    # Close remaining
    for pair, trade in open_trades.items():
        df = prepared_data[pair]
        final_price = df['close'].iloc[-1]
        final_date = df.index[-1]
        if trade.state == TradeState.OPEN:
            _close_trade(trade, final_date, final_price, "end_of_data", cfg['risk_per_trade'])
        else:
            _close_remaining(trade, final_date, final_price, "end_of_data", cfg['risk_per_trade'], partial_close_pct)
        capital += capital * trade.total_pnl_percent
        trades.append(trade)

    return trades, equity_curve, capital, filter_stats


def calc_per_pair_metrics(trades, label):
    """Berechne Metriken pro Paar."""
    if not trades:
        return {}

    trades_df = pd.DataFrame([{
        'pair': t.pair, 'pnl': t.total_pnl_percent * 100, 'r': t.r_multiple
    } for t in trades])

    results = {}
    for pair, group in trades_df.groupby('pair'):
        n = len(group)
        wins = len(group[group['pnl'] > 0])
        wr = wins / n * 100 if n > 0 else 0
        gp = group[group['pnl'] > 0]['pnl'].sum()
        gl = abs(group[group['pnl'] < 0]['pnl'].sum())
        pf = gp / gl if gl > 0 else float('inf')
        avg_r = group['r'].mean()
        total_pnl = group['pnl'].sum()
        results[pair] = {
            'trades': n, 'win_rate': wr, 'profit_factor': pf,
            'avg_r': avg_r, 'total_pnl': total_pnl
        }
    return results


def print_comparison(cur_is, cur_oos, flt_is, flt_oos, filter_stats_is, filter_stats_oos):
    """Vergleich ohne Filter vs mit Filter."""

    print("\n" + "=" * 100)
    print("  VERGLEICH: RSI OHNE FILTER  vs  RSI + ADX + TREND + VOLUMEN FILTER")
    print("=" * 100)

    rows = [
        ('CAGR',             'cagr',           '%',  '.1f'),
        ('Max Drawdown',     'max_drawdown',   '%',  '.1f'),
        ('Profit Factor',    'profit_factor',  '',   '.2f'),
        ('Win Rate',         'win_rate',       '%',  '.1f'),
        ('Avg R-Multiple',   'avg_r',          '',   '.4f'),
        ('Expectancy/Trade', 'expectancy',     '%',  '.4f'),
        ('Anzahl Trades',    'total_trades',   '',   'd'),
        ('Total Return',     'total_return',   '%',  '.1f'),
        ('Avg Win',          'avg_win',        '%',  '.2f'),
        ('Avg Loss',         'avg_loss',       '%',  '.2f'),
    ]

    header = f"  {'Metrik':<20} {'Ohne IS':>12} {'Ohne OOS':>12} {'Filter IS':>12} {'Filter OOS':>12} {'Diff OOS':>10}"
    print(f"\n{header}")
    print(f"  {'-' * 20} {'-' * 12} {'-' * 12} {'-' * 12} {'-' * 12} {'-' * 10}")

    for label, key, suffix, fmt in rows:
        ci = cur_is[key]; co = cur_oos[key]
        fi = flt_is[key]; fo = flt_oos[key]

        if key == 'total_trades':
            diff = fo - co
            print(f"  {label:<20} {ci:>9d}{suffix:>3} {co:>9d}{suffix:>3} {fi:>9d}{suffix:>3} {fo:>9d}{suffix:>3} {diff:>+7d}   ")
        else:
            diff = fo - co
            diff_str = f"{diff:+{fmt}}"
            ci_str = f"{ci:{fmt}}"
            co_str = f"{co:{fmt}}"
            fi_str = f"{fi:{fmt}}"
            fo_str = f"{fo:{fmt}}"
            print(f"  {label:<20} {ci_str:>9}{suffix:<3} {co_str:>9}{suffix:<3} {fi_str:>9}{suffix:<3} {fo_str:>9}{suffix:<3} {diff_str:>10}")

    # OOS/IS Ratio
    def ratio(oos, is_val):
        if is_val == 0 or np.isinf(is_val): return 0
        return oos / is_val

    print(f"\n  OOS/IS RATIO:")
    print(f"    {'Metrik':<20} {'Ohne OOS/IS':>14} {'Filter OOS/IS':>14} {'Besser?':>10}")
    print(f"    {'-' * 20} {'-' * 14} {'-' * 14} {'-' * 10}")

    for label, key in [('CAGR', 'cagr'), ('Win Rate', 'win_rate'),
                        ('Profit Factor', 'profit_factor'), ('Expectancy', 'expectancy')]:
        cr = ratio(cur_oos[key], cur_is[key])
        fr = ratio(flt_oos[key], flt_is[key])
        better = "JA" if fr > cr else "NEIN"
        print(f"    {label:<20} {cr:>10.2f}x    {fr:>10.2f}x    {better:>10}")

    # RRR
    print(f"\n  RISK-REWARD ANALYSE:")
    for label, m in [('Ohne IS', cur_is), ('Ohne OOS', cur_oos),
                     ('Filter IS', flt_is), ('Filter OOS', flt_oos)]:
        aw = m['avg_win']
        al = abs(m['avg_loss']) if m['avg_loss'] != 0 else 1
        rrr = aw / al
        print(f"    {label:<16} Avg Win: {m['avg_win']:>+.2f}%  Avg Loss: {m['avg_loss']:>+.2f}%  RRR: {rrr:.2f}")

    # Filter-Statistik
    print(f"\n  FILTER-STATISTIK:")
    print(f"    {'':20} {'IS':>10} {'OOS':>10}")
    print(f"    {'ADX gefiltert':<20} {filter_stats_is['adx_filtered']:>10d} {filter_stats_oos['adx_filtered']:>10d}")
    print(f"    {'Trend gefiltert':<20} {filter_stats_is['trend_filtered']:>10d} {filter_stats_oos['trend_filtered']:>10d}")
    print(f"    {'Volumen gefiltert':<20} {filter_stats_is['vol_filtered']:>10d} {filter_stats_oos['vol_filtered']:>10d}")
    print(f"    {'Durchgelassen':<20} {filter_stats_is['passed']:>10d} {filter_stats_oos['passed']:>10d}")

    # Exit Reasons
    for label, m in [('Ohne OOS', cur_oos), ('Filter OOS', flt_oos)]:
        tdf = m['trades_df']
        if len(tdf) > 0 and 'exit_reason' in tdf.columns:
            print(f"\n  EXIT-GRUENDE ({label}):")
            for reason, group in tdf.groupby('exit_reason'):
                pct = len(group) / len(tdf) * 100
                avg_pnl = group['pnl'].mean()
                print(f"    {reason:<20} {len(group):>5} ({pct:>5.1f}%)  Avg PnL: {avg_pnl:>+.2f}%")

    # Gesamt-Stabilitaet
    cur_stab = np.mean([ratio(cur_oos['cagr'], cur_is['cagr']),
                         ratio(cur_oos['win_rate'], cur_is['win_rate']),
                         ratio(cur_oos['profit_factor'], cur_is['profit_factor'])])
    flt_stab = np.mean([ratio(flt_oos['cagr'], flt_is['cagr']),
                         ratio(flt_oos['win_rate'], flt_is['win_rate']),
                         ratio(flt_oos['profit_factor'], flt_is['profit_factor'])])

    print(f"\n  GESAMT-STABILITAET:")
    print(f"    Ohne Filter:  {cur_stab:.2f}x")
    print(f"    Mit Filter:   {flt_stab:.2f}x")
    if flt_stab > cur_stab:
        print(f"    -> Filter ist STABILER ({flt_stab - cur_stab:+.2f}x)")
    else:
        print(f"    -> Ohne Filter ist STABILER ({cur_stab - flt_stab:+.2f}x)")

    print(f"\n  ZIEL-CHECK:")
    print(f"    OOS Stabilitaet >= 0.90x?  {'JA' if flt_stab >= 0.90 else 'NEIN'} ({flt_stab:.2f}x)")


def print_pair_analysis(ohne_is_trades, ohne_oos_trades, flt_is_trades, flt_oos_trades):
    """Paar-weise Analyse."""

    ohne_is = calc_per_pair_metrics(ohne_is_trades, 'ohne_is')
    ohne_oos = calc_per_pair_metrics(ohne_oos_trades, 'ohne_oos')
    flt_is = calc_per_pair_metrics(flt_is_trades, 'flt_is')
    flt_oos = calc_per_pair_metrics(flt_oos_trades, 'flt_oos')

    all_pairs = sorted(set(list(ohne_oos.keys()) + list(flt_oos.keys())))

    print("\n" + "=" * 100)
    print("  PAAR-ANALYSE: OOS PERFORMANCE")
    print("=" * 100)

    def ratio(oos, is_val):
        if is_val == 0 or np.isinf(is_val): return 0
        return oos / is_val

    print(f"\n  {'Paar':<10} {'Ohne Trades':>10} {'Ohne PF':>8} {'Ohne WR':>8} | {'Flt Trades':>10} {'Flt PF':>8} {'Flt WR':>8} | {'Stabil':>8} {'Status':>10}")
    print(f"  {'-' * 10} {'-' * 10} {'-' * 8} {'-' * 8} | {'-' * 10} {'-' * 8} {'-' * 8} | {'-' * 8} {'-' * 10}")

    stable_pairs = []
    unstable_pairs = []

    for pair in all_pairs:
        o_oos = ohne_oos.get(pair, {'trades': 0, 'profit_factor': 0, 'win_rate': 0, 'total_pnl': 0})
        f_is_p = flt_is.get(pair, {'trades': 0, 'profit_factor': 0, 'win_rate': 0, 'total_pnl': 0})
        f_oos = flt_oos.get(pair, {'trades': 0, 'profit_factor': 0, 'win_rate': 0, 'total_pnl': 0})

        # Stabilitaet: OOS PF / IS PF
        pf_ratio = ratio(f_oos['profit_factor'], f_is_p['profit_factor']) if f_is_p['trades'] > 0 else 0

        if f_oos['trades'] >= 5:
            if pf_ratio >= 0.90 and f_oos['profit_factor'] >= 1.0:
                status = "STABIL"
                stable_pairs.append(pair)
            elif pf_ratio < 0.90 or f_oos['profit_factor'] < 1.0:
                status = "INSTABIL"
                unstable_pairs.append(pair)
            else:
                status = "GRENZ"
        else:
            status = "ZU WENIG"

        o_pf = f"{o_oos['profit_factor']:.2f}" if o_oos['trades'] > 0 else "-"
        o_wr = f"{o_oos['win_rate']:.1f}%" if o_oos['trades'] > 0 else "-"
        f_pf = f"{f_oos['profit_factor']:.2f}" if f_oos['trades'] > 0 else "-"
        f_wr = f"{f_oos['win_rate']:.1f}%" if f_oos['trades'] > 0 else "-"
        stab_str = f"{pf_ratio:.2f}x" if f_is_p['trades'] > 0 and f_oos['trades'] > 0 else "-"

        print(f"  {pair:<10} {o_oos['trades']:>10} {o_pf:>8} {o_wr:>8} | {f_oos['trades']:>10} {f_pf:>8} {f_wr:>8} | {stab_str:>8} {status:>10}")

    print(f"\n  STABILE Paare (PF Ratio >= 0.90 & OOS PF >= 1.0): {len(stable_pairs)}")
    if stable_pairs:
        print(f"    {', '.join(stable_pairs)}")
    print(f"  INSTABILE Paare: {len(unstable_pairs)}")
    if unstable_pairs:
        print(f"    {', '.join(unstable_pairs)}")


def plot_comparison(cur_is, cur_oos, flt_is, flt_oos):
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle('RSI ohne Filter vs RSI + ADX + Trend + Volumen Filter', fontsize=14, fontweight='bold')

    plots = [
        (axes[0, 0], cur_is, 'Ohne Filter - In-Sample', '#2196F3'),
        (axes[0, 1], cur_oos, 'Ohne Filter - Out-of-Sample', '#FF9800'),
        (axes[1, 0], flt_is, 'Mit Filter - In-Sample', '#4CAF50'),
        (axes[1, 1], flt_oos, 'Mit Filter - Out-of-Sample', '#E91E63'),
    ]

    for ax, m, title, color in plots:
        eq = m['equity_df']
        ax.plot(eq['date'], eq['equity'], color=color, linewidth=1.0)
        ax.fill_between(eq['date'], config.INITIAL_CAPITAL, eq['equity'], alpha=0.1, color=color)
        ax.axhline(y=config.INITIAL_CAPITAL, color='gray', linestyle='--', alpha=0.5)
        ax.set_title(f"{title}\nReturn: {m['total_return']:.1f}% | CAGR: {m['cagr']:.1f}% | "
                     f"Max DD: {m['max_drawdown']:.1f}% | PF: {m['profit_factor']:.2f}",
                     fontsize=9)
        ax.set_ylabel('Kapital ($)')
        ax.grid(True, alpha=0.3)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, p: f"${x:,.0f}"))
        ax.tick_params(axis='x', rotation=45)

    plt.tight_layout()
    filepath = Path('results') / 'rsi_filtered_comparison.png'
    filepath.parent.mkdir(exist_ok=True)
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  Equity Curves gespeichert: {filepath}")


def main():
    cfg = STRATEGY_CONFIG

    print("\n" + "=" * 100)
    print("  RSI + FILTER TEST")
    print("  RSI(14) [55/45] ohne Filter  vs  RSI + ADX(14)>20 + Trend + Volumen")
    print("=" * 100)
    print(f"  IS: {IS_START} bis {IS_END}  |  OOS: {OOS_START} bis {OOS_END}")
    print(f"  Entry: ALMA(50) Cross + RSI(14) [55/45] + WAE")
    print(f"  Neue Filter: ADX(14) > {ADX_THRESHOLD} | Trend: Preis vs ALMA | Vol > SMA(Vol,{VOL_MA_PERIOD})")
    print(f"  Exit: SL {cfg['sl_atr']} ATR | TP {cfg['partial_tp_atr']} ATR (50%) | Trail {cfg['trailing_sl_atr']} ATR")
    print("=" * 100)

    # Load
    print("\n[1/6] Lade Daten...")
    pairs_data = load_all_pairs('data')
    fx_pairs = {k: v for k, v in pairs_data.items()
                if k not in ['BTCUSD', 'ETHUSD', 'BRENTCMDUSD']
                and k not in cfg['excluded_pairs']}
    print(f"  {len(fx_pairs)} Paare")

    # Split
    print("\n[2/6] Teile Daten...")
    is_pairs = {}
    oos_pairs = {}
    for pair, df in fx_pairs.items():
        is_df = filter_date_range(df, IS_START, IS_END)
        oos_df = filter_date_range(df, OOS_START, OOS_END)
        if len(is_df) > 50: is_pairs[pair] = is_df
        if len(oos_df) > 50: oos_pairs[pair] = oos_df
    print(f"  IS: {len(is_pairs)} | OOS: {len(oos_pairs)} Paare")

    # Ohne Filter IS
    print("\n[3/6] RSI ohne Filter IS...")
    c_is_t, c_is_e, c_is_c = run_strategy_with_rsi(is_pairs)
    print(f"  {len(c_is_t)} Trades, ${c_is_c:,.0f}")

    # Ohne Filter OOS
    print("[4/6] RSI ohne Filter OOS...")
    c_oos_t, c_oos_e, c_oos_c = run_strategy_with_rsi(oos_pairs)
    print(f"  {len(c_oos_t)} Trades, ${c_oos_c:,.0f}")

    # Mit Filter IS
    print("[5/6] RSI + Filter IS...")
    f_is_t, f_is_e, f_is_c, fs_is = run_rsi_filtered(is_pairs)
    print(f"  {len(f_is_t)} Trades, ${f_is_c:,.0f}")

    # Mit Filter OOS
    print("[6/6] RSI + Filter OOS...")
    f_oos_t, f_oos_e, f_oos_c, fs_oos = run_rsi_filtered(oos_pairs)
    print(f"  {len(f_oos_t)} Trades, ${f_oos_c:,.0f}")

    # Metrics
    cur_is = calc_metrics(c_is_t, c_is_e, c_is_c)
    cur_oos = calc_metrics(c_oos_t, c_oos_e, c_oos_c)
    flt_is = calc_metrics(f_is_t, f_is_e, f_is_c)
    flt_oos = calc_metrics(f_oos_t, f_oos_e, f_oos_c)

    # Print
    print_comparison(cur_is, cur_oos, flt_is, flt_oos, fs_is, fs_oos)

    # Pair analysis
    print_pair_analysis(c_is_t, c_oos_t, f_is_t, f_oos_t)

    # Plot
    plot_comparison(cur_is, cur_oos, flt_is, flt_oos)

    print("\n" + "=" * 100)
    print("  TEST ABGESCHLOSSEN")
    print("=" * 100)


if __name__ == "__main__":
    main()
