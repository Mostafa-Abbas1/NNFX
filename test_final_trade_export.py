"""
FINALE STRATEGIE - TRADE EXPORT
================================
Exportiert alle Trades pro Paar in einzelne Dateien.

Strategie: ALMA(50), RSI(14) [55/45], Momentum(10), WAE
14 Robuste Paare, 2% Risiko, SL 1.75 ATR, TP 2.0 ATR, Trail 2.0 ATR
IS: 2010-2018 | OOS: 2019-2025
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np
from typing import Dict, List
from datetime import datetime

from data.loader import load_all_pairs, filter_date_range
from indicators.base import Signal, calculate_atr, calculate_rsi
from indicators.baselines import BASELINES
from indicators.volume import VOLUME_INDICATORS
from current_strategy_summary import (
    STRATEGY_CONFIG, Trade, TradeState, _close_trade, _close_remaining
)
from test_rsi_confirmation import calc_metrics
import config


IS_START = '2010-01-01'
IS_END = '2018-12-31'
OOS_START = '2019-01-01'
OOS_END = '2025-12-31'

RSI_PERIOD = 14
RSI_LONG_THRESHOLD = 55
RSI_SHORT_THRESHOLD = 45
MOMENTUM_PERIOD = 10
RISK_PCT = 0.02
SL_ATR = 1.75

ROBUST_14_PAIRS = sorted(['NZDJPY', 'AUDNZD', 'NZDCAD', 'GBPJPY', 'EURCHF',
                           'GBPUSD', 'AUDCAD', 'CADJPY', 'CHFJPY', 'GBPNZD',
                           'AUDUSD', 'EURGBP', 'EURNZD', 'USDJPY'])


def run_strategy_with_trades(pairs_data: Dict[str, pd.DataFrame],
                              trade_start: str = None, trade_end: str = None) -> tuple:
    """Finale Strategie - gibt Trades mit allen Details zurueck.
    Indikatoren auf vollen Daten berechnet, Trades nur in trade_start..trade_end."""

    cfg = STRATEGY_CONFIG
    partial_close_pct = 0.5
    initial_capital = config.INITIAL_CAPITAL

    baseline = BASELINES['alma'](period=50)
    volume = VOLUME_INDICATORS['wae']()

    prepared_data = {}
    for pair, df in pairs_data.items():
        df = df.copy()
        df['atr'] = calculate_atr(df, config.ATR_PERIOD)
        df = baseline.calculate(df)
        df = volume.calculate(df)
        df['rsi'] = calculate_rsi(df['close'], RSI_PERIOD)
        df['momentum'] = df['close'] - df['close'].shift(MOMENTUM_PERIOD)
        prepared_data[pair] = df

    trades: List[Trade] = []
    equity_curve = []
    capital = initial_capital

    # Extra tracking per trade
    trade_details = []

    all_dates = sorted(set().union(*[set(df.index.tolist()) for df in prepared_data.values()]))
    trade_start_ts = pd.Timestamp(trade_start) if trade_start else None
    trade_end_ts = pd.Timestamp(trade_end) if trade_end else None
    open_trades: Dict[str, Trade] = {}
    trade_extra: Dict[str, dict] = {}  # extra info per open trade
    pending_signals: Dict[str, Signal] = {}  # ALMA cross wartet auf Confirmations

    for date in all_dates:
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
                        _close_trade(trade, date, trade.current_sl, "stop_loss", RISK_PCT)
                        capital += capital * trade.total_pnl_percent
                        extra = trade_extra.pop(pair)
                        extra['capital_after'] = capital
                        trade_details.append((trade, extra))
                        trades.append(trade)
                        del open_trades[pair]
                        continue
                    tp_level = trade.entry_price + (trade.atr_at_entry * cfg['partial_tp_atr'])
                    if high >= tp_level:
                        sl_dist = abs(trade.entry_price - trade.initial_sl)
                        profit_dist = tp_level - trade.entry_price
                        r_mult = profit_dist / sl_dist if sl_dist > 0 else 0
                        trade.partial_pnl_percent = (RISK_PCT * r_mult) * partial_close_pct
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL
                        new_trailing_sl = close - (current_atr * cfg['trailing_sl_atr'])
                        if new_trailing_sl > trade.current_sl:
                            trade.current_sl = new_trailing_sl
                else:
                    if high >= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, "stop_loss", RISK_PCT)
                        capital += capital * trade.total_pnl_percent
                        extra = trade_extra.pop(pair)
                        extra['capital_after'] = capital
                        trade_details.append((trade, extra))
                        trades.append(trade)
                        del open_trades[pair]
                        continue
                    tp_level = trade.entry_price - (trade.atr_at_entry * cfg['partial_tp_atr'])
                    if low <= tp_level:
                        sl_dist = abs(trade.entry_price - trade.initial_sl)
                        profit_dist = trade.entry_price - tp_level
                        r_mult = profit_dist / sl_dist if sl_dist > 0 else 0
                        trade.partial_pnl_percent = (RISK_PCT * r_mult) * partial_close_pct
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL
                        new_trailing_sl = close + (current_atr * cfg['trailing_sl_atr'])
                        if new_trailing_sl < trade.current_sl:
                            trade.current_sl = new_trailing_sl

            elif trade.state == TradeState.PARTIAL:
                if trade.direction == Signal.LONG:
                    if low <= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, "trailing_stop", RISK_PCT, partial_close_pct)
                        capital += capital * trade.total_pnl_percent
                        extra = trade_extra.pop(pair)
                        extra['capital_after'] = capital
                        trade_details.append((trade, extra))
                        trades.append(trade)
                        del open_trades[pair]
                        continue
                    new_trailing_sl = close - (current_atr * cfg['trailing_sl_atr'])
                    if new_trailing_sl > trade.current_sl:
                        trade.current_sl = new_trailing_sl
                else:
                    if high >= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, "trailing_stop", RISK_PCT, partial_close_pct)
                        capital += capital * trade.total_pnl_percent
                        extra = trade_extra.pop(pair)
                        extra['capital_after'] = capital
                        trade_details.append((trade, extra))
                        trades.append(trade)
                        del open_trades[pair]
                        continue
                    new_trailing_sl = close + (current_atr * cfg['trailing_sl_atr'])
                    if new_trailing_sl < trade.current_sl:
                        trade.current_sl = new_trailing_sl

        # --- ENTRY LOGIC: ALMA Cross setzt Richtung, dann warten auf Confirmations ---
        for pair, df in prepared_data.items():
            if pair in open_trades:
                if pair in pending_signals:
                    del pending_signals[pair]
                continue
            if date not in df.index:
                continue
            idx = df.index.get_loc(date)

            # ALMA cross auch VOR der Trade-Periode tracken (Warmup)
            baseline_signal = baseline.get_signal(df, idx)
            if baseline_signal != Signal.NEUTRAL:
                pending_signals[pair] = baseline_signal

            # Kein pending Signal -> skip
            if pair not in pending_signals:
                continue

            direction = pending_signals[pair]

            # Preis noch auf der richtigen Seite von ALMA?
            trend = baseline.get_trend(df, idx)
            if trend != direction:
                del pending_signals[pair]
                continue

            # Nur in der Trade-Periode tatsaechlich Trades oeffnen
            if trade_start_ts and date < trade_start_ts:
                continue
            if trade_end_ts and date > trade_end_ts:
                continue

            # Freitag skip
            if date.dayofweek == 4:
                continue

            # Check Confirmations
            rsi_val = df['rsi'].iloc[idx]
            if pd.isna(rsi_val):
                continue
            if direction == Signal.LONG and rsi_val <= RSI_LONG_THRESHOLD:
                continue
            if direction == Signal.SHORT and rsi_val >= RSI_SHORT_THRESHOLD:
                continue

            mom_val = df['momentum'].iloc[idx]
            if pd.isna(mom_val):
                continue
            if direction == Signal.LONG and mom_val <= 0:
                continue
            if direction == Signal.SHORT and mom_val >= 0:
                continue

            if not volume.has_volume(df, idx):
                continue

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

            # ENTRY!
            if direction == Signal.LONG:
                sl = close_price - (atr * SL_ATR)
                tp = close_price + (atr * cfg['partial_tp_atr'])
            else:
                sl = close_price + (atr * SL_ATR)
                tp = close_price - (atr * cfg['partial_tp_atr'])

            trade = Trade(
                pair=pair, entry_date=date, entry_price=close_price,
                direction=direction, initial_sl=sl, atr_at_entry=atr
            )
            open_trades[pair] = trade
            del pending_signals[pair]
            trade_extra[pair] = {
                'rsi': rsi_val,
                'momentum': mom_val,
                'tp_level': tp,
                'baseline_value': baseline_value,
                'distance_atr': distance_atr,
                'capital_before': capital,
            }

        equity_curve.append({'date': date, 'equity': capital})

    for pair, trade in open_trades.items():
        df = prepared_data[pair]
        final_price = df['close'].iloc[-1]
        final_date = df.index[-1]
        if trade.state == TradeState.OPEN:
            _close_trade(trade, final_date, final_price, "end_of_data", RISK_PCT)
        else:
            _close_remaining(trade, final_date, final_price, "end_of_data", RISK_PCT, partial_close_pct)
        capital += capital * trade.total_pnl_percent
        extra = trade_extra.get(pair, {'rsi': 0, 'momentum': 0, 'tp_level': 0,
                                        'baseline_value': 0, 'distance_atr': 0,
                                        'capital_before': capital})
        extra['capital_after'] = capital
        trade_details.append((trade, extra))
        trades.append(trade)

    return trades, equity_curve, capital, trade_details


def write_pair_file(filepath: Path, pair: str, is_details: list, oos_details: list,
                    is_metrics: dict, oos_metrics: dict):
    """Schreibt eine Trade-Datei fuer ein einzelnes Paar."""

    lines = []
    lines.append(f"{'='*100}")
    lines.append(f"  {pair} - TRADE REPORT")
    lines.append(f"{'='*100}")
    lines.append(f"  Strategie: ALMA(50) + RSI(14) [55/45] + Momentum(10) + WAE")
    lines.append(f"  Risk: 2% | SL: 1.75 ATR | TP: 2.0 ATR (50%) | Trail: 2.0 ATR")
    lines.append(f"{'='*100}")

    for phase, details, metrics in [("IS (2010-2018)", is_details, is_metrics),
                                     ("OOS (2019-2025)", oos_details, oos_metrics)]:
        lines.append(f"\n{'='*100}")
        lines.append(f"  {phase}")
        lines.append(f"{'='*100}")

        if metrics:
            lines.append(f"\n  Zusammenfassung:")
            lines.append(f"  Trades: {metrics['total_trades']}  |  WR: {metrics['win_rate']:.1f}%  |  PF: {metrics['profit_factor']:.2f}  |  CAGR: {metrics['cagr']:.1f}%  |  MaxDD: {metrics['max_drawdown']:.1f}%")
            avg_win = metrics['avg_win']
            avg_loss = metrics['avg_loss']
            lines.append(f"  Avg Win: {avg_win:+.2f}%  |  Avg Loss: {avg_loss:+.2f}%  |  Expectancy: {metrics['expectancy']:+.4f}%")

        lines.append(f"\n  {'Nr':>4} {'Entry Date':>12} {'Dir':>6} {'Entry':>10} {'SL':>10} {'TP':>10} {'RSI':>6} {'Mom':>8} {'Exit Date':>12} {'Exit':>10} {'Reason':>14} {'PnL%':>8} {'Dauer':>6}")
        lines.append(f"  {'-'*4} {'-'*12} {'-'*6} {'-'*10} {'-'*10} {'-'*10} {'-'*6} {'-'*8} {'-'*12} {'-'*10} {'-'*14} {'-'*8} {'-'*6}")

        for i, (trade, extra) in enumerate(details, 1):
            direction = "LONG" if trade.direction == Signal.LONG else "SHORT"
            entry_date = trade.entry_date.strftime('%Y-%m-%d')
            exit_date = trade.exit_date.strftime('%Y-%m-%d') if trade.exit_date else "open"
            pnl = trade.total_pnl_percent * 100 if trade.total_pnl_percent else 0
            exit_price = f"{trade.exit_price:.5f}" if trade.exit_price else "-"
            reason = trade.exit_reason or "-"
            tp = extra.get('tp_level', 0)
            rsi = extra.get('rsi', 0)
            mom = extra.get('momentum', 0)

            # Duration in days
            if trade.exit_date and trade.entry_date:
                duration = (trade.exit_date - trade.entry_date).days
            else:
                duration = 0

            lines.append(f"  {i:>4} {entry_date:>12} {direction:>6} {trade.entry_price:>10.5f} {trade.initial_sl:>10.5f} {tp:>10.5f} {rsi:>6.1f} {mom:>+8.5f} {exit_date:>12} {exit_price:>10} {reason:>14} {pnl:>+7.2f}% {duration:>5}d")

        # Win/Loss streak
        if details:
            results = ['W' if (t.total_pnl_percent or 0) > 0 else 'L' for t, _ in details]
            max_win_streak = 0
            max_loss_streak = 0
            current = 0
            for r in results:
                if r == 'W':
                    if current > 0:
                        current += 1
                    else:
                        current = 1
                    max_win_streak = max(max_win_streak, current)
                else:
                    if current < 0:
                        current -= 1
                    else:
                        current = -1
                    max_loss_streak = max(max_loss_streak, abs(current))

            wins = sum(1 for r in results if r == 'W')
            losses = len(results) - wins

            lines.append(f"\n  Gewinner: {wins}  |  Verlierer: {losses}  |  Max Win-Streak: {max_win_streak}  |  Max Loss-Streak: {max_loss_streak}")

    lines.append(f"\n{'='*100}")
    lines.append(f"  REPORT ENDE")
    lines.append(f"{'='*100}")

    with open(filepath, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))


def main():
    print("=" * 100)
    print("  FINALE STRATEGIE - TRADE EXPORT")
    print("=" * 100)
    print(f"  14 Robuste Paare | IS: 2010-2018 | OOS: 2019-2025")
    print("=" * 100)

    # Load data
    print("\n[1] Lade Daten...")
    all_data = load_all_pairs('data')
    fx_pairs = {k: v for k, v in all_data.items() if k in ROBUST_14_PAIRS}
    print(f"  {len(fx_pairs)} Paare geladen")

    # Create output directory
    output_dir = Path('results') / 'trade_reports'
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"  Output: {output_dir}")

    # Run IS and OOS separately to get per-pair trades
    print("\n[2] Berechne IS und OOS...")

    is_all_details = {}
    oos_all_details = {}
    is_all_trades = []
    oos_all_trades = []

    for pair in ROBUST_14_PAIRS:
        df = fx_pairs[pair]

        # IS - volle Daten fuer Indikator-Warmup, Trades nur in IS-Periode
        is_t, is_e, is_c, is_d = run_strategy_with_trades(
            {pair: df}, trade_start=IS_START, trade_end=IS_END)
        is_all_details[pair] = is_d
        is_all_trades.extend(is_t)

        # OOS - volle Daten fuer Indikator-Warmup, Trades nur in OOS-Periode
        oos_t, oos_e, oos_c, oos_d = run_strategy_with_trades(
            {pair: df}, trade_start=OOS_START, trade_end=OOS_END)
        oos_all_details[pair] = oos_d
        oos_all_trades.extend(oos_t)

        is_count = len(is_all_details[pair])
        oos_count = len(oos_all_details[pair])
        print(f"  {pair}: IS {is_count} Trades | OOS {oos_count} Trades")

    # Calculate per-pair metrics
    print("\n[3] Exportiere Trade Reports...")

    for pair in ROBUST_14_PAIRS:
        is_details = is_all_details[pair]
        oos_details = oos_all_details[pair]

        # Calc metrics from trades
        is_trades = [t for t, _ in is_details]
        oos_trades = [t for t, _ in oos_details]

        is_metrics = None
        oos_metrics = None

        if is_trades:
            # Simple metrics calculation
            is_wins = [t for t in is_trades if (t.total_pnl_percent or 0) > 0]
            is_losses = [t for t in is_trades if (t.total_pnl_percent or 0) <= 0]
            is_total_win = sum(t.total_pnl_percent * 100 for t in is_wins) if is_wins else 0
            is_total_loss = abs(sum(t.total_pnl_percent * 100 for t in is_losses)) if is_losses else 0.01
            is_avg_win = is_total_win / len(is_wins) if is_wins else 0
            is_avg_loss = -is_total_loss / len(is_losses) if is_losses else 0

            # Equity for CAGR/DD
            equity = config.INITIAL_CAPITAL
            peak = equity
            max_dd = 0
            for t in is_trades:
                equity += equity * (t.total_pnl_percent or 0)
                peak = max(peak, equity)
                dd = (equity - peak) / peak * 100
                max_dd = min(max_dd, dd)

            years = 9
            total_ret = (equity / config.INITIAL_CAPITAL - 1) * 100
            cagr = ((equity / config.INITIAL_CAPITAL) ** (1/years) - 1) * 100 if equity > 0 else 0

            is_metrics = {
                'total_trades': len(is_trades),
                'win_rate': len(is_wins) / len(is_trades) * 100 if is_trades else 0,
                'profit_factor': is_total_win / is_total_loss if is_total_loss > 0 else 0,
                'cagr': cagr,
                'max_drawdown': max_dd,
                'avg_win': is_avg_win,
                'avg_loss': is_avg_loss,
                'expectancy': (is_total_win - is_total_loss) / len(is_trades) if is_trades else 0,
            }

        if oos_trades:
            oos_wins = [t for t in oos_trades if (t.total_pnl_percent or 0) > 0]
            oos_losses = [t for t in oos_trades if (t.total_pnl_percent or 0) <= 0]
            oos_total_win = sum(t.total_pnl_percent * 100 for t in oos_wins) if oos_wins else 0
            oos_total_loss = abs(sum(t.total_pnl_percent * 100 for t in oos_losses)) if oos_losses else 0.01
            oos_avg_win = oos_total_win / len(oos_wins) if oos_wins else 0
            oos_avg_loss = -oos_total_loss / len(oos_losses) if oos_losses else 0

            equity = config.INITIAL_CAPITAL
            peak = equity
            max_dd = 0
            for t in oos_trades:
                equity += equity * (t.total_pnl_percent or 0)
                peak = max(peak, equity)
                dd = (equity - peak) / peak * 100
                max_dd = min(max_dd, dd)

            years = 7
            total_ret = (equity / config.INITIAL_CAPITAL - 1) * 100
            cagr = ((equity / config.INITIAL_CAPITAL) ** (1/years) - 1) * 100 if equity > 0 else 0

            oos_metrics = {
                'total_trades': len(oos_trades),
                'win_rate': len(oos_wins) / len(oos_trades) * 100 if oos_trades else 0,
                'profit_factor': oos_total_win / oos_total_loss if oos_total_loss > 0 else 0,
                'cagr': cagr,
                'max_drawdown': max_dd,
                'avg_win': oos_avg_win,
                'avg_loss': oos_avg_loss,
                'expectancy': (oos_total_win - oos_total_loss) / len(oos_trades) if oos_trades else 0,
            }

        filepath = output_dir / f"{pair}_trades.txt"
        write_pair_file(filepath, pair, is_details, oos_details, is_metrics, oos_metrics)
        print(f"  {filepath.name} geschrieben")

    # Summary file
    print("\n[4] Schreibe Zusammenfassung...")
    summary_lines = []
    summary_lines.append(f"{'='*100}")
    summary_lines.append(f"  STRATEGIE ZUSAMMENFASSUNG - ALLE 14 PAARE")
    summary_lines.append(f"{'='*100}")
    summary_lines.append(f"  ALMA(50) + RSI(14) [55/45] + Momentum(10) + WAE")
    summary_lines.append(f"  Risk: 2% | SL: 1.75 ATR | TP: 2.0 ATR (50%) | Trail: 2.0 ATR")
    summary_lines.append(f"  Erstellt: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    summary_lines.append(f"{'='*100}")

    summary_lines.append(f"\n  {'Pair':<9} | {'IS Tr':>6} {'IS WR':>7} {'IS PF':>7} {'IS CAGR':>8} {'IS DD':>8} | {'OOS Tr':>7} {'OOS WR':>7} {'OOS PF':>7} {'OOS CAGR':>9} {'OOS DD':>8}")
    summary_lines.append(f"  {'-'*9} | {'-'*6} {'-'*7} {'-'*7} {'-'*8} {'-'*8} | {'-'*7} {'-'*7} {'-'*7} {'-'*9} {'-'*8}")

    total_is = 0
    total_oos = 0
    for pair in ROBUST_14_PAIRS:
        is_d = is_all_details[pair]
        oos_d = oos_all_details[pair]
        is_count = len(is_d)
        oos_count = len(oos_d)
        total_is += is_count
        total_oos += oos_count

        # Quick per-pair metrics
        def quick_metrics(details, years):
            trades = [t for t, _ in details]
            if not trades:
                return 0, 0, 0, 0
            wins = [t for t in trades if (t.total_pnl_percent or 0) > 0]
            losses = [t for t in trades if (t.total_pnl_percent or 0) <= 0]
            wr = len(wins) / len(trades) * 100
            tw = sum(t.total_pnl_percent * 100 for t in wins) if wins else 0
            tl = abs(sum(t.total_pnl_percent * 100 for t in losses)) if losses else 0.01
            pf = tw / tl if tl > 0 else 0
            eq = config.INITIAL_CAPITAL
            peak = eq
            mdd = 0
            for t in trades:
                eq += eq * (t.total_pnl_percent or 0)
                peak = max(peak, eq)
                dd = (eq - peak) / peak * 100
                mdd = min(mdd, dd)
            cagr = ((eq / config.INITIAL_CAPITAL) ** (1/years) - 1) * 100 if eq > 0 else 0
            return wr, pf, cagr, mdd

        is_wr, is_pf, is_cagr, is_dd = quick_metrics(is_d, 9)
        oos_wr, oos_pf, oos_cagr, oos_dd = quick_metrics(oos_d, 7)

        summary_lines.append(f"  {pair:<9} | {is_count:>6} {is_wr:>6.1f}% {is_pf:>6.2f} {is_cagr:>7.1f}% {is_dd:>7.1f}% | {oos_count:>7} {oos_wr:>6.1f}% {oos_pf:>6.2f} {oos_cagr:>8.1f}% {oos_dd:>7.1f}%")

    summary_lines.append(f"\n  Total IS Trades:  {total_is}")
    summary_lines.append(f"  Total OOS Trades: {total_oos}")
    summary_lines.append(f"  Total Trades:     {total_is + total_oos}")

    summary_lines.append(f"\n  Einzelne Trade Reports: {output_dir}/[PAIR]_trades.txt")

    summary_lines.append(f"\n{'='*100}")

    summary_path = output_dir / "_ZUSAMMENFASSUNG.txt"
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(summary_lines))
    print(f"  {summary_path.name} geschrieben")

    print(f"\n  Insgesamt: {total_is} IS + {total_oos} OOS = {total_is + total_oos} Trades")
    print(f"  {len(ROBUST_14_PAIRS)} Paar-Dateien + 1 Zusammenfassung in: {output_dir}")

    print("\n" + "=" * 100)
    print("  EXPORT ABGESCHLOSSEN")
    print("=" * 100)


if __name__ == "__main__":
    main()
