"""Analyse: Wie viele Trades sind gleichzeitig offen bei verschiedenen BE-Levels?"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np
from data.loader import load_all_pairs
from indicators.base import Signal, calculate_atr
from indicators.baselines import ALMA
from indicators.confirmations import CCI, Stochastic
from indicators.volume import WAE
from current_strategy_summary import Trade, TradeState, _close_trade, _close_remaining
import config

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

print("Lade Daten...")
all_data = load_all_pairs()
prepared = {}
baseline = ALMA(period=70)
c1 = CCI(period=20)
c2 = Stochastic(k_period=14, d_period=3, smooth=5)
volume = WAE()

for pair in TOP_20:
    df = all_data[pair].copy()
    df['atr'] = calculate_atr(df, config.ATR_PERIOD)
    df = baseline.calculate(df)
    df = c1.calculate(df)
    df = c2.calculate(df)
    df = volume.calculate(df)
    prepared[pair] = df

all_dates = sorted(set().union(*[set(df.index.tolist()) for df in prepared.values()]))
date_idx_maps = {}
for pair in prepared:
    df = prepared[pair]
    date_idx_maps[pair] = {d: i for i, d in enumerate(df.index)}

print("Daten geladen.\n")


def run_with_concurrent_tracking(be_atr, trade_start, trade_end):
    capital = config.INITIAL_CAPITAL
    peak_equity = capital
    ts = pd.Timestamp(trade_start)
    te = pd.Timestamp(trade_end)
    open_t = {}
    pending = {}
    concurrent_counts = []
    total_trades = 0
    # Track holding days
    holding_days_list = []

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
                        holding_days_list.append((date - trade.entry_date).days)
                        del open_t[pair]
                        continue
                    tp = trade.entry_price + trade.atr_at_entry * TP_ATR
                    if high >= tp:
                        sl_d = abs(trade.entry_price - trade.initial_sl)
                        r = (tp - trade.entry_price) / sl_d if sl_d > 0 else 0
                        trade.partial_pnl_percent = trade.risk_used * r * 1.0
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL
                    elif be_atr > 0 and trade.current_sl < trade.entry_price:
                        be_level = trade.entry_price + be_atr * trade.atr_at_entry
                        if high >= be_level:
                            trade.current_sl = trade.entry_price
                else:
                    if high >= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, 'stop_loss', trade.risk_used)
                        capital += capital * trade.total_pnl_percent
                        holding_days_list.append((date - trade.entry_date).days)
                        del open_t[pair]
                        continue
                    tp = trade.entry_price - trade.atr_at_entry * TP_ATR
                    if low <= tp:
                        sl_d = abs(trade.entry_price - trade.initial_sl)
                        r = (trade.entry_price - tp) / sl_d if sl_d > 0 else 0
                        trade.partial_pnl_percent = trade.risk_used * r * 1.0
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL
                    elif be_atr > 0 and trade.current_sl > trade.entry_price:
                        be_level = trade.entry_price - be_atr * trade.atr_at_entry
                        if low <= be_level:
                            trade.current_sl = trade.entry_price

            elif trade.state == TradeState.PARTIAL:
                if trade.direction == Signal.LONG:
                    if low <= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
                        capital += capital * trade.total_pnl_percent
                        holding_days_list.append((date - trade.entry_date).days)
                        del open_t[pair]
                        continue
                    ns = close - cur_atr * 2.0
                    if ns > trade.current_sl:
                        trade.current_sl = ns
                else:
                    if high >= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
                        capital += capital * trade.total_pnl_percent
                        holding_days_list.append((date - trade.entry_date).days)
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
            total_trades += 1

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

        concurrent_counts.append(len(open_t))

    counts = np.array(concurrent_counts)
    hd = np.array(holding_days_list) if holding_days_list else np.array([0])
    return counts, total_trades, hd


print("=" * 100)
print("  GLEICHZEITIG OFFENE TRADES - OOS (2019-2025)")
print("=" * 100)

print(f"\n  {'Config':>12s} | {'Avg':>5s} {'Med':>4s} {'Max':>4s} | {'Total':>6s} {'Pro/J':>6s} | "
      f"{'Avg Hold':>9s} {'Med Hold':>9s} | {'>5 open':>8s} {'>10 open':>9s} {'>15 open':>9s}")
print("  " + "-" * 95)

for be_atr in [0, 0.10, 0.25, 0.50]:
    label = "KEIN BE" if be_atr == 0 else f"BE@{be_atr:.2f}ATR"
    counts, total, hd = run_with_concurrent_tracking(be_atr, '2019-01-01', '2025-12-31')
    years = 7
    print(f"  {label:>12s} | {counts.mean():>5.1f} {np.median(counts):>4.0f} {counts.max():>4d} | "
          f"{total:>6d} {total/years:>5.0f}/y | "
          f"{hd.mean():>8.1f}d {np.median(hd):>8.0f}d | "
          f"{(counts>5).sum():>7d}d {(counts>10).sum():>8d}d {(counts>15).sum():>8d}d")
