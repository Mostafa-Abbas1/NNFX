"""Concurrent trades analysis: 20 vs 28 pairs."""
import sys, pandas as pd, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from data.loader import load_all_pairs
from indicators.base import Signal, calculate_atr
from indicators.baselines import BASELINES
from indicators.confirmations import CONFIRMATIONS
from indicators.volume import VOLUME_INDICATORS
from current_strategy_summary import Trade, TradeState, _close_trade, _close_remaining
import config

ALL_28 = sorted([
    "EURUSD","GBPUSD","AUDUSD","NZDUSD","USDCAD","USDCHF","USDJPY",
    "EURGBP","EURAUD","EURNZD","EURCAD","EURCHF","EURJPY",
    "GBPAUD","GBPNZD","GBPCAD","GBPCHF","GBPJPY",
    "AUDNZD","AUDCAD","AUDCHF","AUDJPY",
    "NZDCAD","NZDCHF","NZDJPY",
    "CADCHF","CADJPY","CHFJPY",
])
TOP_20 = sorted([
    "GBPJPY","AUDNZD","USDCHF","EURAUD","NZDCAD","NZDJPY","AUDJPY",
    "AUDUSD","GBPCAD","NZDUSD","CADJPY","AUDCAD","USDCAD","EURNZD",
    "EURCAD","GBPNZD","EURGBP","CADCHF","GBPCHF","EURUSD",
])

SL_ATR=1.5; TP_ATR=2.0; BE_ATR=0.10; BASE_RISK=0.02; MAX_DIST=3.0; PENDING_WINDOW=7
DD_THRESHOLDS=[(-0.15,0.75),(-0.25,0.50),(-0.40,0.25)]


def backtest_concurrent(prepared, all_dates, date_idx_maps, baseline, c1, volume, c2, ts, te):
    capital = config.INITIAL_CAPITAL
    peak_equity = capital
    ts = pd.Timestamp(ts)
    te = pd.Timestamp(te)
    trades = []
    open_t = {}
    pending = {}
    daily_open = []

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
                        trade.tp_date = date
                        trade.tp_price = tp
                    elif trade.current_sl < trade.entry_price:
                        be_level = trade.entry_price + BE_ATR * trade.atr_at_entry
                        if high >= be_level:
                            trade.current_sl = trade.entry_price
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
                    elif trade.current_sl > trade.entry_price:
                        be_level = trade.entry_price - BE_ATR * trade.atr_at_entry
                        if low <= be_level:
                            trade.current_sl = trade.entry_price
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

        daily_open.append(len(open_t))

    return trades, daily_open


def run_analysis(pair_list, label):
    all_data = load_all_pairs('data')
    baseline = BASELINES['alma'](period=70)
    c1 = CONFIRMATIONS['cci'](period=20)
    c2 = CONFIRMATIONS['stochastic'](k_period=14, d_period=3, smooth=5)
    volume = VOLUME_INDICATORS['wae']()

    prepared = {}
    date_idx_maps = {}
    for pair in pair_list:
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
    trades, daily_open = backtest_concurrent(
        prepared, all_dates, date_idx_maps, baseline, c1, volume, c2,
        '2010-01-01', '2025-12-31')

    hold_days = []
    for t in trades:
        if t.exit_date and t.entry_date:
            hd = (t.exit_date - t.entry_date).days
            hold_days.append(max(1, hd))

    n_days = len(daily_open)
    years = n_days / 252

    print(f"  {label} ({len(pair_list)} Paare):")
    print(f"    Trades gesamt:              {len(trades)}")
    print(f"    Trades/Jahr:                {len(trades)/years:.0f}")
    print(f"    Trades/Tag:                 {len(trades)/n_days:.1f}")
    print(f"    Gleichzeitig offen (avg):   {np.mean(daily_open):.1f}")
    print(f"    Gleichzeitig offen (med):   {np.median(daily_open):.0f}")
    print(f"    Gleichzeitig offen (max):   {max(daily_open)}")
    print(f"    Haltezeit avg:              {np.mean(hold_days):.1f} Tage")
    print(f"    Haltezeit median:           {np.median(hold_days):.0f} Tage")
    print()


if __name__ == '__main__':
    print('=' * 70)
    print('  CONCURRENT TRADES: 20 vs 28 PAARE')
    print('=' * 70)
    print()
    run_analysis(TOP_20, '20 Paare')
    run_analysis(ALL_28, '28 Paare')
