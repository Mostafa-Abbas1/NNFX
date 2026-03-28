"""
Test: SL=0.65 vs SL=1.50 ATR - nur AUDCAD, Jahr fuer Jahr
Vergleich der Trade-Outcomes im Detail
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np
from collections import defaultdict

from data.loader import load_all_pairs
from indicators.base import Signal, calculate_atr
from indicators.baselines import BASELINES
from indicators.confirmations import CONFIRMATIONS
from indicators.volume import VOLUME_INDICATORS
from current_strategy_summary import Trade, TradeState, _close_trade, _close_remaining
from test_rsi_confirmation import calc_metrics
import config

BE_ATR = 0.10
BASE_RISK = 0.02
MAX_DIST = 3.0
PENDING_WINDOW = 7
DD_THRESHOLDS = [(-0.15, 0.75), (-0.25, 0.50), (-0.40, 0.25)]


def backtest_single_pair(df, all_dates, date_idx_map, baseline, c1, volume, c2,
                         trade_start, trade_end, sl_atr, tp_atr, pair_name):
    capital = config.INITIAL_CAPITAL
    peak_equity = capital
    ts = pd.Timestamp(trade_start)
    te = pd.Timestamp(trade_end)
    trades = []
    eq = []
    open_t = None
    pending = None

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
        if date not in date_idx_map:
            continue

        idx = date_idx_map[date]

        # Manage open trade
        if open_t is not None:
            trade = open_t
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
                        open_t = None
                    else:
                        tp = trade.entry_price + trade.atr_at_entry * tp_atr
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
                        open_t = None
                    else:
                        tp = trade.entry_price - trade.atr_at_entry * tp_atr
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

            elif open_t is not None and trade.state == TradeState.PARTIAL:
                if trade.direction == Signal.LONG:
                    if low <= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        open_t = None
                    else:
                        ns = close - cur_atr * 2.0
                        if ns > trade.current_sl:
                            trade.current_sl = ns
                else:
                    if high >= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, 'trailing_stop', trade.risk_used, 1.0)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        open_t = None
                    else:
                        ns = close + cur_atr * 2.0
                        if ns < trade.current_sl:
                            trade.current_sl = ns

        if capital > peak_equity:
            peak_equity = capital

        # Entry logic
        if open_t is None:
            if idx < 70:
                continue
            if date.dayofweek == 4:
                continue
            bs = baseline.get_signal(df, idx)
            if bs != Signal.NEUTRAL:
                pending = (bs, PENDING_WINDOW)
            if pending is None:
                continue
            p_dir, p_days = pending
            if p_days <= 0:
                pending = None
                continue
            cp = df['close'].iat[idx]
            bv = baseline.get_baseline_value(df, idx)
            if bv != bv:
                continue
            if p_dir == Signal.LONG and cp <= bv:
                pending = None
                continue
            if p_dir == Signal.SHORT and cp >= bv:
                pending = None
                continue
            if c1.get_signal(df, idx) != p_dir:
                pending = (p_dir, p_days - 1)
                continue
            if c2.get_signal(df, idx) != p_dir:
                pending = (p_dir, p_days - 1)
                continue
            if not volume.has_volume(df, idx):
                pending = (p_dir, p_days - 1)
                continue
            atr = df['atr'].iat[idx]
            if atr != atr or atr <= 0:
                continue
            if abs(cp - bv) / atr > MAX_DIST:
                pending = (p_dir, p_days - 1)
                continue
            current_risk = get_risk()
            sl = cp - atr * sl_atr if p_dir == Signal.LONG else cp + atr * sl_atr
            trade = Trade(pair=pair_name, entry_date=date, entry_price=cp,
                          direction=p_dir, initial_sl=sl, atr_at_entry=atr)
            trade.risk_used = current_risk
            open_t = trade
            pending = None

        # Expire pending
        if pending is not None and open_t is None:
            p_dir, p_days = pending
            pending = (p_dir, p_days - 1)
            if p_days - 1 <= 0:
                pending = None

        eq.append({'date': date, 'equity': capital})

    # Close remaining
    if open_t is not None:
        fp = df['close'].iloc[-1]
        fd = df.index[-1]
        if open_t.state == TradeState.OPEN:
            _close_trade(open_t, fd, fp, 'end_of_data', open_t.risk_used)
        else:
            _close_remaining(open_t, fd, fp, 'end_of_data', open_t.risk_used, 1.0)
        capital += capital * open_t.total_pnl_percent
        trades.append(open_t)

    return trades, eq, capital


if __name__ == '__main__':
    print('Lade Daten...')
    all_data = load_all_pairs('data')

    baseline = BASELINES['alma'](period=70)
    c1 = CONFIRMATIONS['cci'](period=20)
    c2 = CONFIRMATIONS['stochastic'](k_period=14, d_period=3, smooth=5)
    volume = VOLUME_INDICATORS['wae']()

    df = all_data['AUDCAD'].copy()
    df['atr'] = calculate_atr(df, config.ATR_PERIOD)
    df = baseline.calculate(df)
    df = c1.calculate(df)
    df = c2.calculate(df)
    df = volume.calculate(df)
    date_idx_map = {d: i for i, d in enumerate(df.index)}
    all_dates = sorted(df.index.tolist())

    sl_configs = [
        (1.50, 'SL=1.50 (aktuell)'),
        (0.65, 'SL=0.65 (neu)'),
    ]
    tp_atr = 2.0

    for sl_atr, label in sl_configs:
        print(f'\n{"="*100}')
        print(f'  AUDCAD - {label} | TP=2.0 ATR | BE@0.10 ATR')
        print(f'{"="*100}')

        trades, eq, final_cap = backtest_single_pair(
            df, all_dates, date_idx_map, baseline, c1, volume, c2,
            '2010-01-01', '2025-12-31', sl_atr, tp_atr, 'AUDCAD')

        # Year by year
        yearly = defaultdict(lambda: {'trades': 0, 'wins': 0, 'losses': 0, 'be': 0, 'pnl': 0.0})
        for t in trades:
            year = str(t.entry_date.year)
            y = yearly[year]
            y['trades'] += 1
            pnl = t.total_pnl_percent
            y['pnl'] += pnl * 100
            if pnl > 0:
                y['wins'] += 1
            elif pnl < 0:
                y['losses'] += 1
            else:
                y['be'] += 1

        print(f'\n  {"Jahr":>6} | {"Trades":>7} {"Wins":>6} {"Losses":>7} {"BE":>5} | {"WR":>7} {"PnL":>10} | {"Phase":>5}')
        print(f'  {"-"*6} | {"-"*7} {"-"*6} {"-"*7} {"-"*5} | {"-"*7} {"-"*10} | {"-"*5}')

        total_t = total_w = total_l = total_be = 0
        total_pnl = 0.0

        for year in sorted(yearly.keys()):
            y = yearly[year]
            wr = y['wins'] / y['trades'] * 100 if y['trades'] > 0 else 0
            phase = 'IS' if int(year) <= 2018 else 'OOS'
            print(f'  {year:>6} | {y["trades"]:>7d} {y["wins"]:>6d} {y["losses"]:>7d} {y["be"]:>5d} | {wr:>6.1f}% {y["pnl"]:>+9.1f}% | {phase:>5}')
            total_t += y['trades']
            total_w += y['wins']
            total_l += y['losses']
            total_be += y['be']
            total_pnl += y['pnl']

        print(f'  {"-"*6} | {"-"*7} {"-"*6} {"-"*7} {"-"*5} | {"-"*7} {"-"*10} | {"-"*5}')
        wr = total_w / total_t * 100 if total_t > 0 else 0
        print(f'  {"TOTAL":>6} | {total_t:>7d} {total_w:>6d} {total_l:>7d} {total_be:>5d} | {wr:>6.1f}% {total_pnl:>+9.1f}% |')

        is_pnl = sum(yearly[y]['pnl'] for y in yearly if int(y) <= 2018)
        oos_pnl = sum(yearly[y]['pnl'] for y in yearly if int(y) >= 2019)
        print(f'\n  IS  (2010-2018): {is_pnl:>+.1f}%')
        print(f'  OOS (2019-2025): {oos_pnl:>+.1f}%')
        print(f'  Gesamt:          {total_pnl:>+.1f}%')

        # Detail: How many trades reach 0.10 ATR before SL?
        reached_be = total_w + total_be  # wins + BE exits all reached 0.10 ATR
        print(f'\n  Trades die 0.10 ATR erreichen: {reached_be}/{total_t} ({reached_be/total_t*100:.1f}%)')
        print(f'  Trades die bei SL gestoppt:    {total_l}/{total_t} ({total_l/total_t*100:.1f}%)')
        print(f'  Avg Loss pro SL-Trade:         {-sl_atr * 2.0:.2f}% (bei 2% Risk, {sl_atr} ATR SL)')

    # Direct trade-by-trade comparison
    print(f'\n\n{"="*100}')
    print(f'  TRADE-BY-TRADE ANALYSE: Welche Trades unterscheiden sich?')
    print(f'{"="*100}')

    trades_150, _, _ = backtest_single_pair(
        df, all_dates, date_idx_map, baseline, c1, volume, c2,
        '2010-01-01', '2025-12-31', 1.50, 2.0, 'AUDCAD')
    trades_065, _, _ = backtest_single_pair(
        df, all_dates, date_idx_map, baseline, c1, volume, c2,
        '2010-01-01', '2025-12-31', 0.65, 2.0, 'AUDCAD')

    # Build maps by entry date
    map_150 = {str(t.entry_date.date()): t for t in trades_150}
    map_065 = {str(t.entry_date.date()): t for t in trades_065}

    # Find trades that differ
    all_dates_set = sorted(set(list(map_150.keys()) + list(map_065.keys())))

    better_065 = 0
    worse_065 = 0
    same = 0

    print(f'\n  Trades wo SL=0.65 BESSER ist (weniger Verlust oder gleicher Gewinn):')
    count = 0
    for d in all_dates_set:
        t150 = map_150.get(d)
        t065 = map_065.get(d)
        if t150 and t065:
            pnl150 = t150.total_pnl_percent * 100
            pnl065 = t065.total_pnl_percent * 100
            if abs(pnl065 - pnl150) < 0.001:
                same += 1
            elif pnl065 > pnl150:
                better_065 += 1
                if count < 15:
                    r150 = 'WIN' if pnl150 > 0 else ('LOSS' if pnl150 < 0 else 'BE')
                    r065 = 'WIN' if pnl065 > 0 else ('LOSS' if pnl065 < 0 else 'BE')
                    print(f'    {d} | SL=1.50: {pnl150:>+6.2f}% ({r150}) | SL=0.65: {pnl065:>+6.2f}% ({r065}) | Diff: {pnl065-pnl150:>+6.2f}%')
                    count += 1
            else:
                worse_065 += 1

    print(f'\n  Trades wo SL=0.65 SCHLECHTER ist:')
    count = 0
    for d in all_dates_set:
        t150 = map_150.get(d)
        t065 = map_065.get(d)
        if t150 and t065:
            pnl150 = t150.total_pnl_percent * 100
            pnl065 = t065.total_pnl_percent * 100
            if pnl065 < pnl150 - 0.001:
                if count < 15:
                    r150 = 'WIN' if pnl150 > 0 else ('LOSS' if pnl150 < 0 else 'BE')
                    r065 = 'WIN' if pnl065 > 0 else ('LOSS' if pnl065 < 0 else 'BE')
                    print(f'    {d} | SL=1.50: {pnl150:>+6.2f}% ({r150}) | SL=0.65: {pnl065:>+6.2f}% ({r065}) | Diff: {pnl065-pnl150:>+6.2f}%')
                    count += 1

    print(f'\n  Zusammenfassung:')
    print(f'    SL=0.65 BESSER:     {better_065} Trades')
    print(f'    SL=0.65 SCHLECHTER: {worse_065} Trades')
    print(f'    GLEICH:             {same} Trades')

    # Trades only in one version (different entry due to different exit timing)
    only_150 = set(map_150.keys()) - set(map_065.keys())
    only_065 = set(map_065.keys()) - set(map_150.keys())
    print(f'    Nur in SL=1.50:     {len(only_150)} Trades')
    print(f'    Nur in SL=0.65:     {len(only_065)} Trades')

    print()
