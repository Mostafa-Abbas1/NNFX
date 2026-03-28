"""
Test: Bei 0.10 ATR Profit, SL nicht zum BE sondern zu verschiedenen Levels
zwischen Original-SL (-1.5 ATR) und BE (0.0 ATR).
Idee: Preis geht oft zum BE zurueck und dann doch zum TP.
Ein SL knapp unter BE koennte mehr Trades am Leben halten.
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
BE_TRIGGER = 0.10  # Trigger bleibt bei 0.10 ATR
BASE_RISK = 0.02
MAX_DIST = 3.0
PENDING_WINDOW = 7
DD_THRESHOLDS = [(-0.15, 0.75), (-0.25, 0.50), (-0.40, 0.25)]


def backtest(prepared, all_dates, date_idx_maps, baseline, c1, volume, c2,
             trade_start, trade_end, sl_move_atr):
    """
    sl_move_atr: Wohin der SL verschoben wird (relativ zum Entry in ATR)
      0.00 = Breakeven (aktuell)
     -0.10 = 0.10 ATR unter Entry (kleiner Verlust)
     -0.25 = 0.25 ATR unter Entry
     -0.50 = 0.50 ATR unter Entry
     -1.00 = 1.00 ATR unter Entry
     -1.50 = kein Move (Original SL bleibt)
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

                    tp_level = trade.entry_price + trade.atr_at_entry * TP_ATR
                    if high >= tp_level:
                        sl_d = abs(trade.entry_price - trade.initial_sl)
                        r = (tp_level - trade.entry_price) / sl_d if sl_d > 0 else 0
                        trade.partial_pnl_percent = trade.risk_used * r * 1.0
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL
                        trade.tp_date = date
                        trade.tp_price = tp_level

                    elif not getattr(trade, '_sl_adjusted', False):
                        be_level = trade.entry_price + BE_TRIGGER * trade.atr_at_entry
                        if high >= be_level:
                            # SL verschieben zum gewaehlten Level
                            new_sl = trade.entry_price + sl_move_atr * trade.atr_at_entry
                            # Nicht schlechter als original SL
                            if new_sl > trade.initial_sl:
                                trade.current_sl = new_sl
                            trade._sl_adjusted = True

                else:  # SHORT
                    if high >= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, 'stop_loss', trade.risk_used)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        continue

                    tp_level = trade.entry_price - trade.atr_at_entry * TP_ATR
                    if low <= tp_level:
                        sl_d = abs(trade.entry_price - trade.initial_sl)
                        r = (trade.entry_price - tp_level) / sl_d if sl_d > 0 else 0
                        trade.partial_pnl_percent = trade.risk_used * r * 1.0
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL
                        trade.tp_date = date
                        trade.tp_price = tp_level

                    elif not getattr(trade, '_sl_adjusted', False):
                        be_level = trade.entry_price - BE_TRIGGER * trade.atr_at_entry
                        if low <= be_level:
                            new_sl = trade.entry_price - sl_move_atr * trade.atr_at_entry
                            if new_sl < trade.initial_sl:
                                trade.current_sl = new_sl
                            trade._sl_adjusted = True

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


if __name__ == '__main__':
    print('=' * 160)
    print('  TEST: SL-VERSCHIEBUNG BEI 0.10 ATR TRIGGER - LEVELS ZWISCHEN ORIGINAL-SL UND BE')
    print('  Trigger: 0.10 ATR in Profit | SL wird zu verschiedenen Levels verschoben')
    print('  Hypothese: SL knapp unter BE haelt mehr Trades am Leben die dann TP erreichen')
    print('=' * 160)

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

    # SL move levels to test (relative to entry in ATR)
    # 0.00 = BE (aktuell), negative = unter BE (Richtung Original-SL)
    sl_levels = [
        (0.00,  'BE @ 0.00 ATR (aktuell)'),
        (-0.05, 'SL @ -0.05 ATR'),
        (-0.10, 'SL @ -0.10 ATR'),
        (-0.15, 'SL @ -0.15 ATR'),
        (-0.20, 'SL @ -0.20 ATR'),
        (-0.25, 'SL @ -0.25 ATR'),
        (-0.30, 'SL @ -0.30 ATR'),
        (-0.40, 'SL @ -0.40 ATR'),
        (-0.50, 'SL @ -0.50 ATR'),
        (-0.75, 'SL @ -0.75 ATR'),
        (-1.00, 'SL @ -1.00 ATR'),
        (-1.25, 'SL @ -1.25 ATR'),
        (-1.50, 'KEIN MOVE (Original SL)'),
    ]

    results = []

    for sl_move, label in sl_levels:
        print(f'  Testing: {label}...')

        is_t, is_eq, is_cap = backtest(prepared, all_dates, date_idx_maps,
                                        baseline, c1, volume, c2,
                                        '2010-01-01', '2018-12-31', sl_move)
        oos_t, oos_eq, oos_cap = backtest(prepared, all_dates, date_idx_maps,
                                           baseline, c1, volume, c2,
                                           '2019-01-01', '2025-12-31', sl_move)
        full_t, full_eq, full_cap = backtest(prepared, all_dates, date_idx_maps,
                                              baseline, c1, volume, c2,
                                              '2010-01-01', '2025-12-31', sl_move)

        is_m = calc_metrics(is_t, is_eq, is_cap)
        oos_m = calc_metrics(oos_t, oos_eq, oos_cap)
        full_m = calc_metrics(full_t, full_eq, full_cap)

        wins = sum(1 for t in full_t if t.total_pnl_percent > 0)
        losses = sum(1 for t in full_t if t.total_pnl_percent < 0)
        be_exits = sum(1 for t in full_t if t.total_pnl_percent == 0)

        # Count how many trades got SL adjusted
        adjusted = sum(1 for t in full_t if getattr(t, '_sl_adjusted', False))

        # Avg loss size for losing trades
        loss_pcts = [t.total_pnl_percent * 100 for t in full_t if t.total_pnl_percent < 0]
        avg_loss = np.mean(loss_pcts) if loss_pcts else 0

        # Per-pair
        pair_pnl = {}
        for t in full_t:
            if t.pair not in pair_pnl:
                pair_pnl[t.pair] = 0
            pair_pnl[t.pair] += t.total_pnl_percent * 100
        pos_pairs = sum(1 for v in pair_pnl.values() if v > 0)
        neg_pairs = sum(1 for v in pair_pnl.values() if v <= 0)

        results.append({
            'sl_move': sl_move, 'label': label,
            'is': is_m, 'oos': oos_m, 'full': full_m,
            'wins': wins, 'losses': losses, 'be_exits': be_exits,
            'adjusted': adjusted, 'avg_loss': avg_loss,
            'pos_pairs': pos_pairs, 'neg_pairs': neg_pairs,
            'full_cap': full_cap,
        })

    # Print results
    print('\n\n')
    print('=' * 175)
    print('  ERGEBNISSE: SL-LEVEL NACH 0.10 ATR TRIGGER')
    print('  Trigger: Preis bewegt sich 0.10 ATR in Gewinnrichtung -> SL wird verschoben zu...')
    print('  SL=1.5 ATR | TP=2.0 ATR | 28 Paare')
    print('=' * 175)

    print(f"\n  {'SL-Level nach Trigger':<28s} | {'CAGR IS':>9} {'CAGR OOS':>10} {'CAGR Ges':>10} | {'DD IS':>7} {'DD OOS':>8} {'DD Ges':>8} | {'PF':>6} {'WR':>6} {'Trades':>7} | {'W':>5} {'L':>5} {'BE':>6} | {'CAGR/DD':>8} {'AvgLoss':>8} {'+P':>4} {'-P':>4}")
    print(f"  {'-'*28} | {'-'*9} {'-'*10} {'-'*10} | {'-'*7} {'-'*8} {'-'*8} | {'-'*6} {'-'*6} {'-'*7} | {'-'*5} {'-'*5} {'-'*6} | {'-'*8} {'-'*8} {'-'*4} {'-'*4}")

    for r in results:
        oos_ratio = r['oos']['cagr'] / abs(r['oos']['max_drawdown']) if r['oos']['max_drawdown'] != 0 else 0
        marker = ' <- AKT' if r['sl_move'] == 0.00 else ''
        print(f"  {r['label']:<28s} | "
              f"{r['is']['cagr']:>+8.1f}% {r['oos']['cagr']:>+9.1f}% {r['full']['cagr']:>+9.1f}% | "
              f"{r['is']['max_drawdown']:>6.1f}% {r['oos']['max_drawdown']:>7.1f}% {r['full']['max_drawdown']:>7.1f}% | "
              f"{r['full']['profit_factor']:>6.2f} {r['full']['win_rate']:>5.1f}% {r['full']['total_trades']:>7d} | "
              f"{r['wins']:>5d} {r['losses']:>5d} {r['be_exits']:>6d} | "
              f"{oos_ratio:>8.2f} {r['avg_loss']:>+7.2f}% {r['pos_pairs']:>4d} {r['neg_pairs']:>4d}{marker}")

    # Ranking
    print('\n\n  Ranking nach OOS CAGR/DD:')
    ranked = sorted(results, key=lambda r: r['oos']['cagr'] / abs(r['oos']['max_drawdown']) if r['oos']['max_drawdown'] != 0 else 0, reverse=True)
    for i, r in enumerate(ranked[:5]):
        oos_ratio = r['oos']['cagr'] / abs(r['oos']['max_drawdown']) if r['oos']['max_drawdown'] != 0 else 0
        print(f"    {i+1}. {r['label']:<28s}  OOS: CAGR={r['oos']['cagr']:>+7.1f}%  DD={r['oos']['max_drawdown']:>6.1f}%  CAGR/DD={oos_ratio:.2f}  PF={r['oos']['profit_factor']:.2f}")

    print('\n  Ranking nach OOS CAGR:')
    ranked = sorted(results, key=lambda r: r['oos']['cagr'], reverse=True)
    for i, r in enumerate(ranked[:5]):
        oos_ratio = r['oos']['cagr'] / abs(r['oos']['max_drawdown']) if r['oos']['max_drawdown'] != 0 else 0
        print(f"    {i+1}. {r['label']:<28s}  OOS: CAGR={r['oos']['cagr']:>+7.1f}%  DD={r['oos']['max_drawdown']:>6.1f}%  CAGR/DD={oos_ratio:.2f}  PF={r['oos']['profit_factor']:.2f}")

    # Key insight
    print('\n\n  ANALYSE:')
    print('  ' + '-' * 80)
    be_r = [r for r in results if r['sl_move'] == 0.00][0]
    print(f'  Aktuell (BE @ 0.00):   Wins={be_r["wins"]}, Losses={be_r["losses"]}, BE-Exits={be_r["be_exits"]}')
    print(f'  -> {be_r["be_exits"]} Trades werden bei BE rausgestoppt (weder Win noch Loss)')
    print(f'  -> Frage: Wie viele dieser BE-Exits haetten TP erreicht mit lockererem SL?')

    # Compare: how many more wins vs losses with looser SL
    for r in results:
        if r['sl_move'] in [-0.10, -0.25, -0.50]:
            delta_w = r['wins'] - be_r['wins']
            delta_l = r['losses'] - be_r['losses']
            delta_be = r['be_exits'] - be_r['be_exits']
            print(f'  {r["label"]:<28s}: dW={delta_w:>+4d}  dL={delta_l:>+4d}  dBE={delta_be:>+5d}  -> {"MEHR Wins" if delta_w > 0 else "WENIGER Wins"}, {"MEHR Losses" if delta_l > 0 else "WENIGER Losses"}')

    print()
