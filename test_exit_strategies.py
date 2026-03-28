"""
Exit-Strategien Grid Test
==========================
Basis: SL=1.25 ATR, TP=2.0 ATR, OHNE BE
Testet verschiedene Exit-Mechanismen um schlechte Trades frueh zu cutten.

1. Time Stop: Schliesse nach X Tagen wenn nicht im Gewinn
2. ATR Trailing ab Entry: Enger Trailing sofort nach Entry
3. Indikator Exit: ALMA Cross zurueck / CCI Flip / Stoch Cross
4. Break-Even Time Stop: Nach X Tagen muss Trade >= 0 sein
5. Adverse Excursion: Wenn Trade X ATR gegen dich laeuft -> raus
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np
from datetime import datetime

from data.loader import load_all_pairs
from indicators.base import Signal, calculate_atr
from indicators.baselines import BASELINES
from indicators.confirmations import CONFIRMATIONS
from indicators.volume import VOLUME_INDICATORS
from current_strategy_summary import Trade, TradeState, _close_trade, _close_remaining
from test_rsi_confirmation import calc_metrics
from test_baseline_fair_comparison import load_1h_with_hours, ALL_PAIRS, ACTIVE_PAIRS
import config

SL_ATR = 1.25
TP_ATR = 2.0
RISK = 0.02
MAX_DIST = 3.0
PENDING_WINDOW = 7


def backtest_with_exit(prepared, date_idx_maps, all_dates_global, h1_all, exit_config):
    """Backtest mit konfigurierbarer Exit-Strategie."""
    capital = config.INITIAL_CAPITAL
    ts = pd.Timestamp('2010-01-01')
    te = pd.Timestamp('2025-12-31')
    trades = []
    eq = []
    open_t = {}
    pending = {}
    # Track entry bar index and days open per trade
    trade_meta = {}  # pair -> {entry_idx, days_open, entry_bar_date}

    volume_ind = VOLUME_INDICATORS['wae']()

    exit_type = exit_config.get('type', 'none')

    for date in all_dates_global:
        if date < ts or date > te:
            continue

        # ============================================================
        # MANAGE OPEN TRADES
        # ============================================================
        for pair in list(open_t.keys()):
            dim = date_idx_maps.get(pair, {})
            if date not in dim:
                continue
            idx = dim[date]
            df = prepared[pair]
            trade = open_t[pair]
            close_price = df['close'].iat[idx]
            high = df['high'].iat[idx]
            low = df['low'].iat[idx]
            cur_atr = df['atr'].iat[idx]
            if cur_atr != cur_atr:
                cur_atr = trade.atr_at_entry

            meta = trade_meta.get(pair, {})
            meta['days_open'] = meta.get('days_open', 0) + 1

            if trade.state == TradeState.OPEN:
                # --- Check exit signals BEFORE SL/TP ---
                should_exit = False
                exit_reason = 'exit_signal'

                if exit_type == 'time_stop':
                    days_limit = exit_config['days']
                    if meta['days_open'] >= days_limit:
                        # Check if trade is profitable
                        if trade.direction == Signal.LONG:
                            should_exit = close_price <= trade.entry_price
                        else:
                            should_exit = close_price >= trade.entry_price
                        if should_exit:
                            exit_reason = f'time_stop_{days_limit}d'

                elif exit_type == 'be_time_stop':
                    days_limit = exit_config['days']
                    if meta['days_open'] >= days_limit:
                        # Must be at least breakeven
                        if trade.direction == Signal.LONG:
                            should_exit = close_price < trade.entry_price
                        else:
                            should_exit = close_price > trade.entry_price
                        if should_exit:
                            exit_reason = f'be_time_{days_limit}d'

                elif exit_type == 'adverse_excursion':
                    ae_atr = exit_config['atr']
                    ae_dist = cur_atr * ae_atr
                    if trade.direction == Signal.LONG:
                        should_exit = close_price < trade.entry_price - ae_dist
                    else:
                        should_exit = close_price > trade.entry_price + ae_dist
                    if should_exit:
                        exit_reason = f'adverse_{ae_atr}atr'

                elif exit_type == 'atr_trailing':
                    trail_atr = exit_config['atr']
                    if trade.direction == Signal.LONG:
                        new_trail = close_price - cur_atr * trail_atr
                        if not hasattr(trade, 'tight_trail') or trade.tight_trail is None:
                            trade.tight_trail = trade.entry_price - cur_atr * trail_atr
                        if new_trail > trade.tight_trail:
                            trade.tight_trail = new_trail
                        if low <= trade.tight_trail:
                            should_exit = True
                            exit_reason = f'trail_{trail_atr}atr'
                    else:
                        new_trail = close_price + cur_atr * trail_atr
                        if not hasattr(trade, 'tight_trail') or trade.tight_trail is None:
                            trade.tight_trail = trade.entry_price + cur_atr * trail_atr
                        if new_trail < trade.tight_trail:
                            trade.tight_trail = new_trail
                        if high >= trade.tight_trail:
                            should_exit = True
                            exit_reason = f'trail_{trail_atr}atr'

                elif exit_type == 'alma_cross':
                    bl = df['alma_70']
                    if idx >= 1:
                        bl_now = bl.iat[idx]
                        bl_prev = bl.iat[idx - 1]
                        c_now = df['close'].iat[idx]
                        c_prev = df['close'].iat[idx - 1]
                        if not pd.isna(bl_now) and not pd.isna(bl_prev):
                            if trade.direction == Signal.LONG:
                                if c_prev >= bl_prev and c_now < bl_now:
                                    should_exit = True
                                    exit_reason = 'alma_cross_back'
                            else:
                                if c_prev <= bl_prev and c_now > bl_now:
                                    should_exit = True
                                    exit_reason = 'alma_cross_back'

                elif exit_type == 'cci_flip':
                    cci_val = df['cci'].iat[idx]
                    if not pd.isna(cci_val):
                        if trade.direction == Signal.LONG and cci_val < 0:
                            should_exit = True
                            exit_reason = 'cci_flip'
                        elif trade.direction == Signal.SHORT and cci_val > 0:
                            should_exit = True
                            exit_reason = 'cci_flip'

                elif exit_type == 'stoch_cross':
                    sk = df['stoch_k'].iat[idx]
                    sd = df['stoch_d'].iat[idx]
                    if not pd.isna(sk) and not pd.isna(sd):
                        if trade.direction == Signal.LONG and sk < sd:
                            should_exit = True
                            exit_reason = 'stoch_cross'
                        elif trade.direction == Signal.SHORT and sk > sd:
                            should_exit = True
                            exit_reason = 'stoch_cross'

                elif exit_type == 'cci_stoch_combo':
                    # Exit wenn BEIDE gegen den Trade sind
                    cci_val = df['cci'].iat[idx]
                    sk = df['stoch_k'].iat[idx]
                    sd = df['stoch_d'].iat[idx]
                    if not pd.isna(cci_val) and not pd.isna(sk) and not pd.isna(sd):
                        if trade.direction == Signal.LONG and cci_val < 0 and sk < sd:
                            should_exit = True
                            exit_reason = 'cci_stoch_exit'
                        elif trade.direction == Signal.SHORT and cci_val > 0 and sk > sd:
                            should_exit = True
                            exit_reason = 'cci_stoch_exit'

                # Execute exit
                if should_exit:
                    _close_trade(trade, date, close_price, exit_reason, RISK)
                    capital += capital * trade.total_pnl_percent
                    trades.append(trade)
                    del open_t[pair]
                    if pair in trade_meta:
                        del trade_meta[pair]
                    continue

                # --- Normal SL/TP check ---
                if trade.direction == Signal.LONG:
                    if low <= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, 'stop_loss', RISK)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        if pair in trade_meta:
                            del trade_meta[pair]
                        continue
                    tp = trade.entry_price + trade.atr_at_entry * TP_ATR
                    if high >= tp:
                        sl_d = abs(trade.entry_price - trade.initial_sl)
                        r = (tp - trade.entry_price) / sl_d if sl_d > 0 else 0
                        trade.partial_pnl_percent = RISK * r * 1.0
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL
                        trade.tp_date = date
                        trade.tp_price = tp
                else:
                    if high >= trade.current_sl:
                        _close_trade(trade, date, trade.current_sl, 'stop_loss', RISK)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        if pair in trade_meta:
                            del trade_meta[pair]
                        continue
                    tp = trade.entry_price - trade.atr_at_entry * TP_ATR
                    if low <= tp:
                        sl_d = abs(trade.entry_price - trade.initial_sl)
                        r = (trade.entry_price - tp) / sl_d if sl_d > 0 else 0
                        trade.partial_pnl_percent = RISK * r * 1.0
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL
                        trade.tp_date = date
                        trade.tp_price = tp

            elif trade.state == TradeState.PARTIAL:
                # Virtual trailing after TP (100% closed, just blocking pair)
                if trade.direction == Signal.LONG:
                    if low <= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, 'trailing_stop', RISK, 1.0)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        if pair in trade_meta:
                            del trade_meta[pair]
                        continue
                    ns = close_price - cur_atr * 2.0
                    if ns > trade.current_sl:
                        trade.current_sl = ns
                else:
                    if high >= trade.current_sl:
                        _close_remaining(trade, date, trade.current_sl, 'trailing_stop', RISK, 1.0)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade)
                        del open_t[pair]
                        if pair in trade_meta:
                            del trade_meta[pair]
                        continue
                    ns = close_price + cur_atr * 2.0
                    if ns < trade.current_sl:
                        trade.current_sl = ns

            trade_meta[pair] = meta

        # ============================================================
        # NEW ENTRIES
        # ============================================================
        for pair in ACTIVE_PAIRS:
            if pair not in prepared:
                continue
            if pair in open_t:
                continue
            dim = date_idx_maps.get(pair, {})
            if date not in dim:
                continue
            idx = dim[date]
            if idx < 70:
                continue
            df = prepared[pair]
            if date.dayofweek == 4:
                continue

            bl = df['alma_70']
            bs_now = df['close'].iat[idx]
            bs_prev = df['close'].iat[idx - 1]
            bl_now = bl.iat[idx]
            bl_prev = bl.iat[idx - 1]
            if pd.isna(bl_now) or pd.isna(bl_prev):
                continue
            bs = Signal.NEUTRAL
            if bs_prev <= bl_prev and bs_now > bl_now:
                bs = Signal.LONG
            elif bs_prev >= bl_prev and bs_now < bl_now:
                bs = Signal.SHORT

            if bs != Signal.NEUTRAL:
                pending[pair] = (bs, PENDING_WINDOW)
            if pair not in pending:
                continue
            p_dir, p_days = pending[pair]
            if p_days <= 0:
                del pending[pair]
                continue
            cp = df['close'].iat[idx]
            bv = bl.iat[idx]
            if bv != bv:
                continue
            if p_dir == Signal.LONG and cp <= bv:
                del pending[pair]
                continue
            if p_dir == Signal.SHORT and cp >= bv:
                del pending[pair]
                continue

            cci_val = df['cci'].iat[idx]
            if pd.isna(cci_val):
                pending[pair] = (p_dir, p_days - 1)
                continue
            c1_sig = Signal.LONG if cci_val > 0 else (Signal.SHORT if cci_val < 0 else Signal.NEUTRAL)
            if c1_sig != p_dir:
                pending[pair] = (p_dir, p_days - 1)
                continue

            stoch_k = df['stoch_k'].iat[idx]
            stoch_d = df['stoch_d'].iat[idx]
            if pd.isna(stoch_k) or pd.isna(stoch_d):
                pending[pair] = (p_dir, p_days - 1)
                continue
            if p_dir == Signal.LONG and not (stoch_k > stoch_d):
                pending[pair] = (p_dir, p_days - 1)
                continue
            if p_dir == Signal.SHORT and not (stoch_k < stoch_d):
                pending[pair] = (p_dir, p_days - 1)
                continue

            if not volume_ind.has_volume(df, idx):
                pending[pair] = (p_dir, p_days - 1)
                continue

            atr = df['atr'].iat[idx]
            if atr != atr or atr <= 0:
                continue

            if MAX_DIST > 0 and abs(cp - bv) / atr > MAX_DIST:
                pending[pair] = (p_dir, p_days - 1)
                continue

            sl = cp - atr * SL_ATR if p_dir == Signal.LONG else cp + atr * SL_ATR
            trade = Trade(pair=pair, entry_date=date, entry_price=cp,
                          direction=p_dir, initial_sl=sl, atr_at_entry=atr)
            trade.risk_used = RISK
            trade.tight_trail = None
            open_t[pair] = trade
            trade_meta[pair] = {'days_open': 0}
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
            _close_trade(trade, fd, fp, 'end_of_data', RISK)
        else:
            _close_remaining(trade, fd, fp, 'end_of_data', RISK, 1.0)
        capital += capital * trade.total_pnl_percent
        trades.append(trade)

    return trades, eq, capital


if __name__ == '__main__':
    t0 = datetime.now()
    print('Lade Daten...')
    all_data = load_all_pairs('data')

    baseline = BASELINES['alma'](period=70)
    c1 = CONFIRMATIONS['cci'](period=20)
    c2 = CONFIRMATIONS['stochastic'](k_period=14, d_period=3, smooth=5)
    volume_ind = VOLUME_INDICATORS['wae']()

    all_dates_global = sorted(set().union(*[
        set(all_data[p].index.tolist()) for p in ALL_PAIRS if p in all_data
    ]))

    print('Lade 1H Daten...')
    h1_all = load_1h_with_hours('data/1HCSV')
    print(f'{len(h1_all)} Paare mit 1H Daten geladen')

    print('Berechne Indikatoren...')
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
        df = volume_ind.calculate(df)
        prepared[pair] = df
        date_idx_maps[pair] = {d: i for i, d in enumerate(df.index)}

    # ============================================================
    # EXIT CONFIGS
    # ============================================================
    configs = [
        # Referenz
        ('Ohne Exit (Baseline)', {'type': 'none'}),

        # 1. Time Stop: schliesse wenn nach X Tagen nicht im Gewinn
        ('TimeStop 2d', {'type': 'time_stop', 'days': 2}),
        ('TimeStop 3d', {'type': 'time_stop', 'days': 3}),
        ('TimeStop 5d', {'type': 'time_stop', 'days': 5}),
        ('TimeStop 7d', {'type': 'time_stop', 'days': 7}),
        ('TimeStop 10d', {'type': 'time_stop', 'days': 10}),

        # 2. ATR Trailing ab Entry
        ('Trail 0.25 ATR', {'type': 'atr_trailing', 'atr': 0.25}),
        ('Trail 0.50 ATR', {'type': 'atr_trailing', 'atr': 0.50}),
        ('Trail 0.75 ATR', {'type': 'atr_trailing', 'atr': 0.75}),
        ('Trail 1.00 ATR', {'type': 'atr_trailing', 'atr': 1.00}),

        # 3. Indikator Exit
        ('ALMA Cross Back', {'type': 'alma_cross'}),
        ('CCI Flip', {'type': 'cci_flip'}),
        ('Stoch Cross', {'type': 'stoch_cross'}),
        ('CCI+Stoch Combo', {'type': 'cci_stoch_combo'}),

        # 4. Break-Even Time Stop
        ('BE-Time 2d', {'type': 'be_time_stop', 'days': 2}),
        ('BE-Time 3d', {'type': 'be_time_stop', 'days': 3}),
        ('BE-Time 5d', {'type': 'be_time_stop', 'days': 5}),
        ('BE-Time 7d', {'type': 'be_time_stop', 'days': 7}),
        ('BE-Time 10d', {'type': 'be_time_stop', 'days': 10}),

        # 5. Adverse Excursion
        ('Adverse 0.25 ATR', {'type': 'adverse_excursion', 'atr': 0.25}),
        ('Adverse 0.50 ATR', {'type': 'adverse_excursion', 'atr': 0.50}),
        ('Adverse 0.75 ATR', {'type': 'adverse_excursion', 'atr': 0.75}),
        ('Adverse 1.00 ATR', {'type': 'adverse_excursion', 'atr': 1.00}),
    ]

    total = len(configs)
    print(f'\n{"="*120}')
    print(f'  EXIT-STRATEGIEN GRID: SL={SL_ATR} ATR, TP={TP_ATR} ATR, OHNE BE ({total} Configs)')
    print(f'{"="*120}')

    results = []
    for i, (label, ecfg) in enumerate(configs):
        print(f'  [{i+1:>2d}/{total}] {label:.<30s}', end=' ', flush=True)
        t, e, cap = backtest_with_exit(prepared, date_idx_maps, all_dates_global, h1_all, ecfg)
        m = calc_metrics(t, e, cap)
        ratio = m['cagr'] / abs(m['max_drawdown']) if m['max_drawdown'] != 0 else 0
        results.append({
            'label': label, 'type': ecfg['type'],
            'cagr': m['cagr'], 'dd': m['max_drawdown'], 'pf': m['profit_factor'],
            'ratio': ratio, 'trades': m['total_trades'], 'wr': m['win_rate'],
        })
        print(f'CAGR={m["cagr"]:>+7.1f}% DD={m["max_drawdown"]:>7.1f}% PF={m["profit_factor"]:>5.2f} '
              f'C/D={ratio:>6.2f} Tr={m["total_trades"]:>5d} WR={m["win_rate"]:>5.1f}%')

    # ============================================================
    # RANKINGS
    # ============================================================
    for sort_key, sort_label in [('ratio', 'C/D'), ('cagr', 'CAGR'), ('pf', 'PF')]:
        results_sorted = sorted(results, key=lambda x: x[sort_key], reverse=True)
        print(f'\n{"="*120}')
        print(f'  RANKING nach {sort_label}')
        print(f'{"="*120}')
        print(f'  {"#":>3s} {"Config":<30s} {"CAGR":>8s} {"MaxDD":>8s} {"PF":>6s} '
              f'{"C/D":>7s} {"Trades":>7s} {"WR":>6s}')
        print(f'  {"---":>3s} {"-"*30} {"-"*8} {"-"*8} {"-"*6} {"-"*7} {"-"*7} {"-"*6}')
        for rank, r in enumerate(results_sorted, 1):
            marker = ' <-- BASE' if 'Baseline' in r['label'] else ''
            print(f'  {rank:>3d} {r["label"]:<30s} {r["cagr"]:>+7.1f}% {r["dd"]:>7.1f}% {r["pf"]:>5.2f} '
                  f'{r["ratio"]:>6.2f} {r["trades"]:>7d} {r["wr"]:>5.1f}%{marker}')

    elapsed = (datetime.now() - t0).total_seconds()
    print(f'\n  Gesamtzeit: {elapsed:.0f}s')
