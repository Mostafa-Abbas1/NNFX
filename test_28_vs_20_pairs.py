"""
Vergleich: 20 Paare (Top 20) vs 28 Paare (Alle Forex)
Gleiche Strategie, gleiche Parameter, nur unterschiedliche Paar-Auswahl.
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
FULL_START = '2010-01-01'
FULL_END = '2025-12-31'

TOP_20 = sorted([
    "GBPJPY", "AUDNZD", "USDCHF", "EURAUD", "NZDCAD", "NZDJPY", "AUDJPY",
    "AUDUSD", "GBPCAD", "NZDUSD", "CADJPY", "AUDCAD", "USDCAD", "EURNZD",
    "EURCAD", "GBPNZD", "EURGBP", "CADCHF", "GBPCHF", "EURUSD",
])

ALL_28 = sorted([
    "EURUSD", "GBPUSD", "AUDUSD", "NZDUSD", "USDCAD", "USDCHF", "USDJPY",
    "EURGBP", "EURAUD", "EURNZD", "EURCAD", "EURCHF", "EURJPY",
    "GBPAUD", "GBPNZD", "GBPCAD", "GBPCHF", "GBPJPY",
    "AUDNZD", "AUDCAD", "AUDCHF", "AUDJPY",
    "NZDCAD", "NZDCHF", "NZDJPY",
    "CADCHF", "CADJPY", "CHFJPY",
])

SL_ATR = 1.5
TP_ATR = 2.0
BE_ATR = 0.10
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


def compute_all_metrics(trades, eq_data, label, trade_start, trade_end):
    """Compute comprehensive metrics for a set of trades."""
    if not trades:
        return {}

    eq_df = pd.DataFrame(eq_data)
    eq_df['date'] = pd.to_datetime(eq_df['date'])

    # Overall
    final_cap = eq_df['equity'].iloc[-1] if not eq_df.empty else config.INITIAL_CAPITAL
    years = (pd.Timestamp(trade_end) - pd.Timestamp(trade_start)).days / 365.25
    cagr = ((final_cap / config.INITIAL_CAPITAL) ** (1 / years) - 1) * 100 if years > 0 else 0

    # Max DD
    eq_vals = eq_df['equity'].values
    peak = np.maximum.accumulate(eq_vals)
    dd = (eq_vals - peak) / peak * 100
    max_dd = dd.min()

    # Trade stats
    total = len(trades)
    wins = sum(1 for t in trades if t.total_pnl_percent > 0)
    losses_sl = sum(1 for t in trades if t.total_pnl_percent < 0)
    be_exits = sum(1 for t in trades if t.total_pnl_percent == 0)

    wr = wins / total * 100 if total > 0 else 0

    gross_win = sum(t.total_pnl_percent for t in trades if t.total_pnl_percent > 0)
    gross_loss = abs(sum(t.total_pnl_percent for t in trades if t.total_pnl_percent < 0))
    pf = gross_win / gross_loss if gross_loss > 0 else 99.0

    avg_win = (gross_win / wins * 100) if wins > 0 else 0
    avg_loss = (gross_loss / losses_sl * 100) if losses_sl > 0 else 0

    # Holding days
    hold_days = []
    for t in trades:
        if t.exit_date and t.entry_date:
            hd = (t.exit_date - t.entry_date).days
            hold_days.append(max(1, hd))
    avg_hold = np.mean(hold_days) if hold_days else 0
    med_hold = np.median(hold_days) if hold_days else 0

    # Trades per year
    trades_per_year = total / years if years > 0 else 0

    # Yearly returns
    eq_df['year'] = eq_df['date'].dt.year
    yearly_returns = {}
    for y in sorted(eq_df['year'].unique()):
        y_eq = eq_df[eq_df['year'] == y]
        if len(y_eq) >= 2:
            yr = (y_eq['equity'].iloc[-1] / y_eq['equity'].iloc[0] - 1) * 100
            yearly_returns[y] = yr

    positive_years = sum(1 for r in yearly_returns.values() if r > 0)
    negative_years = sum(1 for r in yearly_returns.values() if r <= 0)

    # Per-pair stats
    pair_pnl = {}
    for t in trades:
        if t.pair not in pair_pnl:
            pair_pnl[t.pair] = {'trades': 0, 'wins': 0, 'pnl': 0.0}
        pair_pnl[t.pair]['trades'] += 1
        if t.total_pnl_percent > 0:
            pair_pnl[t.pair]['wins'] += 1
        pair_pnl[t.pair]['pnl'] += t.total_pnl_percent * 100

    positive_pairs = sum(1 for p in pair_pnl.values() if p['pnl'] > 0)
    negative_pairs = sum(1 for p in pair_pnl.values() if p['pnl'] <= 0)

    # CAGR/DD ratio
    cagr_dd = cagr / abs(max_dd) if max_dd != 0 else 99.0

    # Expectancy
    expectancy = (gross_win - gross_loss) / total * 100 if total > 0 else 0

    return {
        'label': label,
        'final_cap': final_cap,
        'cagr': cagr,
        'max_dd': max_dd,
        'cagr_dd': cagr_dd,
        'total_trades': total,
        'wins': wins,
        'losses_sl': losses_sl,
        'be_exits': be_exits,
        'wr': wr,
        'pf': pf,
        'avg_win': avg_win,
        'avg_loss': avg_loss,
        'avg_hold': avg_hold,
        'med_hold': med_hold,
        'trades_per_year': trades_per_year,
        'positive_years': positive_years,
        'negative_years': negative_years,
        'positive_pairs': positive_pairs,
        'negative_pairs': negative_pairs,
        'total_pairs': len(pair_pnl),
        'pair_pnl': pair_pnl,
        'yearly_returns': yearly_returns,
        'expectancy': expectancy,
    }


def run_for_pairs(pair_list, label):
    """Run full backtest for a list of pairs, return IS/OOS/Full metrics."""
    print(f"\n  Loading data for {label} ({len(pair_list)} Paare)...")
    all_data = load_all_pairs('data')

    baseline = BASELINES['alma'](period=70)
    c1 = CONFIRMATIONS['cci'](period=20)
    c2 = CONFIRMATIONS['stochastic'](k_period=14, d_period=3, smooth=5)
    volume = VOLUME_INDICATORS['wae']()

    prepared = {}
    date_idx_maps = {}
    for pair in pair_list:
        if pair not in all_data:
            print(f"    WARNING: {pair} nicht in Daten gefunden, uebersprungen")
            continue
        df = all_data[pair].copy()
        df['atr'] = calculate_atr(df, config.ATR_PERIOD)
        df = baseline.calculate(df)
        df = c1.calculate(df)
        df = c2.calculate(df)
        df = volume.calculate(df)
        prepared[pair] = df
        date_idx_maps[pair] = {d: i for i, d in enumerate(df.index)}

    # Build date index
    all_dates = sorted(set().union(*[set(df.index.tolist()) for df in prepared.values()]))

    print(f"    {len(prepared)} Paare geladen, {len(all_dates)} Handelstage")

    # Full period
    print(f"    Backtesting Full (2010-2025)...")
    trades_full, eq_full, cap_full = backtest(
        prepared, all_dates, date_idx_maps, baseline, c1, volume, c2, FULL_START, FULL_END)

    # IS period
    print(f"    Backtesting IS (2010-2018)...")
    trades_is, eq_is, cap_is = backtest(
        prepared, all_dates, date_idx_maps, baseline, c1, volume, c2, IS_START, IS_END)

    # OOS period
    print(f"    Backtesting OOS (2019-2025)...")
    trades_oos, eq_oos, cap_oos = backtest(
        prepared, all_dates, date_idx_maps, baseline, c1, volume, c2, OOS_START, OOS_END)

    m_full = compute_all_metrics(trades_full, eq_full, f"{label} GESAMT", FULL_START, FULL_END)
    m_is = compute_all_metrics(trades_is, eq_is, f"{label} IS", IS_START, IS_END)
    m_oos = compute_all_metrics(trades_oos, eq_oos, f"{label} OOS", OOS_START, OOS_END)

    return m_full, m_is, m_oos


def print_comparison(m20, m28, phase_label):
    """Print side-by-side comparison of two metric sets."""
    a, b = m20, m28

    def delta(va, vb, fmt='f', higher_better=True):
        d = vb - va
        sign = '+' if d > 0 else ''
        if fmt == 'f':
            return f"{sign}{d:.1f}"
        elif fmt == 'd':
            return f"{sign}{d:d}"
        return f"{sign}{d}"

    print(f"\n  {'Metrik':<25s}  {'20 Paare':>14s}  {'28 Paare':>14s}  {'Differenz':>12s}")
    print(f"  {'-'*25}  {'-'*14}  {'-'*14}  {'-'*12}")
    print(f"  {'CAGR':<25s}  {a['cagr']:>+13.1f}%  {b['cagr']:>+13.1f}%  {delta(a['cagr'], b['cagr']):>11s}%")
    print(f"  {'Max Drawdown':<25s}  {a['max_dd']:>13.1f}%  {b['max_dd']:>13.1f}%  {delta(a['max_dd'], b['max_dd']):>11s}%")
    print(f"  {'CAGR/DD Ratio':<25s}  {a['cagr_dd']:>14.2f}  {b['cagr_dd']:>14.2f}  {delta(a['cagr_dd'], b['cagr_dd']):>12s}")
    print(f"  {'Profit Factor':<25s}  {a['pf']:>14.2f}  {b['pf']:>14.2f}  {delta(a['pf'], b['pf']):>12s}")
    print(f"  {'Win Rate':<25s}  {a['wr']:>13.1f}%  {b['wr']:>13.1f}%  {delta(a['wr'], b['wr']):>11s}%")
    print(f"  {'Trades':<25s}  {a['total_trades']:>14d}  {b['total_trades']:>14d}  {delta(a['total_trades'], b['total_trades'], 'd'):>12s}")
    print(f"  {'TP Wins':<25s}  {a['wins']:>14d}  {b['wins']:>14d}  {delta(a['wins'], b['wins'], 'd'):>12s}")
    print(f"  {'SL Losses':<25s}  {a['losses_sl']:>14d}  {b['losses_sl']:>14d}  {delta(a['losses_sl'], b['losses_sl'], 'd'):>12s}")
    print(f"  {'BE Exits':<25s}  {a['be_exits']:>14d}  {b['be_exits']:>14d}  {delta(a['be_exits'], b['be_exits'], 'd'):>12s}")
    print(f"  {'Avg Win':<25s}  {a['avg_win']:>+13.2f}%  {b['avg_win']:>+13.2f}%  {delta(a['avg_win'], b['avg_win']):>11s}%")
    print(f"  {'Avg Loss':<25s}  {a['avg_loss']:>13.2f}%  {b['avg_loss']:>13.2f}%  {delta(a['avg_loss'], b['avg_loss']):>11s}%")
    print(f"  {'Expectancy/Trade':<25s}  {a['expectancy']:>+13.3f}%  {b['expectancy']:>+13.3f}%  {delta(a['expectancy'], b['expectancy']):>11s}%")
    print(f"  {'Avg Haltezeit':<25s}  {a['avg_hold']:>12.1f}d  {b['avg_hold']:>12.1f}d  {delta(a['avg_hold'], b['avg_hold']):>11s}d")
    print(f"  {'Median Haltezeit':<25s}  {a['med_hold']:>12.0f}d  {b['med_hold']:>12.0f}d  {delta(a['med_hold'], b['med_hold']):>11s}d")
    print(f"  {'Trades/Jahr':<25s}  {a['trades_per_year']:>14.0f}  {b['trades_per_year']:>14.0f}  {delta(a['trades_per_year'], b['trades_per_year']):>12s}")
    print(f"  {'Positive Jahre':<25s}  {a['positive_years']:>14d}  {b['positive_years']:>14d}  {delta(a['positive_years'], b['positive_years'], 'd'):>12s}")
    print(f"  {'Negative Jahre':<25s}  {a['negative_years']:>14d}  {b['negative_years']:>14d}  {delta(a['negative_years'], b['negative_years'], 'd'):>12s}")
    print(f"  {'Positive Paare':<25s}  {a['positive_pairs']:>14d}  {b['positive_pairs']:>14d}  {delta(a['positive_pairs'], b['positive_pairs'], 'd'):>12s}")
    print(f"  {'Negative Paare':<25s}  {a['negative_pairs']:>14d}  {b['negative_pairs']:>14d}  {delta(a['negative_pairs'], b['negative_pairs'], 'd'):>12s}")
    print(f"  {'Endkapital':<25s}  {a['final_cap']:>13,.0f}$  {b['final_cap']:>13,.0f}$")


def print_pair_details(m20, m28, phase):
    """Print per-pair PnL comparison."""
    all_pairs = sorted(set(list(m20['pair_pnl'].keys()) + list(m28['pair_pnl'].keys())))

    print(f"\n  {'Pair':<8s}  |  {'--- 20 Paare ---':^24s}  |  {'--- 28 Paare ---':^24s}  | {'Nur 28':>6s}")
    print(f"  {'':>8s}  |  {'Tr':>5s}  {'W':>4s}  {'WR':>6s}  {'PnL':>7s}  |  {'Tr':>5s}  {'W':>4s}  {'WR':>6s}  {'PnL':>7s}  |")
    print(f"  {'-'*8}  |  {'-'*5}  {'-'*4}  {'-'*6}  {'-'*7}  |  {'-'*5}  {'-'*4}  {'-'*6}  {'-'*7}  |  {'-'*6}")

    for pair in all_pairs:
        in_20 = pair in m20['pair_pnl']
        in_28 = pair in m28['pair_pnl']
        extra = '  *' if not in_20 else ''

        if in_20:
            p20 = m20['pair_pnl'][pair]
            wr20 = p20['wins'] / p20['trades'] * 100 if p20['trades'] > 0 else 0
            s20 = f"  {p20['trades']:>5d}  {p20['wins']:>4d}  {wr20:>5.1f}%  {p20['pnl']:>+6.1f}%"
        else:
            s20 = f"  {'--':>5s}  {'--':>4s}  {'--':>6s}  {'--':>7s}"

        if in_28:
            p28 = m28['pair_pnl'][pair]
            wr28 = p28['wins'] / p28['trades'] * 100 if p28['trades'] > 0 else 0
            s28 = f"  {p28['trades']:>5d}  {p28['wins']:>4d}  {wr28:>5.1f}%  {p28['pnl']:>+6.1f}%"
        else:
            s28 = f"  {'--':>5s}  {'--':>4s}  {'--':>6s}  {'--':>7s}"

        print(f"  {pair:<8s}  |{s20}  |{s28}  |{extra}")


def print_yearly_comparison(m20, m28):
    """Print year-by-year return comparison."""
    all_years = sorted(set(list(m20['yearly_returns'].keys()) + list(m28['yearly_returns'].keys())))

    print(f"\n  {'Jahr':>6s}  |  {'20 Paare':>10s}  |  {'28 Paare':>10s}  |  {'Diff':>8s}  | Phase")
    print(f"  {'-'*6}  |  {'-'*10}  |  {'-'*10}  |  {'-'*8}  | {'-'*5}")

    for y in all_years:
        r20 = m20['yearly_returns'].get(y, 0)
        r28 = m28['yearly_returns'].get(y, 0)
        diff = r28 - r20
        phase = 'IS' if y <= 2018 else 'OOS'
        print(f"  {y:>6d}  |  {r20:>+9.1f}%  |  {r28:>+9.1f}%  |  {diff:>+7.1f}%  | {phase}")


if __name__ == '__main__':
    print('=' * 100)
    print('  VERGLEICH: 20 PAARE (Top 20) vs 28 PAARE (Alle Forex)')
    print('  Strategie: ALMA(70) + CCI(20) + Stoch(14,3,5) + WAE | BE@0.10ATR')
    print('=' * 100)

    # Run both
    full_20, is_20, oos_20 = run_for_pairs(TOP_20, '20 Paare')
    full_28, is_28, oos_28 = run_for_pairs(ALL_28, '28 Paare')

    # === GESAMT ===
    print('\n')
    print('=' * 100)
    print('  GESAMT (2010-2025)')
    print('=' * 100)
    print_comparison(full_20, full_28, 'GESAMT')
    print_pair_details(full_20, full_28, 'GESAMT')
    print_yearly_comparison(full_20, full_28)

    # === IS ===
    print('\n')
    print('=' * 100)
    print('  IN-SAMPLE (2010-2018)')
    print('=' * 100)
    print_comparison(is_20, is_28, 'IS')

    # === OOS ===
    print('\n')
    print('=' * 100)
    print('  OUT-OF-SAMPLE (2019-2025)')
    print('=' * 100)
    print_comparison(oos_20, oos_28, 'OOS')

    # === FAZIT ===
    print('\n')
    print('=' * 100)
    print('  FAZIT')
    print('=' * 100)

    # Extra 8 pairs performance
    extra_pairs = sorted(set(ALL_28) - set(TOP_20))
    print(f"\n  Die 8 zusaetzlichen Paare: {', '.join(extra_pairs)}")
    print()

    if full_28['pair_pnl']:
        print(f"  Performance der 8 Extra-Paare (Gesamt 2010-2025):")
        total_extra_pnl = 0
        for pair in extra_pairs:
            if pair in full_28['pair_pnl']:
                p = full_28['pair_pnl'][pair]
                wr = p['wins'] / p['trades'] * 100 if p['trades'] > 0 else 0
                status = 'POSITIV' if p['pnl'] > 0 else 'NEGATIV'
                total_extra_pnl += p['pnl']
                print(f"    {pair:<8s}: {p['trades']:>4d} Trades, WR {wr:>5.1f}%, PnL {p['pnl']:>+7.1f}%  -> {status}")
        print(f"    {'SUMME':<8s}: PnL {total_extra_pnl:>+7.1f}%")

    print()
    oos_cagr_20 = oos_20['cagr']
    oos_cagr_28 = oos_28['cagr']
    oos_dd_20 = oos_20['max_dd']
    oos_dd_28 = oos_28['max_dd']

    if oos_cagr_28 > oos_cagr_20 and oos_dd_28 >= oos_dd_20:
        print('  EMPFEHLUNG: 28 Paare -> Hoehere Returns bei gleichem oder besserem Drawdown')
    elif oos_cagr_28 > oos_cagr_20:
        print(f'  28 Paare haben hoeheren OOS CAGR ({oos_cagr_28:+.1f}% vs {oos_cagr_20:+.1f}%)')
        print(f'  aber auch tieferen Drawdown ({oos_dd_28:.1f}% vs {oos_dd_20:.1f}%)')
    elif oos_cagr_20 > oos_cagr_28:
        print(f'  20 Paare bleiben besser: OOS CAGR {oos_cagr_20:+.1f}% vs {oos_cagr_28:+.1f}%')
        print(f'  Die 8 eliminierten Paare ziehen die Gesamtperformance nach unten')
    else:
        print('  Kein signifikanter Unterschied zwischen 20 und 28 Paaren')

    print()
