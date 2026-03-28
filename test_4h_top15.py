"""
Test: 4H Strategie Top 15 Paare, ALMA(42), OHNE BE
====================================================
Top 15 nach Total PnL% aus dem 28-Paare Test:
NZDCHF, USDCHF, USDJPY, GBPJPY, AUDJPY, CADJPY, AUDUSD,
EURNZD, CHFJPY, NZDUSD, GBPNZD, GBPAUD, EURUSD, EURAUD, EURJPY
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np

from indicators.base import Signal, calculate_atr
from indicators.baselines import BASELINES
from indicators.confirmations import CONFIRMATIONS
from indicators.volume import VOLUME_INDICATORS
from current_strategy_summary import Trade, TradeState, _close_trade, _close_remaining
from test_rsi_confirmation import calc_metrics
import config

# Top 15 nach PnL aus 28-Paare Test
ALL_PAIRS = sorted([
    "NZDCHF", "USDCHF", "USDJPY", "GBPJPY", "AUDJPY",
    "CADJPY", "AUDUSD", "EURNZD", "CHFJPY", "NZDUSD",
    "GBPNZD", "GBPAUD", "EURUSD", "EURAUD", "EURJPY",
])

MAJORS = {"EURUSD", "GBPUSD", "AUDUSD", "NZDUSD", "USDCAD", "USDCHF", "USDJPY"}
JPY_PAIRS = {p for p in ALL_PAIRS if p.endswith("JPY")}

def get_spread(pair):
    pips = 0.5 if pair in MAJORS else 1.0
    pip_value = 0.01 if pair in JPY_PAIRS else 0.0001
    return pips * pip_value

SPREADS = {pair: get_spread(pair) for pair in ALL_PAIRS}

SL_ATR = 1.5
TP_ATR = 2.0
ALMA_PERIOD = 42
BASE_RISK = 0.01
MAX_DIST = 3.0
PENDING_DAYS = 7
DD_THRESHOLDS = [(-0.15, 0.75), (-0.25, 0.50), (-0.40, 0.25)]


def load_4h_data(folder='data/4HCSV'):
    data = {}
    p = Path(folder)
    for pair in ALL_PAIRS:
        candidates = [p / f'{pair}240.csv', p / f'{pair}240 (1).csv']
        found = None
        for c in candidates:
            if c.exists(): found = c; break
        if found is None:
            print(f'  {pair}: NICHT GEFUNDEN'); continue
        df = pd.read_csv(found, sep='\t', header=None,
                         names=['datetime', 'open', 'high', 'low', 'close', 'volume'])
        df['datetime'] = pd.to_datetime(df['datetime'])
        df = df.sort_values('datetime').drop_duplicates(subset='datetime')
        df.set_index('datetime', inplace=True)
        data[pair] = df
    return data


def backtest_4h(prepared, trade_start, trade_end):
    capital = config.INITIAL_CAPITAL
    peak_equity = capital
    ts = pd.Timestamp(trade_start)
    te = pd.Timestamp(trade_end)
    trades = []
    eq = []
    open_t = {}
    pending = {}
    last_eq_date = None

    # Track drawdown series
    dd_series = []

    def get_risk():
        dd = (capital - peak_equity) / peak_equity if peak_equity > 0 else 0
        risk = BASE_RISK
        for dd_level, risk_scale in DD_THRESHOLDS:
            if dd < dd_level:
                risk = BASE_RISK * risk_scale
                break
        return risk

    all_timestamps = sorted(set().union(*[set(df.index.tolist()) for df in prepared.values()]))
    idx_maps = {}
    for pair, df in prepared.items():
        idx_maps[pair] = {ts_val: i for i, ts_val in enumerate(df.index)}

    total_bars = len(all_timestamps)
    last_progress = -1

    for bar_num, timestamp in enumerate(all_timestamps):
        if timestamp < ts or timestamp > te:
            continue

        progress = bar_num * 10 // total_bars
        if progress > last_progress:
            last_progress = progress
            print(f'    {progress*10}%...', flush=True)

        day_of_week = timestamp.dayofweek
        current_date = timestamp.date()

        for pair in list(open_t.keys()):
            if pair not in idx_maps or timestamp not in idx_maps[pair]:
                continue
            idx = idx_maps[pair][timestamp]
            df = prepared[pair]
            trade = open_t[pair]
            high = df['high'].iat[idx]
            low = df['low'].iat[idx]

            if trade.state == TradeState.OPEN:
                if trade.direction == Signal.LONG:
                    if low <= trade.current_sl:
                        _close_trade(trade, timestamp, trade.current_sl, 'stop_loss', trade.risk_used)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade); del open_t[pair]; continue
                    tp = trade.entry_price + trade.atr_at_entry * TP_ATR
                    if high >= tp:
                        sl_d = abs(trade.entry_price - trade.initial_sl)
                        r = (tp - trade.entry_price) / sl_d if sl_d > 0 else 0
                        trade.partial_pnl_percent = trade.risk_used * r
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL
                        trade.tp_date = timestamp; trade.tp_price = tp
                        _close_remaining(trade, timestamp, tp, 'take_profit', trade.risk_used, 1.0)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade); del open_t[pair]; continue
                else:
                    if high >= trade.current_sl:
                        _close_trade(trade, timestamp, trade.current_sl, 'stop_loss', trade.risk_used)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade); del open_t[pair]; continue
                    tp = trade.entry_price - trade.atr_at_entry * TP_ATR
                    if low <= tp:
                        sl_d = abs(trade.entry_price - trade.initial_sl)
                        r = (trade.entry_price - tp) / sl_d if sl_d > 0 else 0
                        trade.partial_pnl_percent = trade.risk_used * r
                        trade.current_sl = trade.entry_price
                        trade.state = TradeState.PARTIAL
                        trade.tp_date = timestamp; trade.tp_price = tp
                        _close_remaining(trade, timestamp, tp, 'take_profit', trade.risk_used, 1.0)
                        capital += capital * trade.total_pnl_percent
                        trades.append(trade); del open_t[pair]; continue

        if capital > peak_equity:
            peak_equity = capital

        # Track DD
        dd_pct = (capital - peak_equity) / peak_equity * 100 if peak_equity > 0 else 0
        dd_series.append(dd_pct)

        if day_of_week == 4:
            if current_date != last_eq_date:
                eq.append({'date': timestamp, 'equity': capital}); last_eq_date = current_date
            continue

        for pair in prepared:
            if pair in open_t: continue
            if pair not in idx_maps or timestamp not in idx_maps[pair]: continue
            idx = idx_maps[pair][timestamp]
            df = prepared[pair]
            if idx < ALMA_PERIOD: continue

            bs = baseline.get_signal(df, idx)
            if bs != Signal.NEUTRAL:
                pending[pair] = (bs, timestamp)
            if pair not in pending: continue
            p_dir, signal_time = pending[pair]
            if (timestamp - signal_time).days > PENDING_DAYS:
                del pending[pair]; continue

            cp = df['close'].iat[idx]
            bv = baseline.get_baseline_value(df, idx)
            if bv != bv: continue
            if p_dir == Signal.LONG and cp <= bv: del pending[pair]; continue
            if p_dir == Signal.SHORT and cp >= bv: del pending[pair]; continue
            if c1.get_signal(df, idx) != p_dir: continue
            if c2.get_signal(df, idx) != p_dir: continue
            if not volume.has_volume(df, idx): continue
            atr = df['atr'].iat[idx]
            if atr != atr or atr <= 0: continue
            if abs(cp - bv) / atr > MAX_DIST: continue

            spread = SPREADS[pair]
            entry_price = cp + spread if p_dir == Signal.LONG else cp - spread
            current_risk = get_risk()
            sl = entry_price - atr * SL_ATR if p_dir == Signal.LONG else entry_price + atr * SL_ATR
            trade = Trade(pair=pair, entry_date=timestamp, entry_price=entry_price,
                          direction=p_dir, initial_sl=sl, atr_at_entry=atr)
            trade.risk_used = current_risk
            open_t[pair] = trade
            del pending[pair]

        if current_date != last_eq_date:
            eq.append({'date': timestamp, 'equity': capital}); last_eq_date = current_date

    for pair, trade in open_t.items():
        df = prepared[pair]
        fp = df['close'].iloc[-1]; fd = df.index[-1]
        if trade.state == TradeState.OPEN:
            _close_trade(trade, fd, fp, 'end_of_data', trade.risk_used)
        else:
            _close_remaining(trade, fd, fp, 'end_of_data', trade.risk_used, 1.0)
        capital += capital * trade.total_pnl_percent
        trades.append(trade)

    return trades, eq, capital, dd_series


if __name__ == '__main__':
    print('=' * 110)
    print('  4H STRATEGIE: TOP 15 PAARE, ALMA(42), OHNE BE')
    print('=' * 110)

    print(f'\n  Paare: {", ".join(ALL_PAIRS)}')
    print(f'  ALMA({ALMA_PERIOD}) = ~{ALMA_PERIOD*4/24:.0f} Tage Trend')
    print(f'  Spread: Majors 0.5 Pips, Crosses 1.0 Pips | Risk: {BASE_RISK*100:.1f}%')
    print(f'  SL: {SL_ATR} ATR | TP: {TP_ATR} ATR | BE: KEINS | Pending: {PENDING_DAYS}d')

    print('\nLade 4H Daten...')
    h4_data = load_4h_data('data/4HCSV')
    print(f'{len(h4_data)} Paare geladen')

    baseline = BASELINES['alma'](period=ALMA_PERIOD)
    c1 = CONFIRMATIONS['cci'](period=20)
    c2 = CONFIRMATIONS['stochastic'](k_period=14, d_period=3, smooth=5)
    volume = VOLUME_INDICATORS['wae']()

    prepared = {}
    for pair in ALL_PAIRS:
        if pair not in h4_data: continue
        df = h4_data[pair].copy()
        df = df[(df.index >= '2010-01-01') & (df.index <= '2025-12-31')]
        if len(df) < 100: continue
        df['atr'] = calculate_atr(df, config.ATR_PERIOD)
        df = baseline.calculate(df)
        df = c1.calculate(df)
        df = c2.calculate(df)
        df = volume.calculate(df)
        prepared[pair] = df

    print(f'{len(prepared)} Paare vorbereitet')

    print('\nBacktest...')
    trades, eq, final_cap, dd_series = backtest_4h(prepared, '2010-01-01', '2025-12-31')

    # =====================================================
    # ERGEBNISSE
    # =====================================================
    m = calc_metrics(trades, eq, final_cap)
    total = len(trades)
    wins = sum(1 for t in trades if t.total_pnl_percent > 0)
    losses = sum(1 for t in trades if t.total_pnl_percent < 0)
    wr = wins / total * 100 if total > 0 else 0
    cd = m['cagr'] / abs(m['max_drawdown']) if m['max_drawdown'] != 0 else 0

    longs = [t for t in trades if t.direction == Signal.LONG]
    shorts = [t for t in trades if t.direction == Signal.SHORT]

    years = 16  # 2010-2025
    trading_days_per_year = 252

    r_values = [t.r_multiple for t in trades]
    pnl_values = [t.total_pnl_percent * 100 for t in trades]
    win_pnl = [p for p in pnl_values if p > 0]
    loss_pnl = [p for p in pnl_values if p < 0]
    holding_hours = [(t.exit_date - t.entry_date).total_seconds() / 3600 for t in trades if t.exit_date]

    # Consecutive wins/losses
    streaks_w = []
    streaks_l = []
    cw = 0; cl = 0
    for t in trades:
        if t.total_pnl_percent > 0:
            cw += 1
            if cl > 0: streaks_l.append(cl); cl = 0
        else:
            cl += 1
            if cw > 0: streaks_w.append(cw); cw = 0
    if cw > 0: streaks_w.append(cw)
    if cl > 0: streaks_l.append(cl)

    # Monthly returns
    monthly = {}
    for t in trades:
        if t.exit_date:
            key = (t.exit_date.year, t.exit_date.month)
            if key not in monthly: monthly[key] = 0
            monthly[key] += t.total_pnl_percent * 100

    monthly_returns = list(monthly.values())
    pos_months = sum(1 for r in monthly_returns if r > 0)
    neg_months = sum(1 for r in monthly_returns if r < 0)

    # DD stats
    dd_arr = np.array(dd_series)
    avg_dd = np.mean(dd_arr)
    median_dd = np.median(dd_arr)

    print('\n' + '=' * 110)
    print('  ERGEBNISSE: 4H TOP 15 PAARE, ALMA(42), OHNE BE')
    print('=' * 110)

    print(f'\n  KAPITAL:')
    print(f'    Startkapital:         ${config.INITIAL_CAPITAL:,.0f}')
    print(f'    Endkapital:           ${final_cap:,.0f}')
    print(f'    Gewinn:               ${final_cap - config.INITIAL_CAPITAL:,.0f} ({(final_cap/config.INITIAL_CAPITAL - 1)*100:+.1f}%)')

    print(f'\n  RENDITE:')
    print(f'    CAGR:                 {m["cagr"]:+.1f}%')
    print(f'    Total Return:         {(final_cap/config.INITIAL_CAPITAL - 1)*100:+.1f}%')
    if monthly_returns:
        print(f'    Avg Monat:            {np.mean(monthly_returns):+.2f}%')
        print(f'    Bester Monat:         {max(monthly_returns):+.2f}%')
        print(f'    Schlechtester Monat:  {min(monthly_returns):+.2f}%')
        print(f'    Pos. Monate:          {pos_months}/{len(monthly_returns)} ({pos_months/len(monthly_returns)*100:.0f}%)')

    print(f'\n  RISIKO:')
    print(f'    Max Drawdown:         {m["max_drawdown"]:.1f}%')
    print(f'    Avg Drawdown:         {avg_dd:.1f}%')
    print(f'    Median Drawdown:      {median_dd:.1f}%')
    print(f'    C/D Ratio:            {cd:.2f}')

    print(f'\n  TRADES:')
    print(f'    Total:                {total}')
    print(f'    Gewinner:             {wins} ({wr:.1f}%)')
    print(f'    Verlierer:            {losses} ({losses/total*100:.1f}%)')
    print(f'    Trades/Jahr:          {total / years:.0f}')
    print(f'    Trades/Monat:         {total / years / 12:.1f}')
    print(f'    Trades/Tag:           {total / years / trading_days_per_year:.1f}')
    if longs:
        print(f'    Long:                 {len(longs)} ({sum(1 for t in longs if t.total_pnl_percent > 0)/len(longs)*100:.1f}% Win)')
    if shorts:
        print(f'    Short:                {len(shorts)} ({sum(1 for t in shorts if t.total_pnl_percent > 0)/len(shorts)*100:.1f}% Win)')

    print(f'\n  PROFITABILITAET:')
    print(f'    Profit Factor:        {m["profit_factor"]:.2f}')
    print(f'    Avg R-Multiple:       {np.mean(r_values):+.4f}')
    if win_pnl:
        print(f'    Avg Win:              {np.mean(win_pnl):+.3f}%')
        print(f'    Max Win:              {max(win_pnl):+.3f}%')
    if loss_pnl:
        print(f'    Avg Loss:             {np.mean(loss_pnl):+.3f}%')
        print(f'    Max Loss:             {min(loss_pnl):+.3f}%')
    if win_pnl and loss_pnl:
        print(f'    Payoff Ratio:         {abs(np.mean(win_pnl)/np.mean(loss_pnl)):.2f}')
    print(f'    Expectancy (R):       {np.mean(r_values):+.4f}')

    print(f'\n  HALTEZEIT:')
    if holding_hours:
        print(f'    Avg Holding:          {np.mean(holding_hours):.1f}h ({np.mean(holding_hours)/24:.1f}d)')
        print(f'    Median Holding:       {np.median(holding_hours):.1f}h ({np.median(holding_hours)/24:.1f}d)')
        print(f'    Max Holding:          {max(holding_hours):.1f}h ({max(holding_hours)/24:.1f}d)')
        print(f'    Min Holding:          {min(holding_hours):.1f}h ({min(holding_hours)/24:.1f}d)')

    print(f'\n  STREAKS:')
    if streaks_w:
        print(f'    Max Gewinnserie:      {max(streaks_w)}')
        print(f'    Avg Gewinnserie:      {np.mean(streaks_w):.1f}')
    if streaks_l:
        print(f'    Max Verlustserie:     {max(streaks_l)}')
        print(f'    Avg Verlustserie:     {np.mean(streaks_l):.1f}')

    # Exit Gruende
    print(f'\n  EXIT GRUENDE:')
    exit_reasons = {}
    for t in trades:
        r = t.exit_reason or 'unknown'
        exit_reasons[r] = exit_reasons.get(r, 0) + 1
    for reason, count in sorted(exit_reasons.items(), key=lambda x: -x[1]):
        print(f'    {reason:<20s} {count:>6d} ({count/total*100:.1f}%)')

    # Jaehrliche Performance
    print(f'\n  JAEHRLICHE PERFORMANCE:')
    print(f'    {"Jahr":<6s} {"Trades":>7s} {"Win%":>7s} {"PnL%":>10s} {"Kum.":>12s} {"MaxDD":>8s}')
    print(f'    {"-"*6} {"-"*7} {"-"*7} {"-"*10} {"-"*12} {"-"*8}')

    yearly = {}
    for t in trades:
        if t.exit_date:
            y = t.exit_date.year
            if y not in yearly: yearly[y] = []
            yearly[y].append(t)

    cum_pnl = 0
    pos_years = 0
    for y in sorted(yearly.keys()):
        yt = yearly[y]
        yw = sum(1 for t in yt if t.total_pnl_percent > 0)
        ywr = yw / len(yt) * 100
        ypnl = sum(t.total_pnl_percent * 100 for t in yt)
        cum_pnl += ypnl
        # Yearly max DD (approximate)
        y_pnls = [t.total_pnl_percent * 100 for t in yt]
        y_cum = np.cumsum(y_pnls)
        y_peak = np.maximum.accumulate(y_cum)
        y_dd = y_cum - y_peak
        y_max_dd = min(y_dd) if len(y_dd) > 0 else 0
        if ypnl > 0: pos_years += 1
        marker = '+' if ypnl > 0 else '-'
        print(f'    {y:<6d} {len(yt):>7d} {ywr:>6.1f}% {ypnl:>+9.1f}% {cum_pnl:>+11.1f}% {y_max_dd:>+7.1f}%  {marker}')

    print(f'    Profitable Jahre: {pos_years}/{len(yearly)}')

    # Paar-Performance
    print(f'\n  PAAR-RANKING:')
    print(f'  {"#":>3s} {"Paar":<10s} {"Typ":<6s} {"Trades":>7s} {"Win%":>7s} {"PF":>6s} '
          f'{"Total%":>10s} {"AvgR":>7s} {"Spread%":>8s} {"T/Jahr":>7s}')
    print(f'  {"---":>3s} {"-"*10} {"-"*6} {"-"*7} {"-"*7} {"-"*6} '
          f'{"-"*10} {"-"*7} {"-"*8} {"-"*7}')

    pair_stats = {}
    for t in trades:
        if t.pair not in pair_stats: pair_stats[t.pair] = []
        pair_stats[t.pair].append(t)

    pair_summary = []
    for pair in sorted(pair_stats.keys()):
        pt = pair_stats[pair]
        pw = sum(1 for t in pt if t.total_pnl_percent > 0)
        pwr = pw / len(pt) * 100
        ppnl = sum(t.total_pnl_percent * 100 for t in pt)
        pavgr = np.mean([t.r_multiple for t in pt])
        pwins = [t.total_pnl_percent * 100 for t in pt if t.total_pnl_percent > 0]
        plosses = [t.total_pnl_percent * 100 for t in pt if t.total_pnl_percent < 0]
        gross_w = sum(pwins) if pwins else 0
        gross_l = abs(sum(plosses)) if plosses else 0.001
        pf = gross_w / gross_l
        avg_atr = prepared[pair]['atr'].mean()
        spread_impact = SPREADS[pair] / (avg_atr * SL_ATR) * 100
        typ = 'MAJOR' if pair in MAJORS else 'CROSS'
        pair_summary.append((pair, typ, len(pt), pwr, pf, ppnl, pavgr, spread_impact))

    pair_summary.sort(key=lambda x: x[5], reverse=True)
    pos_pairs = sum(1 for r in pair_summary if r[5] > 0)

    for rank, (pair, typ, cnt, pwr, pf, ppnl, pavgr, simp) in enumerate(pair_summary, 1):
        marker = 'PROFIT' if ppnl > 0 else 'VERLUST'
        tpy = cnt / years
        print(f'  {rank:>3d} {pair:<10s} {typ:<6s} {cnt:>7d} {pwr:>6.1f}% {pf:>5.2f} '
              f'{ppnl:>+9.1f}% {pavgr:>+6.3f} {simp:>7.2f}% {tpy:>6.0f}  {marker}')

    print(f'\n  Profitabel: {pos_pairs}/{len(pair_summary)} Paare')

    print()
