"""
Debug: Warum wurden AUDCAD Trades am 31.01.2011 und 18.02.2011 nicht genommen?
"""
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
import config

# Load AUDCAD
all_data = load_all_pairs()
df = all_data['AUDCAD'].copy()

# Calculate indicators
baseline = ALMA(period=70)
c1 = CCI(period=20)
c2 = Stochastic(k_period=14, d_period=3, smooth=5)
volume = WAE()

df['atr'] = calculate_atr(df, config.ATR_PERIOD)
df = baseline.calculate(df)
df = c1.calculate(df)
df = c2.calculate(df)
df = volume.calculate(df)

# Date range to examine: 2011-01-10 to 2011-03-01
start = pd.Timestamp('2011-11-25')
end = pd.Timestamp('2012-01-10')

print("=" * 120)
print("  AUDCAD DEBUG: 2011-01-10 bis 2011-03-05")
print("  Strategie: ALMA(70) + CCI(20) + Stoch(14,3,5) + WAE")
print("=" * 120)

# Find previous trade exit
print("\n  Analyse: Manueller LONG Trade am 31.01.2011")
print("  Entry: Close 31.01.2011, SL = Entry - 1.5*ATR, TP = Entry + 2.0*ATR")
print()

print(f"  {'Date':>12s}  {'DoW':>3s}  {'Close':>8s}  {'ALMA':>8s}  {'Cross':>6s}  {'C>A':>4s}  "
      f"{'CCI':>8s}  {'C1':>5s}  {'StK':>6s}  {'StD':>6s}  {'C2':>5s}  {'WAE':>4s}  {'ATR':>7s}  {'Dist':>5s}  {'Note':s}")
print("-" * 120)

prev_close = None
prev_alma = None

for i in range(len(df)):
    date = df.index[i]
    if date < start or date > end:
        if date >= start:
            break
        prev_close = df['close'].iat[i]
        prev_alma = df[f'alma_70'].iat[i]
        continue

    close = df['close'].iat[i]
    alma = df['alma_70'].iat[i]
    atr = df['atr'].iat[i]

    # ALMA Cross check
    cross = ""
    if prev_close is not None and prev_alma is not None:
        if prev_close <= prev_alma and close > alma:
            cross = "LONG"
        elif prev_close >= prev_alma and close < alma:
            cross = "SHORT"

    above = "Y" if close > alma else "N"

    # CCI
    c1_sig = c1.get_signal(df, i)
    cci_val = df['cci'].iat[i] if 'cci' in df.columns else np.nan
    c1_str = "LONG" if c1_sig == Signal.LONG else ("SHORT" if c1_sig == Signal.SHORT else "-")

    # Stochastic
    c2_sig = c2.get_signal(df, i)
    stk = df['stoch_k'].iat[i] if 'stoch_k' in df.columns else np.nan
    std = df['stoch_d'].iat[i] if 'stoch_d' in df.columns else np.nan
    c2_str = "LONG" if c2_sig == Signal.LONG else ("SHORT" if c2_sig == Signal.SHORT else "-")

    # WAE
    has_vol = volume.has_volume(df, i)
    wae_str = "Y" if has_vol else "N"

    # Distance
    dist = abs(close - alma) / atr if atr > 0 else 0

    # Day of week
    dow = date.dayofweek
    dow_str = ['Mo', 'Di', 'Mi', 'Do', 'Fr', 'Sa', 'So'][dow]

    # Note
    note = ""
    if dow == 4:
        note = "FRIDAY-SKIP"
    elif cross == "LONG":
        note = "*** ALMA LONG CROSS ***"
    elif cross == "SHORT":
        note = "*** ALMA SHORT CROSS ***"

    # Highlight target dates
    ds = date.strftime('%Y-%m-%d')
    if ds in ['2011-01-31', '2011-02-18']:
        note += " <<< USER TRADE"

    print(f"  {ds:>12s}  {dow_str:>3s}  {close:8.5f}  {alma:8.5f}  {cross:>6s}  {above:>4s}  "
          f"{cci_val:8.2f}  {c1_str:>5s}  {stk:6.2f}  {std:6.2f}  {c2_str:>5s}  {wae_str:>4s}  {atr:7.5f}  {dist:5.2f}  {note}")

    prev_close = close
    prev_alma = alma

# Hypothetischen Trade simulieren
print("\n" + "=" * 100)
print("  HYPOTHETISCHER TRADE: LONG Entry am 31.01.2011")
print("=" * 100)

entry_date = pd.Timestamp('2011-01-31')
entry_idx = df.index.get_loc(entry_date)
entry_price = df['close'].iat[entry_idx]
entry_atr = df['atr'].iat[entry_idx]
sl = entry_price - 1.5 * entry_atr
tp = entry_price + 2.0 * entry_atr

print(f"  Entry:  {entry_price:.5f} (Close 31.01.2011)")
print(f"  ATR:    {entry_atr:.5f}")
print(f"  SL:     {sl:.5f} (Entry - 1.5*ATR)")
print(f"  TP:     {tp:.5f} (Entry + 2.0*ATR)")
print()
print(f"  {'Date':>12s}  {'Open':>8s}  {'High':>8s}  {'Low':>8s}  {'Close':>8s}  {'Event':s}")
print("  " + "-" * 70)

current_sl = sl
state = "OPEN"  # OPEN -> PARTIAL -> CLOSED
trail_atr_mult = 2.0

for j in range(entry_idx + 1, min(entry_idx + 80, len(df))):
    d = df.index[j]
    o = df['open'].iat[j]
    h = df['high'].iat[j]
    l = df['low'].iat[j]
    c = df['close'].iat[j]
    cur_atr = df['atr'].iat[j]
    ds = d.strftime('%Y-%m-%d')
    event = ""

    if state == "OPEN":
        if l <= current_sl:
            event = "*** SL HIT bei %.5f -> LOSS (%.1f%%)" % (current_sl, -2.0)
            print(f"  {ds:>12s}  {o:8.5f}  {h:8.5f}  {l:8.5f}  {c:8.5f}  {event}")
            state = "CLOSED"
            break
        if h >= tp:
            r_mult = (tp - entry_price) / (entry_price - sl)
            pnl = 2.0 * r_mult
            event = "*** TP HIT bei %.5f -> WIN (+%.1f%%), PARTIAL State" % (tp, pnl)
            current_sl = entry_price  # BE
            state = "PARTIAL"
            print(f"  {ds:>12s}  {o:8.5f}  {h:8.5f}  {l:8.5f}  {c:8.5f}  {event}")
            continue
    elif state == "PARTIAL":
        if l <= current_sl:
            event = "*** Trailing SL HIT bei %.5f -> Trade geschlossen" % current_sl
            print(f"  {ds:>12s}  {o:8.5f}  {h:8.5f}  {l:8.5f}  {c:8.5f}  {event}")
            state = "CLOSED"
            break
        ns = c - cur_atr * trail_atr_mult
        if ns > current_sl:
            current_sl = ns
            event = "Trail SL -> %.5f" % current_sl

    print(f"  {ds:>12s}  {o:8.5f}  {h:8.5f}  {l:8.5f}  {c:8.5f}  {event}")

if state != "CLOSED":
    print("  ... Trade noch offen nach 80 Tagen")
