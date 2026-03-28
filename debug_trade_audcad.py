"""Debug: AUDCAD Trade vom 07.04.2016 - Trailing SL Verlauf"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np
from data.loader import load_all_pairs, filter_date_range
from indicators.base import calculate_atr
from indicators.baselines import BASELINES

all_data = load_all_pairs('data')
df = all_data['AUDCAD'].copy()
df['atr'] = calculate_atr(df, 14)
baseline = BASELINES['alma'](period=50)
df = baseline.calculate(df)

# Trade: SHORT Entry 2016-04-07, Exit 2016-05-31
entry_date = '2016-04-07'
entry_price = 0.98738
sl_initial = 0.99945
tp_level = 0.97359
trailing_atr_mult = 2.0

# Show data from entry to exit + a few days
mask = (df.index >= '2016-04-07') & (df.index <= '2016-06-07')
trade_data = df[mask]

print(f"AUDCAD SHORT Trade: Entry {entry_date} @ {entry_price}")
print(f"Initial SL: {sl_initial} | TP: {tp_level}")
print(f"Trailing: Close + ATR * {trailing_atr_mult}")
print()

current_sl = sl_initial
state = "OPEN"  # OPEN -> PARTIAL
tp_hit = False

print(f"  {'Date':>12} {'Close':>10} {'High':>10} {'Low':>10} {'ATR':>10} {'Trail SL':>10} {'State':>8} {'Bemerkung'}")
print(f"  {'-'*12} {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*8} {'-'*30}")

for i, (date, row) in enumerate(trade_data.iterrows()):
    close = row['close']
    high = row['high']
    low = row['low']
    atr = row['atr']
    note = ""

    if state == "OPEN":
        # Check SL
        if high >= current_sl:
            note = "SL HIT!"
            break
        # Check TP
        if low <= tp_level:
            state = "PARTIAL"
            current_sl = entry_price  # Breakeven
            new_trail = close + (atr * trailing_atr_mult)
            if new_trail < current_sl:
                current_sl = new_trail
            note = f"-> TP HIT! 50% closed, SL -> BE ({entry_price:.5f})"
            tp_hit = True
    elif state == "PARTIAL":
        # Check trailing SL
        if high >= current_sl:
            note = f"<< TRAILING SL HIT @ {current_sl:.5f} >>"
            print(f"  {date.strftime('%Y-%m-%d'):>12} {close:>10.5f} {high:>10.5f} {low:>10.5f} {atr:>10.5f} {current_sl:>10.5f} {state:>8} {note}")
            break
        # Update trailing (SHORT: close + atr*2, only if LOWER)
        new_trail = close + (atr * trailing_atr_mult)
        if new_trail < current_sl:
            old_sl = current_sl
            current_sl = new_trail
            note = f"Trail updated {old_sl:.5f} -> {current_sl:.5f}"

    print(f"  {date.strftime('%Y-%m-%d'):>12} {close:>10.5f} {high:>10.5f} {low:>10.5f} {atr:>10.5f} {current_sl:>10.5f} {state:>8} {note}")
