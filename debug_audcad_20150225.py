"""
Debug: Why was no LONG trade taken on AUDCAD on 2015-02-25?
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

# Load only AUDCAD
pairs = load_all_pairs("data")
if 'AUDCAD' not in pairs:
    print("AUDCAD not found!")
    sys.exit(1)

df = pairs['AUDCAD'].copy()

# Calculate indicators
baseline = BASELINES['alma'](period=70)
c1 = CONFIRMATIONS['cci'](period=20)
c2 = CONFIRMATIONS['stochastic'](k_period=14, d_period=3, smooth=5)
vol = VOLUME_INDICATORS['wae']()

df = baseline.calculate(df)
df = c1.calculate(df)
df = c2.calculate(df)
df = vol.calculate(df)
df['atr'] = calculate_atr(df, 14)

# Filter to analysis window
mask = (df.index >= '2015-02-10') & (df.index <= '2015-03-10')
window = df[mask]

print("=" * 140)
print("AUDCAD Analysis: 2015-02-10 to 2015-03-10")
print("Strategy: ALMA(70) + CCI(20) + Stoch(14,3,5) + WAE + Pending(7d) + MaxDist 3.0 ATR")
print("=" * 140)

# Known trades context
print("\nKnown trades from CSV around this period:")
print("  SHORT entry 2015-02-03, exit 2015-02-13 (stop_loss)")
print("  SHORT entry 2015-03-02, exit 2015-03-05 (stop_loss)")
print("  LONG  entry 2015-03-12, exit 2015-03-16 (stop_loss)")
print()

print(f"{'Date':<12} {'DoW':<4} {'Open':>8} {'High':>8} {'Low':>8} {'Close':>8} | "
      f"{'ALMA':>8} {'Trend':<6} {'BL-Sig':<7} | "
      f"{'CCI':>8} {'C1-Sig':<6} | "
      f"{'StK':>6} {'StD':>6} {'C2-Sig':<6} | "
      f"{'WAE-Exp':>8} {'WAE-DZ':>8} {'HasVol':<6} | "
      f"{'ATR':>8} {'Dist-ATR':>8}")
print("-" * 140)

# Track pending signals
pending_signal = None
pending_date = None
pending_days = 0

# Track if a trade is open (based on known trades)
trade_open = True  # SHORT trade opened 2015-02-03
trade_direction = "SHORT"
trade_close_date = pd.Timestamp('2015-02-13')

for i in range(len(df)):
    date = df.index[i]
    if date < pd.Timestamp('2015-02-10') or date > pd.Timestamp('2015-03-10'):
        # But still track trade state
        if date == trade_close_date:
            trade_open = False
        continue

    # Get index in full df
    idx = df.index.get_loc(date)

    close = df['close'].iloc[idx]
    alma_val = df['alma_70'].iloc[idx]
    atr_val = df['atr'].iloc[idx]

    # Baseline signal (cross)
    bl_signal = baseline.get_signal(df, idx)
    bl_trend = baseline.get_trend(df, idx)

    # C1 signal
    c1_signal = c1.get_signal(df, idx)

    # C2 signal
    c2_signal = c2.get_signal(df, idx)

    # WAE
    has_volume = vol.has_volume(df, idx)

    # Distance from ALMA in ATR
    dist_atr = abs(close - alma_val) / atr_val if atr_val > 0 else 0

    # Day of week
    dow = date.strftime('%a')
    is_friday = date.dayofweek == 4

    # Check if trade closed on this date
    if date == trade_close_date:
        trade_open = False

    # Check for new trade entries (from CSV)
    if date == pd.Timestamp('2015-03-02'):
        trade_open = True
        trade_direction = "SHORT"
        trade_close_date = pd.Timestamp('2015-03-05')
    elif date == pd.Timestamp('2015-03-05'):
        trade_open = False

    # Pending signal tracking
    if bl_signal != Signal.NEUTRAL:
        pending_signal = bl_signal
        pending_date = date
        pending_days = 0

    if pending_signal is not None:
        pending_days = (date - pending_date).days
        if pending_days > 7:
            pending_signal = None
            pending_date = None

    # Check all conditions for a LONG entry
    all_long = (
        (bl_signal == Signal.LONG or (pending_signal == Signal.LONG and pending_days <= 7))
        and c1_signal == Signal.LONG
        and c2_signal == Signal.LONG
        and has_volume
        and dist_atr <= 3.0
        and not is_friday
        and not trade_open
    )

    # Format signals
    bl_sig_str = bl_signal.name if bl_signal != Signal.NEUTRAL else "-"
    trend_str = bl_trend.name if bl_trend != Signal.NEUTRAL else "-"
    c1_str = c1_signal.name if c1_signal != Signal.NEUTRAL else "-"
    c2_str = c2_signal.name if c2_signal != Signal.NEUTRAL else "-"

    # Annotations
    notes = []
    if is_friday:
        notes.append("FRIDAY")
    if trade_open:
        notes.append(f"TRADE_OPEN({trade_direction})")
    if bl_sig_str != "-":
        notes.append(f"*** BASELINE CROSS {bl_sig_str} ***")
    if pending_signal is not None:
        notes.append(f"PENDING={pending_signal.name}(day{pending_days})")
    if all_long:
        notes.append(">>> ENTRY LONG <<<")

    cci_val = df['cci'].iloc[idx]
    stk = df['stoch_k'].iloc[idx]
    std = df['stoch_d'].iloc[idx]
    wae_exp = df['wae_explosion'].iloc[idx]
    wae_dz = df['wae_dead_zone'].iloc[idx]

    print(f"{date.strftime('%Y-%m-%d'):<12} {dow:<4} {df['open'].iloc[idx]:>8.5f} {df['high'].iloc[idx]:>8.5f} "
          f"{df['low'].iloc[idx]:>8.5f} {close:>8.5f} | "
          f"{alma_val:>8.5f} {trend_str:<6} {bl_sig_str:<7} | "
          f"{cci_val:>8.1f} {c1_str:<6} | "
          f"{stk:>6.1f} {std:>6.1f} {c2_str:<6} | "
          f"{wae_exp:>8.5f} {wae_dz:>8.5f} {'YES' if has_volume else 'NO':<6} | "
          f"{atr_val:>8.5f} {dist_atr:>8.2f}"
          f"  {'  '.join(notes)}")

print()
print("=" * 140)
print("ANALYSIS SUMMARY for 2015-02-25:")
print("=" * 140)

# Find the specific date
target_date = pd.Timestamp('2015-02-25')
if target_date in df.index:
    idx = df.index.get_loc(target_date)

    close = df['close'].iloc[idx]
    alma_val = df['alma_70'].iloc[idx]
    atr_val = df['atr'].iloc[idx]
    dist_atr = abs(close - alma_val) / atr_val

    bl_signal = baseline.get_signal(df, idx)
    bl_trend = baseline.get_trend(df, idx)
    c1_signal = c1.get_signal(df, idx)
    c2_signal = c2.get_signal(df, idx)
    has_vol = vol.has_volume(df, idx)
    is_fri = target_date.dayofweek == 4

    print(f"  Date: {target_date.strftime('%Y-%m-%d')} ({target_date.strftime('%A')})")
    print(f"  Close: {close:.5f}, ALMA(70): {alma_val:.5f}")
    print(f"  ATR: {atr_val:.5f}")
    print(f"  Distance from ALMA: {dist_atr:.2f} ATR (max allowed: 3.0)")
    print(f"  Baseline cross signal: {bl_signal.name}")
    print(f"  Baseline trend (close vs ALMA): {bl_trend.name}")
    print(f"  CCI(20): {df['cci'].iloc[idx]:.1f} -> Signal: {c1_signal.name}")
    print(f"  Stoch K: {df['stoch_k'].iloc[idx]:.1f}, D: {df['stoch_d'].iloc[idx]:.1f} -> Signal: {c2_signal.name}")
    print(f"  WAE has volume: {has_vol}")
    print(f"  Is Friday: {is_fri}")

    # Check for recent baseline cross
    print(f"\n  Checking for ALMA cross in last 7 days:")
    for lookback in range(7):
        check_idx = idx - lookback
        if check_idx >= 0:
            check_date = df.index[check_idx]
            check_signal = baseline.get_signal(df, check_idx)
            if check_signal != Signal.NEUTRAL:
                days_ago = lookback
                print(f"    Found {check_signal.name} cross on {check_date.strftime('%Y-%m-%d')} ({days_ago} trading days ago)")

    print(f"\n  REASONS WHY NO LONG ENTRY:")
    reasons = []

    # 1. Check baseline cross / pending signal
    has_pending_long = False
    for lookback in range(7):
        check_idx = idx - lookback
        if check_idx >= 0:
            check_signal = baseline.get_signal(df, check_idx)
            if check_signal == Signal.LONG:
                has_pending_long = True
                break

    if bl_signal != Signal.LONG and not has_pending_long:
        reasons.append("NO BASELINE CROSS: No ALMA bullish cross in last 7 trading days")
    elif bl_signal == Signal.LONG:
        print("    [OK] Baseline cross LONG today")
    elif has_pending_long:
        print("    [OK] Pending LONG signal active")

    if c1_signal != Signal.LONG:
        reasons.append(f"C1 NOT LONG: CCI = {df['cci'].iloc[idx]:.1f} (need > 0)")
    else:
        print("    [OK] CCI confirms LONG")

    if c2_signal != Signal.LONG:
        reasons.append(f"C2 NOT LONG: Stoch K={df['stoch_k'].iloc[idx]:.1f}, D={df['stoch_d'].iloc[idx]:.1f} (need K>D and K>20)")
    else:
        print("    [OK] Stochastic confirms LONG")

    if not has_vol:
        reasons.append(f"NO VOLUME: WAE explosion ({df['wae_explosion'].iloc[idx]:.5f}) <= dead zone ({df['wae_dead_zone'].iloc[idx]:.5f})")
    else:
        print("    [OK] WAE volume sufficient")

    if dist_atr > 3.0:
        reasons.append(f"MAX DISTANCE EXCEEDED: {dist_atr:.2f} ATR > 3.0 ATR")
    else:
        print(f"    [OK] Distance {dist_atr:.2f} ATR <= 3.0")

    if is_fri:
        reasons.append("FRIDAY PAUSE: Entry frozen on Friday")
    else:
        print("    [OK] Not Friday")

    # Check trade open status
    # SHORT trade 2015-02-03 closed on 2015-02-13, so on 2015-02-25 no trade open
    print("    [OK] No trade open (SHORT closed 2015-02-13)")

    if reasons:
        for r in reasons:
            print(f"    [BLOCKED] {r}")
    else:
        print("    All conditions met - trade SHOULD have been taken!")
else:
    print(f"  {target_date} not found in data (weekend/holiday?)")
