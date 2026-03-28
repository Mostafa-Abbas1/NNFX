"""
Debug script: Why was no LONG trade taken on AUDCAD on 2015-05-13?
Analyzes all indicator signals around that date.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
from data.loader import load_all_pairs
from indicators.base import Signal, calculate_atr
from indicators.baselines import BASELINES
from indicators.confirmations import CONFIRMATIONS
from indicators.volume import VOLUME_INDICATORS
import config

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)

# Load data
print("Loading data...")
all_data = load_all_pairs('data')
df = all_data['AUDCAD'].copy()

# Calculate indicators
baseline = BASELINES['alma'](period=70)
c1 = CONFIRMATIONS['cci'](period=20)
c2 = CONFIRMATIONS['stochastic'](k_period=14, d_period=3, smooth=5)
volume = VOLUME_INDICATORS['wae']()

df['atr'] = calculate_atr(df, config.ATR_PERIOD)
df = baseline.calculate(df)
df = c1.calculate(df)
df = c2.calculate(df)
df = volume.calculate(df)

# Filter to analysis period
mask = (df.index >= '2015-05-01') & (df.index <= '2015-05-25')
analysis_df = df[mask]

print("\n" + "="*140)
print("AUDCAD DEBUG - Period 2015-05-01 to 2015-05-25")
print("Strategy: ALMA(70) + CCI(20) + Stoch(14,3,5) + WAE + Pending(7d)")
print("="*140)

print(f"\n{'Date':<12} {'Day':<4} {'Open':>8} {'High':>8} {'Low':>8} {'Close':>8} | "
      f"{'ALMA':>8} {'BL_Sig':<7} {'Trend':<6} | "
      f"{'CCI':>8} {'C1_Sig':<6} | "
      f"{'StK':>7} {'StD':>7} {'C2_Sig':<6} | "
      f"{'WAE_Vol':<8} | "
      f"{'ATR':>8} {'Dist_ATR':>9} {'Fri':<4}")
print("-"*140)

for idx_pos in range(len(df)):
    date = df.index[idx_pos]
    if date < pd.Timestamp('2015-05-01') or date > pd.Timestamp('2015-05-25'):
        continue

    row = df.iloc[idx_pos]
    day_name = date.strftime('%a')

    # Baseline
    alma_val = baseline.get_baseline_value(df, idx_pos)
    bl_signal = baseline.get_signal(df, idx_pos)
    trend = baseline.get_trend(df, idx_pos)

    # C1 - CCI
    cci_val = row['cci']
    c1_signal = c1.get_signal(df, idx_pos)

    # C2 - Stochastic
    stk = row['stoch_k']
    std = row['stoch_d']
    c2_signal = c2.get_signal(df, idx_pos)

    # Volume - WAE
    wae_vol = volume.has_volume(df, idx_pos)

    # ATR and distance
    atr_val = row['atr']
    dist_from_alma = abs(row['close'] - alma_val) / atr_val if atr_val > 0 else 0

    is_friday = date.weekday() == 4

    # Highlight the target date
    marker = " <<<" if date.strftime('%Y-%m-%d') == '2015-05-13' else ""

    print(f"{date.strftime('%Y-%m-%d'):<12} {day_name:<4} {row['open']:>8.5f} {row['high']:>8.5f} {row['low']:>8.5f} {row['close']:>8.5f} | "
          f"{alma_val:>8.5f} {bl_signal.name:<7} {trend.name:<6} | "
          f"{cci_val:>8.2f} {c1_signal.name:<6} | "
          f"{stk:>7.2f} {std:>7.2f} {c2_signal.name:<6} | "
          f"{'YES' if wae_vol else 'NO':<8} | "
          f"{atr_val:>8.5f} {dist_from_alma:>9.2f} {'YES' if is_friday else 'no':<4}{marker}")

# Also look for crosses in a wider window
print("\n" + "="*140)
print("BASELINE CROSSES (ALMA cross) in April-May 2015:")
print("="*140)
mask2 = (df.index >= '2015-04-15') & (df.index <= '2015-05-31')
for idx_pos in range(len(df)):
    date = df.index[idx_pos]
    if date < pd.Timestamp('2015-04-15') or date > pd.Timestamp('2015-05-31'):
        continue
    bl_signal = baseline.get_signal(df, idx_pos)
    if bl_signal != Signal.NEUTRAL:
        row = df.iloc[idx_pos]
        alma_val = baseline.get_baseline_value(df, idx_pos)
        print(f"  {date.strftime('%Y-%m-%d')} ({date.strftime('%a')}): {bl_signal.name} cross | Close={row['close']:.5f} ALMA={alma_val:.5f}")

        # Check confirmations on cross day and next 7 days (Pending window)
        print(f"    Pending window check (7 days):")
        for d in range(8):
            check_idx = idx_pos + d
            if check_idx >= len(df):
                break
            check_date = df.index[check_idx]
            check_row = df.iloc[check_idx]
            c1_sig = c1.get_signal(df, check_idx)
            c2_sig = c2.get_signal(df, check_idx)
            wae_v = volume.has_volume(df, check_idx)
            trend_at = baseline.get_trend(df, check_idx)
            dist = abs(check_row['close'] - baseline.get_baseline_value(df, check_idx)) / check_row['atr'] if check_row['atr'] > 0 else 0
            is_fri = check_date.weekday() == 4

            # Check all conditions for a LONG entry
            all_agree = (bl_signal == Signal.LONG and
                        c1_sig == Signal.LONG and
                        c2_sig == Signal.LONG and
                        wae_v and
                        trend_at == Signal.LONG and
                        dist <= 3.0 and
                        not is_fri)
            all_agree_short = (bl_signal == Signal.SHORT and
                              c1_sig == Signal.SHORT and
                              c2_sig == Signal.SHORT and
                              wae_v and
                              trend_at == Signal.SHORT and
                              dist <= 3.0 and
                              not is_fri)

            status = "ENTRY OK!" if (all_agree or all_agree_short) else ""

            fails = []
            if bl_signal == Signal.LONG:
                if c1_sig != Signal.LONG: fails.append(f"CCI={c1_sig.name}")
                if c2_sig != Signal.LONG: fails.append(f"Stoch={c2_sig.name}")
                if not wae_v: fails.append("WAE=NO")
                if trend_at != Signal.LONG: fails.append(f"Trend={trend_at.name}")
                if dist > 3.0: fails.append(f"Dist={dist:.1f}>3.0")
                if is_fri: fails.append("FRIDAY")
            elif bl_signal == Signal.SHORT:
                if c1_sig != Signal.SHORT: fails.append(f"CCI={c1_sig.name}")
                if c2_sig != Signal.SHORT: fails.append(f"Stoch={c2_sig.name}")
                if not wae_v: fails.append("WAE=NO")
                if trend_at != Signal.SHORT: fails.append(f"Trend={trend_at.name}")
                if dist > 3.0: fails.append(f"Dist={dist:.1f}>3.0")
                if is_fri: fails.append("FRIDAY")

            fail_str = f" FAILS: {', '.join(fails)}" if fails else ""
            print(f"      Day+{d}: {check_date.strftime('%Y-%m-%d')} ({check_date.strftime('%a')}) "
                  f"CCI={c1_sig.name:<6} Stoch={c2_sig.name:<8} WAE={'YES' if wae_v else 'NO':<4} "
                  f"Trend={trend_at.name:<6} Dist={dist:.2f} "
                  f"{status}{fail_str}")

# Load trade CSV
print("\n" + "="*140)
print("ACTUAL TRADES from trade log (2015-04 to 2015-06):")
print("="*140)
trades_path = Path(r"C:\Users\mosta\PycharmProjects\PythonProject\NNFX\results\ALMA70_CCI20_Stoch1435_WAE_Pending7d_DDThrottle\trades_per_pair\AUDCAD.csv")
if trades_path.exists():
    trades = pd.read_csv(trades_path, sep=';')
    print(f"Columns: {list(trades.columns)}")
    # Try to filter by date
    date_col = None
    for col in trades.columns:
        if 'date' in col.lower() or 'entry' in col.lower() or 'open' in col.lower():
            date_col = col
            break
    if date_col:
        trades[date_col] = pd.to_datetime(trades[date_col])
        mask_trades = (trades[date_col] >= '2015-04-01') & (trades[date_col] <= '2015-06-30')
        filtered = trades[mask_trades]
        if len(filtered) > 0:
            print(filtered.to_string(index=False))
        else:
            print("No trades found in this period.")
            # Show all columns and first few rows to understand format
            print("\nFirst 5 rows of trade file:")
            print(trades.head().to_string(index=False))
    else:
        print("Could not identify date column. Showing first rows:")
        print(trades.head(10).to_string(index=False))
else:
    print(f"Trade file not found at: {trades_path}")
    # Check if parent dir exists
    parent = trades_path.parent
    if parent.exists():
        print(f"Files in directory: {list(parent.iterdir())}")
    else:
        print(f"Directory not found: {parent}")
        # Check results dir
        results = Path(r"C:\Users\mosta\PycharmProjects\PythonProject\NNFX\results")
        if results.exists():
            print(f"Available result dirs: {[d.name for d in results.iterdir() if d.is_dir()]}")

print("\n" + "="*140)
print("ANALYSIS COMPLETE")
print("="*140)
