"""
Debug script: Why was no SHORT trade taken on AUDCAD on 2015-06-09?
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

# Load data
all_data = load_all_pairs('data')
df = all_data['AUDCAD'].copy()

# Setup indicators
baseline = BASELINES['alma'](period=70)
c1 = CONFIRMATIONS['cci'](period=20)
c2 = CONFIRMATIONS['stochastic'](k_period=14, d_period=3, smooth=5)
volume = VOLUME_INDICATORS['wae']()

# Calculate
df['atr'] = calculate_atr(df, config.ATR_PERIOD)
df = baseline.calculate(df)
df = c1.calculate(df)
df = c2.calculate(df)
df = volume.calculate(df)

# Reset index so date is a column
df = df.reset_index()
if 'date' not in df.columns and 'Date' in df.columns:
    df.rename(columns={'Date': 'date'}, inplace=True)
df['date'] = pd.to_datetime(df['date'])

# Filter date range
start = '2015-05-25'
end = '2015-06-20'
mask = (df['date'] >= start) & (df['date'] <= end)
indices = df.index[mask]

print("=" * 130)
print(f"AUDCAD Daily Analysis: {start} to {end}")
print("=" * 130)
print(f"{'Date':<12} {'DoW':<4} {'Close':<9} {'ALMA70':<9} {'BL_Sig':<8} {'CCI':<9} {'C1_Sig':<8} {'StK':<7} {'StD':<7} {'C2_Sig':<8} {'WAE_Vol':<8} {'Dist_ATR':<9} {'Friday'}")
print("-" * 130)

for idx in indices:
    row = df.iloc[idx]
    date = pd.Timestamp(row['date'])
    dow_names = {0: 'Mon', 1: 'Tue', 2: 'Wed', 3: 'Thu', 4: 'Fri', 5: 'Sat', 6: 'Sun'}
    dow = dow_names[date.dayofweek]
    close = row['close']
    alma = baseline.get_baseline_value(df, idx)
    bl_sig = baseline.get_signal(df, idx)
    cci_val = row['cci']
    c1_sig = c1.get_signal(df, idx)
    stk = row['stoch_k']
    std = row['stoch_d']
    c2_sig = c2.get_signal(df, idx)
    wae_vol = volume.has_volume(df, idx)
    atr = row['atr']
    dist_atr = abs(close - alma) / atr if atr > 0 else 0
    is_friday = date.dayofweek == 4

    print(f"{str(date.date()):<12} {dow:<4} {close:<9.5f} {alma:<9.5f} {bl_sig.name:<8} {cci_val:<9.2f} {c1_sig.name:<8} {stk:<7.2f} {std:<7.2f} {c2_sig.name:<8} {str(wae_vol):<8} {dist_atr:<9.2f} {is_friday}")

# Check for pending signals in the window before 2015-06-09
print("\n" + "=" * 130)
print("PENDING SIGNAL ANALYSIS (looking for ALMA cross within 7 days before 2015-06-09)")
print("=" * 130)

target_date = pd.Timestamp('2015-06-09')
# Look back 10 days for any crosses
lookback_start = pd.Timestamp('2015-05-25')
mask2 = (df['date'] >= lookback_start) & (df['date'] <= target_date)
indices2 = df.index[mask2]

for idx in indices2:
    row = df.iloc[idx]
    date = pd.Timestamp(row['date'])
    bl_sig = baseline.get_signal(df, idx)
    if bl_sig != Signal.NEUTRAL:
        close = row['close']
        alma = baseline.get_baseline_value(df, idx)
        print(f"  CROSS on {date.date()}: {bl_sig.name} | Close={close:.5f} ALMA={alma:.5f}")

        # Check confirmations on this day
        c1_sig = c1.get_signal(df, idx)
        c2_sig = c2.get_signal(df, idx)
        wae_vol = volume.has_volume(df, idx)
        atr = row['atr']
        dist = abs(close - alma) / atr
        print(f"    C1(CCI)={c1_sig.name}, C2(Stoch)={c2_sig.name}, WAE={wae_vol}, Dist={dist:.2f} ATR")

        # Check confirmations in the next 7 days
        print(f"    Checking confirmations in next 7 days:")
        for j in range(1, 8):
            fwd_idx = idx + j
            if fwd_idx >= len(df):
                break
            fwd_row = df.iloc[fwd_idx]
            fwd_date = pd.Timestamp(fwd_row['date'])
            if fwd_date > target_date + pd.Timedelta(days=3):
                break
            fwd_c1 = c1.get_signal(df, fwd_idx)
            fwd_c2 = c2.get_signal(df, fwd_idx)
            fwd_wae = volume.has_volume(df, fwd_idx)
            fwd_close = fwd_row['close']
            fwd_alma = baseline.get_baseline_value(df, fwd_idx)
            fwd_atr = fwd_row['atr']
            fwd_dist = abs(fwd_close - fwd_alma) / fwd_atr
            fwd_dow = dow_names[fwd_date.dayofweek]
            fwd_friday = fwd_date.dayofweek == 4
            all_confirm = (
                (bl_sig == Signal.SHORT and fwd_c1 == Signal.SHORT and fwd_c2 == Signal.SHORT and fwd_wae) or
                (bl_sig == Signal.LONG and fwd_c1 == Signal.LONG and fwd_c2 == Signal.LONG and fwd_wae)
            )
            print(f"      {fwd_date.date()} ({fwd_dow}): C1={fwd_c1.name:<8} C2={fwd_c2.name:<8} WAE={str(fwd_wae):<6} Dist={fwd_dist:.2f} Friday={fwd_friday} AllConfirm={all_confirm}")

# Load trade CSV
print("\n" + "=" * 130)
print("TRADES FROM CSV (2015-05-01 to 2015-07-31)")
print("=" * 130)
trade_path = Path(r"C:\Users\mosta\PycharmProjects\PythonProject\NNFX\results\ALMA70_CCI20_Stoch1435_WAE_Pending7d_DDThrottle\trades_per_pair\AUDCAD.csv")
if trade_path.exists():
    trades = pd.read_csv(trade_path, sep=';')
    print(f"Columns: {list(trades.columns)}")
    # Try to filter by date
    date_col = 'entry_date'
    if date_col in trades.columns:
        trades[date_col] = pd.to_datetime(trades[date_col])
        mask3 = (trades[date_col] >= '2015-05-01') & (trades[date_col] <= '2015-07-31')
        filtered = trades[mask3]
        if len(filtered) > 0:
            pd.set_option('display.max_columns', None)
            pd.set_option('display.width', 200)
            print(filtered.to_string(index=False))
        else:
            print("No trades found in this period.")
            # Show nearest trades
            near = trades[(trades[date_col] >= '2015-03-01') & (trades[date_col] <= '2015-09-30')]
            if len(near) > 0:
                print(f"\nNearest trades (2015-03 to 2015-09):")
                print(near.to_string(index=False))
    else:
        print(f"Column '{date_col}' not found. Available: {list(trades.columns)}")
        print(trades.head().to_string())
else:
    print(f"Trade file not found: {trade_path}")
