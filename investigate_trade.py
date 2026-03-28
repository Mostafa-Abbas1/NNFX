"""
Investigate specific trade - GBPJPY 2023-03-29
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np

from data.loader import load_all_pairs, filter_date_range
from indicators.base import Signal, calculate_atr
from indicators.baselines import BASELINES
from indicators.confirmations import CONFIRMATIONS
from indicators.volume import VOLUME_INDICATORS
import config

# Load GBPJPY data
pairs_data = load_all_pairs('data')
df = pairs_data['GBPJPY'].copy()
df = filter_date_range(df, '2023-01-01', '2023-12-31')

# Calculate indicators
df['atr'] = calculate_atr(df, config.ATR_PERIOD)

# ALMA Baseline
baseline = BASELINES['alma'](period=50)
df = baseline.calculate(df)

# Stochastic
stoch = CONFIRMATIONS['stochastic'](k_period=14, d_period=3)
df = stoch.calculate(df)

# WAE Volume
volume = VOLUME_INDICATORS['wae']()
df = volume.calculate(df)

# Find the date around 2023-03-29
print("=" * 80)
print("UNTERSUCHUNG: GBPJPY Trade am 2023-03-29")
print("=" * 80)

# Look at data around March 29, 2023
target_date = '2023-03-29'
start_date = '2023-03-25'
end_date = '2023-04-05'

mask = (df.index >= start_date) & (df.index <= end_date)
subset = df[mask]

print(f"\nDaten von {start_date} bis {end_date}:")
print("-" * 80)

for date in subset.index:
    idx = df.index.get_loc(date)

    close = df['close'].iloc[idx]
    high = df['high'].iloc[idx]
    low = df['low'].iloc[idx]

    # Get ALMA value
    alma_col = [c for c in df.columns if 'alma' in c.lower() or 'baseline' in c.lower()]
    alma_value = None
    if alma_col:
        alma_value = df[alma_col[0]].iloc[idx]

    # Get Stochastic values
    stoch_k = df['stoch_k'].iloc[idx] if 'stoch_k' in df.columns else None
    stoch_d = df['stoch_d'].iloc[idx] if 'stoch_d' in df.columns else None

    # Get signals
    baseline_signal = baseline.get_signal(df, idx)
    stoch_signal = stoch.get_signal(df, idx)
    has_volume = volume.has_volume(df, idx)

    # Highlight the target date
    marker = ">>>" if str(date)[:10] == target_date else "   "

    print(f"{marker} {str(date)[:10]}")
    print(f"      Close: {close:.3f}, High: {high:.3f}, Low: {low:.3f}")
    print(f"      ALMA: {alma_value:.3f}" if alma_value else "      ALMA: N/A")
    print(f"      Stoch K: {stoch_k:.2f}, D: {stoch_d:.2f}" if stoch_k else "      Stoch: N/A")
    print(f"      Baseline Signal: {baseline_signal.name}")
    print(f"      Stochastic Signal: {stoch_signal.name}")
    print(f"      WAE Volume: {has_volume}")
    print()

# Now let's look at what the Stochastic signal logic actually does
print("=" * 80)
print("STOCHASTIC SIGNAL LOGIK PRÜFUNG")
print("=" * 80)

# Read the stochastic indicator code
print("\nAktuelle Stochastic get_signal Logik:")
print("-" * 80)

# Check how stochastic signal is calculated
stoch_file = Path(__file__).parent / 'indicators' / 'confirmations.py'
with open(stoch_file, 'r') as f:
    content = f.read()

# Find the Stochastic class
import re
stoch_class = re.search(r'class Stochastic.*?(?=class |\Z)', content, re.DOTALL)
if stoch_class:
    print(stoch_class.group()[:1500])
