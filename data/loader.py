"""
Data Loader Module - Loads and preprocesses CSV data for backtesting
"""

import pandas as pd
from pathlib import Path
from typing import Dict, Optional
import config


def load_pair(filepath: str) -> pd.DataFrame:
    """
    Load a single currency pair from CSV file.

    Supports two formats:
    1. Tab-separated without header: datetime, open, high, low, close, volume
    2. CSV with header: Date, Open, High, Low, Close, Volume

    Returns DataFrame with columns: open, high, low, close, volume
    """
    # First, detect the format by reading the first line
    with open(filepath, 'r') as f:
        first_line = f.readline()

    # Check if it's tab-separated (no header) or comma-separated (with header)
    if '\t' in first_line and not any(h in first_line.lower() for h in ['date', 'open', 'high']):
        # Tab-separated without header (your format)
        df = pd.read_csv(
            filepath,
            sep='\t',
            header=None,
            names=['datetime', 'open', 'high', 'low', 'close', 'volume']
        )
        df['date'] = pd.to_datetime(df['datetime'])
        df.drop('datetime', axis=1, inplace=True)
    else:
        # Standard CSV with header
        df = pd.read_csv(filepath)
        df.columns = df.columns.str.strip().str.lower()

        # Find date column
        date_col = None
        for col in ['date', 'time', 'datetime', 'date/time', 'timestamp']:
            if col in df.columns:
                date_col = col
                break
        if date_col is None:
            date_col = df.columns[0]

        df['date'] = pd.to_datetime(df[date_col])

        # Rename OHLC columns
        rename_map = {}
        for std_name, variants in {
            'open': ['open', 'o', 'first'],
            'high': ['high', 'h', 'max'],
            'low': ['low', 'l', 'min'],
            'close': ['close', 'c', 'last', 'price'],
            'volume': ['volume', 'vol', 'v', 'tick_volume']
        }.items():
            for variant in variants:
                if variant in df.columns and std_name not in df.columns:
                    rename_map[variant] = std_name
                    break
        df.rename(columns=rename_map, inplace=True)

    df.set_index('date', inplace=True)

    # Ensure required columns exist
    required = ['open', 'high', 'low', 'close']
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col} in {filepath}")

    # Add volume if missing
    if 'volume' not in df.columns:
        df['volume'] = 0

    # Keep only needed columns
    df = df[['open', 'high', 'low', 'close', 'volume']].copy()

    # Sort by date
    df.sort_index(inplace=True)

    # Remove duplicates
    df = df[~df.index.duplicated(keep='first')]

    # Remove weekend candles (Saturday=5, Sunday=6)
    # Weekend candles have tiny ranges and distort ATR/indicators
    df = df[df.index.dayofweek < 5]

    return df


def load_all_pairs(data_dir: str = "data") -> Dict[str, pd.DataFrame]:
    """
    Load all CSV files from the data directory.

    Returns dict: {pair_name: DataFrame}
    """
    data_path = Path(data_dir)
    pairs_data = {}

    for csv_file in data_path.glob("*.csv"):
        pair_name = csv_file.stem.upper()
        # Clean up pair name (remove timeframe suffixes like 1440, _D1, _from2010, etc.)
        import re
        # Remove 1440 (daily timeframe in minutes), 14401, etc.
        pair_name = re.sub(r'1440\d*', '', pair_name)
        # Remove _fromYYYY suffixes
        pair_name = re.sub(r'_FROM\d{4}', '', pair_name)
        # Remove other common suffixes
        for suffix in ['_D1', '_DAILY', '_1D', '-D1', '-DAILY', '_']:
            pair_name = pair_name.replace(suffix, '')

        try:
            df = load_pair(str(csv_file))
            pairs_data[pair_name] = df
            print(f"Loaded {pair_name}: {len(df)} candles ({df.index[0].date()} to {df.index[-1].date()})")
        except Exception as e:
            print(f"Error loading {csv_file.name}: {e}")

    return pairs_data


def filter_date_range(
    df: pd.DataFrame,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None
) -> pd.DataFrame:
    """Filter DataFrame to date range."""
    if start_date:
        df = df[df.index >= start_date]
    if end_date:
        df = df[df.index <= end_date]
    return df


def validate_data(pairs_data: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """
    Validate and align data across all pairs.
    Returns only pairs with sufficient data.
    """
    valid_pairs = {}
    min_candles = 100  # Minimum candles required

    for pair, df in pairs_data.items():
        if len(df) < min_candles:
            print(f"Skipping {pair}: Only {len(df)} candles (minimum: {min_candles})")
            continue

        # Check for gaps (more than 5 days between candles on weekdays)
        # This is just a warning, not a rejection
        gaps = df.index.to_series().diff()
        large_gaps = gaps[gaps > pd.Timedelta(days=5)]
        if len(large_gaps) > 0:
            print(f"Warning: {pair} has {len(large_gaps)} gaps > 5 days")

        valid_pairs[pair] = df

    return valid_pairs


if __name__ == "__main__":
    # Test loading
    print("Testing data loader...")
    pairs = load_all_pairs()
    print(f"\nLoaded {len(pairs)} pairs successfully")
