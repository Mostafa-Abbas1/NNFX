"""
NNFX Backtesting Configuration
"""

# =============================================================================
# RISK MANAGEMENT
# =============================================================================
RISK_PER_TRADE = 0.02  # 2% risk per trade
SL_ATR_MULTIPLIER = 1.5  # Stop Loss = 1.5 x ATR
TP_ATR_MULTIPLIER = 1.0  # Take Profit = 1.0 x ATR
ATR_PERIOD = 14  # ATR calculation period

# =============================================================================
# TRADE MANAGEMENT
# =============================================================================
INITIAL_CAPITAL = 10000  # Starting capital
USE_TRAILING_STOP = True  # Move SL to breakeven after 1 ATR profit
TRAIL_AFTER_ATR = 1.0  # Trail after X ATR in profit

# =============================================================================
# CURRENCY PAIRS (28 pairs: 7 majors x 4 combinations + metals)
# =============================================================================
PAIRS = [
    # Major Pairs
    "EURUSD", "GBPUSD", "AUDUSD", "NZDUSD", "USDCAD", "USDCHF", "USDJPY",
    # Cross Pairs - EUR
    "EURGBP", "EURAUD", "EURNZD", "EURCAD", "EURCHF", "EURJPY",
    # Cross Pairs - GBP
    "GBPAUD", "GBPNZD", "GBPCAD", "GBPCHF", "GBPJPY",
    # Cross Pairs - AUD
    "AUDNZD", "AUDCAD", "AUDCHF", "AUDJPY",
    # Cross Pairs - NZD
    "NZDCAD", "NZDCHF", "NZDJPY",
    # Cross Pairs - CAD/CHF
    "CADCHF", "CADJPY", "CHFJPY",
    # Metals
    "XAUUSD", "XAGUSD"
]

# =============================================================================
# NNFX ALGORITHM COMPONENTS
# =============================================================================
# Each component can be swapped with different indicators

ALGORITHM = {
    "baseline": {
        "name": "kijun_sen",  # Default: Kijun-Sen
        "period": 26
    },
    "confirmation_1": {
        "name": "macd",  # Primary confirmation
        "params": {"fast": 12, "slow": 26, "signal": 9}
    },
    "confirmation_2": {
        "name": "rsi",  # Secondary confirmation
        "params": {"period": 14, "overbought": 70, "oversold": 30}
    },
    "volume": {
        "name": "wae",  # Waddah Attar Explosion
        "params": {}
    },
    "exit": {
        "name": "rex",  # Rex oscillator or similar
        "params": {}
    }
}

# =============================================================================
# BACKTEST SETTINGS
# =============================================================================
START_DATE = "2020-01-01"
END_DATE = "2024-12-31"
SPREAD_PIPS = 1.5  # Average spread in pips (for realistic simulation)

# =============================================================================
# OUTPUT SETTINGS
# =============================================================================
RESULTS_DIR = "results"
SAVE_TRADES = True  # Save individual trades to CSV
GENERATE_CHARTS = True  # Generate equity curve charts
