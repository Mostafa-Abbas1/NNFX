"""
NNFX Daily Backtesting Configuration - Standard NNFX Rules
"""


class DailyConfig:
    """All NNFX standard parameters in one place"""

    # Risk Management
    INITIAL_CAPITAL = 10_000
    RISK_PER_TRADE = 0.02          # 2% risk per trade
    RISK_CORRELATED = 0.01         # 1% if correlated pair already open

    # ATR
    ATR_PERIOD = 14

    # Stop Loss / Take Profit
    SL_ATR = 1.5                   # SL = 1.5 x ATR
    TP_ATR = 1.0                   # TP = 1.0 x ATR

    # Baseline Distance Filter
    MAX_BASELINE_DISTANCE_ATR = 1.0  # Max 1x ATR from baseline

    # Trade Management
    PARTIAL_CLOSE_PCT = 0.50       # Close 50% at TP
    TRAILING_ACTIVATE_ATR = 2.0    # Trailing after 2x ATR profit

    # One-Candle-Rule
    ONE_CANDLE_RULE = True         # Allow 1 candle wait for C2/Volume

    # 28 Forex Pairs
    PAIRS = [
        "EURUSD", "GBPUSD", "AUDUSD", "NZDUSD", "USDCAD", "USDCHF", "USDJPY",
        "EURGBP", "EURAUD", "EURNZD", "EURCAD", "EURCHF", "EURJPY",
        "GBPAUD", "GBPNZD", "GBPCAD", "GBPCHF", "GBPJPY",
        "AUDNZD", "AUDCAD", "AUDCHF", "AUDJPY",
        "NZDCAD", "NZDCHF", "NZDJPY",
        "CADCHF", "CADJPY", "CHFJPY",
    ]

    # Spread
    SPREAD_PIPS = 1.5

    @staticmethod
    def get_currencies(pair: str):
        """Extract two currencies from pair name"""
        return pair[:3], pair[3:]

    @staticmethod
    def are_correlated(pair1: str, pair2: str) -> bool:
        """Check if two pairs share a currency"""
        c1 = {pair1[:3], pair1[3:]}
        c2 = {pair2[:3], pair2[3:]}
        return bool(c1 & c2)
