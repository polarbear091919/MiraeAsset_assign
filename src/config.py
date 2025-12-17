"""Project-level configuration.

Keep defaults:
- conservative (small, explainable)
- reproducible (explicit lists, no hidden magic)
- compatible with the assignment's "process-first" evaluation
"""

from __future__ import annotations

from typing import List, Tuple


# -----------------------------
# Data ingestion defaults
# -----------------------------

# Default tickers used for Step 3+.
# - SPY: benchmark (S&P 500)
# - Sector ETFs: investment universe for cross-sectional momentum
DEFAULT_TICKERS: List[str] = [
    "SPY",  # S&P 500 (benchmark)
    "XLB",  # Materials
    "XLE",  # Energy
    "XLF",  # Financials
    "XLI",  # Industrials
    "XLK",  # Technology
    "XLP",  # Consumer Staples
    "XLU",  # Utilities
    "XLV",  # Health Care
    "XLY",  # Consumer Discretionary
]

# Sector ETFs only (excluding SPY benchmark)
SECTOR_ETFS: List[str] = [
    "XLB",  # Materials
    "XLE",  # Energy
    "XLF",  # Financials
    "XLI",  # Industrials
    "XLK",  # Technology
    "XLP",  # Consumer Staples
    "XLU",  # Utilities
    "XLV",  # Health Care
    "XLY",  # Consumer Discretionary
]

# Default macro series (FRED).
# - GS10: 10-year treasury constant maturity rate
# - GS1M: 1-month treasury constant maturity rate
# - VIXCLS: CBOE Volatility Index (VIX) (close)
DEFAULT_MACRO_SERIES: List[str] = [
    "GS10",
    "GS1M",
    "VIXCLS",
]


# -----------------------------
# Step 6 strategy defaults
# -----------------------------

# Momentum defaults (use sector ETFs only, excluding SPY benchmark)
DEFAULT_MOMENTUM_UNIVERSE: Tuple[str, ...] = tuple(SECTOR_ETFS)
DEFAULT_MOMENTUM_COLS: Tuple[str, ...] = ("mom_126_21", "mom_252_21")
DEFAULT_MOMENTUM_TOPK_GRID: Tuple[int, ...] = (5,)  # Fixed to 5 for diversification
DEFAULT_MOMENTUM_TAU_GRID: Tuple[float, ...] = (2.0,)  # Softmax tau fixed at 2.0 (grid search showed overfitting)
DEFAULT_MOMENTUM_REBALANCE: str = "M"  # "D" (daily), "M" (month-end), "Q" (quarter-end)
DEFAULT_WALKFORWARD_TRAIN_YEARS: int = 3


# -----------------------------
# Vendor symbol helpers
# -----------------------------

def stooq_symbol(ticker: str) -> str:
    """Convert a standard US ticker to a Stooq symbol.

    Stooq uses a convention like `spy.us`, `ief.us`.

    Notes:
        - This helper is intentionally simple. If you later ingest non-US assets,
          add a mapping table instead of guessing.
    """
    t = ticker.strip().lower()
    # If user already passed `xxx.us`, keep as-is.
    if t.endswith(".us"):
        return t
    return f"{t}.us"
