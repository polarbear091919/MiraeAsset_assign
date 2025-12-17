"""Backtest configuration dataclass."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BacktestConfig:
    """Backtest configuration.

    cost_bps / slippage_bps:
        fixed basis points applied to turnover.
    initial_capital:
        starting equity for equity curve.
    periods_per_year:
        trading days per year (used for annualization).
    """
    cost_bps: float = 5.0
    slippage_bps: float = 5.0
    initial_capital: float = 1_000_000.0
    periods_per_year: int = 252
