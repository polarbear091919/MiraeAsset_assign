"""Backtest metrics utilities.

We keep metrics minimal and explicitly defined to avoid ambiguity.

Required by assignment report:
- cumulative return
- annual return / Sharpe / MDD
- turnover

We report all on *net* performance by default, but keep gross in the daily table.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from .config import BacktestConfig


def compute_drawdown(equity: pd.Series) -> pd.Series:
    """Compute drawdown series from equity curve."""
    if equity.empty:
        return pd.Series(dtype=float)
    running_max = equity.cummax()
    dd = equity / running_max - 1.0
    return dd


def compute_mdd(drawdown: pd.Series) -> float:
    """Maximum drawdown (most negative drawdown)."""
    if drawdown.empty:
        return float("nan")
    return float(drawdown.min())


def compute_cagr(equity: pd.Series, periods_per_year: int = 252) -> float:
    """Compound annual growth rate from equity curve."""
    if equity.empty:
        return float("nan")
    n = len(equity)
    if n <= 1:
        return float("nan")
    start_val = float(equity.iloc[0])
    end_val = float(equity.iloc[-1])
    if start_val <= 0:
        return float("nan")
    years = n / float(periods_per_year)
    if years <= 0:
        return float("nan")
    return (end_val / start_val) ** (1.0 / years) - 1.0


def compute_sharpe(returns: pd.Series, periods_per_year: int = 252) -> float:
    """Annualized Sharpe ratio (rf=0)."""
    if returns.empty:
        return float("nan")
    mu = float(returns.mean())
    sig = float(returns.std(ddof=1))
    if sig <= 0:
        return float("nan")
    return (mu / sig) * np.sqrt(periods_per_year)


def compute_benchmark_relative_metrics(
    strategy_returns: pd.Series,
    benchmark_returns: pd.Series,
    periods_per_year: int = 252,
) -> Dict[str, float]:
    """Compute benchmark-relative metrics: excess return, information ratio, beta, alpha."""
    idx = strategy_returns.index.intersection(benchmark_returns.index)
    if len(idx) < 2:
        return {"excess_cagr": float("nan"), "information_ratio": float("nan"), "beta": float("nan"), "alpha": float("nan")}

    strat = strategy_returns.reindex(idx).fillna(0.0)
    bench = benchmark_returns.reindex(idx).fillna(0.0)
    excess = strat - bench

    # Excess CAGR
    excess_equity = (1 + excess).cumprod()
    excess_cagr = compute_cagr(excess_equity, periods_per_year)

    # Information Ratio
    ir = compute_sharpe(excess, periods_per_year)

    # Beta & Alpha (CAPM)
    cov = np.cov(strat, bench)
    var_bench = cov[1, 1]
    beta = cov[0, 1] / var_bench if var_bench > 0 else float("nan")
    alpha = (strat.mean() - beta * bench.mean()) * periods_per_year if not np.isnan(beta) else float("nan")

    return {"excess_cagr": excess_cagr, "information_ratio": ir, "beta": beta, "alpha": alpha}


def compute_strategy_metrics(bt_daily: pd.DataFrame, cfg: BacktestConfig) -> Dict[str, float]:
    """Compute summary metrics for a strategy backtest daily table."""
    if bt_daily.empty:
        return {
            "cumulative_return_net": float("nan"),
            "cagr_net": float("nan"),
            "sharpe_net": float("nan"),
            "mdd_net": float("nan"),
            "avg_daily_turnover": float("nan"),
            "annualized_turnover": float("nan"),
            "total_turnover": float("nan"),
            "total_cost": float("nan"),
            "avg_daily_cost": float("nan"),
        }

    net = bt_daily["net_return"].dropna()
    equity_net = bt_daily["equity_net"].dropna()
    dd_net = bt_daily["drawdown_net"].dropna()
    turnover = bt_daily["turnover"].fillna(0.0)
    total_cost = bt_daily["total_cost"].fillna(0.0)

    cumulative_return_net = float(equity_net.iloc[-1] / equity_net.iloc[0] - 1.0) if len(equity_net) > 1 else float("nan")
    cagr_net = compute_cagr(equity_net, periods_per_year=cfg.periods_per_year)
    sharpe_net = compute_sharpe(net, periods_per_year=cfg.periods_per_year)
    mdd_net = compute_mdd(dd_net)

    avg_daily_turnover = float(turnover.mean())
    annualized_turnover = float(turnover.mean() * cfg.periods_per_year)
    total_turnover = float(turnover.sum())

    total_cost_sum = float(total_cost.sum())
    avg_daily_cost = float(total_cost.mean())

    return {
        "cumulative_return_net": cumulative_return_net,
        "cagr_net": cagr_net,
        "sharpe_net": sharpe_net,
        "mdd_net": mdd_net,
        "avg_daily_turnover": avg_daily_turnover,
        "annualized_turnover": annualized_turnover,
        "total_turnover": total_turnover,
        "total_cost": total_cost_sum,
        "avg_daily_cost": avg_daily_cost,
        "cost_bps": float(cfg.cost_bps),
        "slippage_bps": float(cfg.slippage_bps),
    }
