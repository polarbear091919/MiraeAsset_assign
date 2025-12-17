"""Backtest engine (Step 7).

Assignment requirement (C):
- daily backtest (simple is fine)
- include transaction cost / slippage (fixed bps)
- report metrics: cumulative return, annual return/Sharpe/MDD, turnover

Design goals:
- Deterministic, vectorized backtest (reproducible).
- Explicit alignment between weights and returns.
- No look-ahead: strategy weights are assumed to be *effective trade-date weights*
  already shifted by 1 day during Step 6. (i.e., weights on date t are computed
  using information available at t-1 EOD.)

Inputs:
- prices_daily (from Step 3) via SQLiteStore
- strategy_weights_daily (from Step 6) via SQLiteStore

Outputs:
- Per-strategy daily backtest dataframe
- Per-strategy trades dataframe (weight changes)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import BacktestConfig
from .metrics import compute_drawdown, compute_strategy_metrics, compute_benchmark_relative_metrics, compute_cagr, compute_sharpe, compute_mdd
from src.db.store import SQLiteStore


def _pivot_prices(prices_long: pd.DataFrame) -> pd.DataFrame:
    """prices_long -> wide adj_close matrix (date x ticker)."""
    if prices_long.empty:
        return pd.DataFrame()

    df = prices_long.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["date", "ticker"])

    # Prefer adj_close if present; fallback to close.
    price_col = "adj_close" if "adj_close" in df.columns else "close"
    wide = df.pivot(index="date", columns="ticker", values=price_col).sort_index()
    return wide


def _pivot_weights(weights_long: pd.DataFrame) -> pd.DataFrame:
    """weights_long -> wide weight matrix (date x ticker). Missing treated as 0."""
    if weights_long.empty:
        return pd.DataFrame()

    df = weights_long.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["date", "ticker"])
    wide = df.pivot(index="date", columns="ticker", values="weight").sort_index()
    wide = wide.fillna(0.0)
    return wide


def run_backtest_for_strategy(
    store: SQLiteStore,
    strategy_id: str,
    start: str,
    end: str,
    cfg: BacktestConfig,
    logger,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, float]]:
    """Run daily backtest for one strategy.

    Returns:
        bt_daily: index=date, columns include gross/net returns, turnover, costs, equity, drawdown
        trades_long: long-format weight changes (date, ticker, d_weight)
        metrics: summary dict (Sharpe, CAGR, MDD, turnover...)
    """
    # 1) Load weights
    w_long = store.read_strategy_weights_daily(strategy_id=strategy_id, start=start, end=end)
    if w_long.empty:
        logger.warning("[backtest:%s] No weights found in DB.", strategy_id)
        return (
            pd.DataFrame(),
            pd.DataFrame(columns=["date", "ticker", "d_weight"]),
            {"status": "no_weights"},
        )

    tickers = sorted(w_long["ticker"].dropna().unique().tolist())

    # 2) Load prices for the required tickers
    p_long = store.read_prices_daily(tickers=tickers, start=start, end=end)
    if p_long.empty:
        logger.warning("[backtest:%s] No prices found in DB for tickers=%s", strategy_id, tickers)
        return (
            pd.DataFrame(),
            pd.DataFrame(columns=["date", "ticker", "d_weight"]),
            {"status": "no_prices"},
        )

    prices = _pivot_prices(p_long)
    if prices.empty:
        return (
            pd.DataFrame(),
            pd.DataFrame(columns=["date", "ticker", "d_weight"]),
            {"status": "no_prices"},
        )

    # 3) Returns (close-to-close)
    rets = prices.pct_change()
    rets = rets.replace([np.inf, -np.inf], np.nan)

    # 4) Weights matrix aligned to return dates
    weights = _pivot_weights(w_long)
    # Expand to include all tickers present in price matrix.
    weights = weights.reindex(columns=prices.columns, fill_value=0.0)

    # Align on the same date index as returns
    weights = weights.reindex(rets.index).ffill().fillna(0.0)

    # Remove the first day where returns are NaN for all assets
    rets = rets.dropna(how="all")
    weights = weights.reindex(rets.index).fillna(0.0)

    if rets.empty:
        logger.warning("[backtest:%s] No valid return rows after alignment.", strategy_id)
        return (
            pd.DataFrame(),
            pd.DataFrame(columns=["date", "ticker", "d_weight"]),
            {"status": "no_returns"},
        )

    # 5) Portfolio returns
    gross_ret = (weights * rets).sum(axis=1)

    # 6) Turnover (include cash so sum(weights) changes are captured)
    cash_w = 1.0 - weights.sum(axis=1)
    w_prev = weights.shift(1)
    cash_prev = cash_w.shift(1)

    dw = weights - w_prev
    dcash = cash_w - cash_prev
    turnover = 0.5 * (dw.abs().sum(axis=1) + dcash.abs())
    turnover = turnover.fillna(0.0)

    # 7) Costs and slippage (fixed bps applied to turnover)
    cost = turnover * (float(cfg.cost_bps) / 10_000.0)
    slippage = turnover * (float(cfg.slippage_bps) / 10_000.0)
    total_cost = cost + slippage

    net_ret = gross_ret - total_cost

    # 8) Equity curves
    equity_gross = float(cfg.initial_capital) * (1.0 + gross_ret).cumprod()
    equity_net = float(cfg.initial_capital) * (1.0 + net_ret).cumprod()

    dd_net = compute_drawdown(equity_net)

    bt = pd.DataFrame(
        {
            "gross_return": gross_ret,
            "net_return": net_ret,
            "turnover": turnover,
            "cost": cost,
            "slippage": slippage,
            "total_cost": total_cost,
            "equity_gross": equity_gross,
            "equity_net": equity_net,
            "drawdown_net": dd_net,
        },
        index=rets.index,
    )
    bt.index.name = "date"

    # 9) Trades dataframe (weight changes)
    trades = dw.copy()
    trades.index.name = "date"
    trades_long = (
        trades.reset_index()
        .melt(id_vars=["date"], var_name="ticker", value_name="d_weight")
        .sort_values(["date", "ticker"])
    )

    metrics = compute_strategy_metrics(bt_daily=bt, cfg=cfg)
    metrics["status"] = "ok"
    metrics["strategy_id"] = strategy_id
    metrics["n_days"] = int(len(bt))

    return bt, trades_long, metrics


def run_backtests(
    store: SQLiteStore,
    strategy_ids: List[str],
    start: str,
    end: str,
    cfg: BacktestConfig,
    logger,
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame], Dict[str, Dict[str, float]]]:
    """Run backtests for multiple strategies."""
    bt_map: Dict[str, pd.DataFrame] = {}
    trades_map: Dict[str, pd.DataFrame] = {}
    metrics_map: Dict[str, Dict[str, float]] = {}

    for sid in strategy_ids:
        bt, trades, metrics = run_backtest_for_strategy(
            store=store,
            strategy_id=sid,
            start=start,
            end=end,
            cfg=cfg,
            logger=logger,
        )
        bt_map[sid] = bt
        trades_map[sid] = trades
        metrics_map[sid] = metrics

    return bt_map, trades_map, metrics_map


def compute_benchmark(
    store: SQLiteStore,
    benchmark_ticker: str,
    start: str,
    end: str,
    cfg: BacktestConfig,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Compute benchmark (buy-and-hold) performance."""
    p_long = store.read_prices_daily(tickers=[benchmark_ticker], start=start, end=end)
    if p_long.empty:
        return pd.DataFrame(), {}

    prices = _pivot_prices(p_long)
    if prices.empty or benchmark_ticker not in prices.columns:
        return pd.DataFrame(), {}

    px = prices[benchmark_ticker].dropna()
    rets = px.pct_change().dropna()

    equity = float(cfg.initial_capital) * (1 + rets).cumprod()
    dd = compute_drawdown(equity)

    bt = pd.DataFrame({"return": rets, "equity": equity, "drawdown": dd}, index=rets.index)
    bt.index.name = "date"

    metrics = {
        "cumulative_return": float(equity.iloc[-1] / equity.iloc[0] - 1) if len(equity) > 1 else float("nan"),
        "cagr": compute_cagr(equity, cfg.periods_per_year),
        "sharpe": compute_sharpe(rets, cfg.periods_per_year),
        "mdd": compute_mdd(dd),
        "ticker": benchmark_ticker,
    }
    return bt, metrics
