"""Cross-sectional Momentum strategy (Step 6).

Requirement: implement a factor/defensive long-only rule and **explicitly handle
overfitting risk** using time-splitting / walk-forward (as requested in assignment).

Strategy idea (simple + explainable):
  - Compute cross-sectional momentum scores per asset.
    We use classic "skip" momentum: mom_L_S = P(t-S) / P(t-L) - 1
    Example: 12-1 momentum uses L=252 trading days, S=21 trading days.
  - On each rebalance date, rank assets by momentum and hold top-K assets (equal weight).

Overfitting control (walk-forward):
  - We do NOT fit complex models.
  - We only choose from a **small, pre-declared grid** of parameters:
        momentum lookback in {126, 252}
        top_k in {1, 3}
  - Each calendar year Y in the backtest window:
        train = previous `train_years` years (Y-train_years ... Y-1)
        select best params based on train Sharpe
        apply those params to year Y (out-of-sample)

Look-ahead control:
  - We shift weights by 1 trading day so weights on date t use signals from t-1.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.config import SECTOR_ETFS, DEFAULT_MOMENTUM_TOPK_GRID, DEFAULT_MOMENTUM_TAU_GRID
from src.db.store import SQLiteStore


@dataclass(frozen=True)
class MomentumConfig:
    # Universe for ranking (sector ETFs by default)
    universe: Tuple[str, ...] = tuple(SECTOR_ETFS)

    # Candidate momentum columns (must exist in features_daily)
    momentum_cols: Tuple[str, ...] = ("mom_126_21", "mom_252_21")

    # Candidate top-K values
    topk_grid: Tuple[int, ...] = DEFAULT_MOMENTUM_TOPK_GRID

    # Candidate softmax tau values (0 = equal weight)
    tau_grid: Tuple[float, ...] = DEFAULT_MOMENTUM_TAU_GRID

    # Rebalance frequency: "D" (daily) or "M" (month-end)
    rebalance: str = "M"

    # Walk-forward training window
    train_years: int = 3

    # Default parameter used for warmup years (before first walk-forward year)
    default_mom_col: str = "mom_252_21"
    default_topk: int = 5
    default_tau: float = 2.0

    # Feature availability model: if True, momentum scores are not forward-filled.
    forward_fill_scores: bool = False


def _month_end_dates(dti: pd.DatetimeIndex) -> pd.DatetimeIndex:
    s = pd.Series(dti, index=dti)
    return pd.DatetimeIndex(s.groupby(dti.to_period("M")).max().values)


def _quarter_end_dates(dti: pd.DatetimeIndex) -> pd.DatetimeIndex:
    s = pd.Series(dti, index=dti)
    return pd.DatetimeIndex(s.groupby(dti.to_period("Q")).max().values)


def _compute_weights_from_scores(
    scores: pd.DataFrame,
    top_k: int,
    rebalance: str,
    softmax_tau: float = 0.0,
) -> pd.DataFrame:
    """Compute effective (trade-date) weights from score matrix.

    Args:
        scores: index=date (DatetimeIndex), columns=tickers, values=score at EOD(date)
        top_k: number of assets to hold
        rebalance: "D", "M", or "Q"

    Returns:
        weights_eff: index=date, columns=tickers
            weights at date t are based on score at t-1 (shifted).
    """
    if scores.empty:
        return scores.copy()

    scores = scores.sort_index()
    tickers = list(scores.columns)

    if rebalance not in ("D", "M", "Q"):
        raise ValueError("rebalance must be 'D', 'M', or 'Q'")

    if rebalance == "D":
        rebalance_dates = scores.index
    elif rebalance == "Q":
        rebalance_dates = _quarter_end_dates(scores.index)
    else:
        rebalance_dates = _month_end_dates(scores.index)

    # Signal weights at rebalance dates; NaN elsewhere then ffill.
    w_signal = pd.DataFrame(index=scores.index, columns=tickers, dtype=float)
    w_signal.loc[:, :] = np.nan

    for d in rebalance_dates:
        row = scores.loc[d]
        row = row.replace([np.inf, -np.inf], np.nan).dropna()
        if row.empty:
            w = pd.Series(0.0, index=tickers)
        else:
            top = row.sort_values(ascending=False).head(top_k)
            w = pd.Series(0.0, index=tickers)
            if len(top) > 0:
                if softmax_tau > 0:
                    # Softmax weighting
                    exp_scores = np.exp(top.values * softmax_tau)
                    w.loc[top.index] = exp_scores / exp_scores.sum()
                else:
                    # Equal weight
                    w.loc[top.index] = 1.0 / float(len(top))
        w_signal.loc[d] = w.values

    w_signal = w_signal.ffill().fillna(0.0)

    # Effective weights: trade on t based on signal from t-1.
    w_eff = w_signal.shift(1).fillna(0.0)

    return w_eff


def _portfolio_returns(weights_eff: pd.DataFrame, returns: pd.DataFrame) -> pd.Series:
    """Compute daily portfolio returns (no costs)."""
    idx = weights_eff.index.intersection(returns.index)
    if idx.empty:
        return pd.Series(dtype=float)

    w = weights_eff.reindex(idx).fillna(0.0)
    r = returns.reindex(idx).fillna(0.0)
    return (w * r).sum(axis=1)


def _sharpe(daily_returns: pd.Series, ann_factor: int = 252) -> float:
    if daily_returns.empty:
        return float("nan")
    mu = float(daily_returns.mean())
    sd = float(daily_returns.std())
    if sd == 0.0 or np.isnan(sd):
        return float("-inf")
    return mu / sd * np.sqrt(ann_factor)


def generate_momentum_weights_walkforward(
    store: SQLiteStore,
    start: str,
    end: str,
    cfg: Optional[MomentumConfig],
    logger,
) -> Tuple[pd.DataFrame, Dict]:
    """Generate momentum weights with year-by-year walk-forward parameter selection."""
    cfg = cfg or MomentumConfig()
    strategy_id = "momentum_walkforward_v1"

    universe = [t.strip().upper() for t in cfg.universe if t.strip()]
    if len(universe) < 2:
        raise ValueError("Momentum universe must contain at least 2 tickers.")

    # --- Read prices to define a robust calendar (intersection across universe). ---
    prices = store.read_prices_daily(universe, start=start, end=end)
    if prices.empty:
        logger.warning("[strategy:%s] prices missing; cannot generate weights.", strategy_id)
        return pd.DataFrame(columns=["strategy_id", "date", "ticker", "weight", "score", "signal", "generated_at"]), {
            "status": "no_prices",
            "strategy_id": strategy_id,
            "config": asdict(cfg),
        }

    prices["date"] = pd.to_datetime(prices["date"])
    px = prices.pivot(index="date", columns="ticker", values="adj_close").sort_index().reindex(columns=universe)

    # Require all tickers to exist on a trade date (simple + avoids missing-return edge cases).
    px = px.dropna(axis=0, how="any")
    if px.empty:
        logger.warning("[strategy:%s] no common dates across universe; cannot generate weights.", strategy_id)
        return pd.DataFrame(columns=["strategy_id", "date", "ticker", "weight", "score", "signal", "generated_at"]), {
            "status": "no_overlap",
            "strategy_id": strategy_id,
            "config": asdict(cfg),
        }

    trade_index = px.index
    returns = px.pct_change().reindex(trade_index).fillna(0.0)

    # --- Read features for momentum scores. ---
    feat = store.read_features_daily(universe, start=start, end=end)
    if feat.empty:
        logger.warning("[strategy:%s] features missing; run Step 5 first.", strategy_id)
        return pd.DataFrame(columns=["strategy_id", "date", "ticker", "weight", "score", "signal", "generated_at"]), {
            "status": "no_features",
            "strategy_id": strategy_id,
            "config": asdict(cfg),
        }

    feat["date"] = pd.to_datetime(feat["date"])
    feat = feat.sort_values(["date", "ticker"])

    # Pre-pivot all candidate score matrices (aligned to trade calendar).
    # Candidate key: (mom_col, top_k, tau)
    score_mats: Dict[Tuple[str, int, float], pd.DataFrame] = {}
    weight_mats: Dict[Tuple[str, int, float], pd.DataFrame] = {}
    portret: Dict[Tuple[str, int, float], pd.Series] = {}

    for mom_col in cfg.momentum_cols:
        if mom_col not in feat.columns:
            logger.warning("[strategy:%s] missing feature column: %s (skip candidate)", strategy_id, mom_col)
            continue

        scores = feat.pivot(index="date", columns="ticker", values=mom_col).reindex(trade_index).reindex(columns=universe)
        if cfg.forward_fill_scores:
            scores = scores.ffill()

        for top_k in cfg.topk_grid:
            for tau in cfg.tau_grid:
                cand = (mom_col, int(top_k), float(tau))
                w_eff = _compute_weights_from_scores(scores=scores, top_k=int(top_k), rebalance=cfg.rebalance, softmax_tau=float(tau))
                pr = _portfolio_returns(w_eff, returns)
                score_mats[cand] = scores
                weight_mats[cand] = w_eff
                portret[cand] = pr

    if not weight_mats:
        logger.warning("[strategy:%s] no valid candidates (check features availability).", strategy_id)
        return pd.DataFrame(columns=["strategy_id", "date", "ticker", "weight", "score", "signal", "generated_at"]), {
            "status": "no_candidates",
            "strategy_id": strategy_id,
            "config": asdict(cfg),
        }

    # --- Walk-forward parameter selection per calendar year. ---
    years = sorted(trade_index.year.unique())
    if not years:
        return pd.DataFrame(columns=["strategy_id", "date", "ticker", "weight", "score", "signal", "generated_at"]), {
            "status": "no_years",
            "strategy_id": strategy_id,
            "config": asdict(cfg),
        }

    first_year = int(min(years))
    last_year = int(max(years))
    first_test_year = first_year + int(cfg.train_years)

    default_cand = (cfg.default_mom_col, int(cfg.default_topk), float(cfg.default_tau))
    if default_cand not in weight_mats:
        default_cand = list(weight_mats.keys())[0]

    selection: Dict[int, Tuple[str, int, float]] = {}
    selection_detail: List[Dict] = []

    for y in years:
        y = int(y)
        if y < first_test_year:
            selection[y] = default_cand
            selection_detail.append({
                "year": y,
                "mode": "warmup_default",
                "selected": {"mom_col": selection[y][0], "top_k": selection[y][1], "tau": selection[y][2]},
            })
            continue

        train_start = pd.Timestamp(year=y - int(cfg.train_years), month=1, day=1)
        train_end = pd.Timestamp(year=y - 1, month=12, day=31)

        train_mask = (trade_index >= train_start) & (trade_index <= train_end)
        if train_mask.sum() < 60:
            selection[y] = default_cand
            selection_detail.append({
                "year": y,
                "mode": "insufficient_train_default",
                "train_start": str(train_start.date()),
                "train_end": str(train_end.date()),
                "selected": {"mom_col": selection[y][0], "top_k": selection[y][1], "tau": selection[y][2]},
            })
            continue

        # Evaluate candidates on training window only.
        cand_scores = []
        for cand, pr in portret.items():
            sharpe = _sharpe(pr.loc[train_mask])
            cand_scores.append((cand, sharpe))

        cand_scores.sort(key=lambda x: x[1], reverse=True)
        best_cand, best_sh = cand_scores[0]

        selection[y] = best_cand
        selection_detail.append({
            "year": y,
            "mode": "walkforward",
            "train_start": str(train_start.date()),
            "train_end": str(train_end.date()),
            "selected": {"mom_col": best_cand[0], "top_k": best_cand[1], "tau": best_cand[2]},
            "train_sharpe": float(best_sh),
            "candidates": [
                {"mom_col": c[0][0], "top_k": c[0][1], "tau": c[0][2], "train_sharpe": float(c[1])}
                for c in cand_scores
            ],
        })

    # --- Build final weights by stitching year-by-year selections. ---
    w_final = pd.DataFrame(index=trade_index, columns=universe, dtype=float)
    w_final.loc[:, :] = 0.0

    score_final = pd.DataFrame(index=trade_index, columns=universe, dtype=float)
    score_final.loc[:, :] = np.nan

    for y in years:
        y = int(y)
        cand = selection.get(y, default_cand)
        mask = (trade_index.year == y)
        w_final.loc[mask] = weight_mats[cand].loc[mask].values

        # Effective score for same trade-date convention: use t-1 score.
        s_eff = score_mats[cand].shift(1)
        score_final.loc[mask] = s_eff.loc[mask].values

    generated_at = datetime.now(timezone.utc).isoformat()

    weights_long = w_final.stack().rename("weight").reset_index()
    weights_long.columns = ["date", "ticker", "weight"]

    score_long = score_final.stack().rename("score").reset_index()
    score_long.columns = ["date", "ticker", "score"]

    weights_long = weights_long.merge(score_long, on=["date", "ticker"], how="left")
    weights_long["strategy_id"] = strategy_id
    weights_long["signal"] = np.where(weights_long["weight"] > 0, "in_portfolio", "out")
    weights_long["generated_at"] = generated_at
    weights_long["date"] = pd.to_datetime(weights_long["date"]).dt.strftime("%Y-%m-%d")

    # Persist to DB
    store.upsert_strategy_weights_daily(weights_long)

    summary = {
        "status": "ok",
        "strategy_id": strategy_id,
        "config": asdict(cfg),
        "rows": int(len(weights_long)),
        "min_date": str(weights_long["date"].min()),
        "max_date": str(weights_long["date"].max()),
        "n_trade_dates": int(len(trade_index)),
        "year_selection": selection_detail,
    }
    return weights_long, summary
