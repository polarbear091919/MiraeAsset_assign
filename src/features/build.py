"""Feature engineering (Step 5).

Step 5 goal:
- Build a `features_daily` table derived from `prices_daily` + `macro_daily`.
- Keep the pipeline *logically connected*:
    Step 3 ingests raw data -> Step 4 validates -> Step 5 transforms to features -> Step 6 consumes features.

Design choices (practical + explainable):
- Features are computed on **daily** frequency.
- Macro series (e.g., GS10/GS1M/VIXCLS) are forward-filled onto the trading calendar.
  This mimics a realistic "last observation carried forward" (LOCF) data availability model.
- To avoid look-ahead bias, strategies should treat features at date *t* as information
  available at end-of-day *t* and trade on *t+1*. (Step 6 will implement the shift.)

This module is intentionally simple and deterministic (pandas/numpy only).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.db.store import SQLiteStore


@dataclass(frozen=True)
class FeatureConfig:
    """Configuration for feature computation."""

    # Momentum configs: lookback days and skip days (12-1 style momentum uses skip=21).
    momentum_lookbacks: Tuple[int, ...] = (126, 252)
    momentum_skip: int = 21

    # Volatility windows (trading days).
    vol_windows: Tuple[int, ...] = (20, 60)

    # Annualization factor for daily volatility.
    ann_factor: int = 252

    # Extra history buffer (calendar days) to safely compute rolling features.
    history_buffer_days: int = 400

    # Version tag written into DB for traceability.
    feature_version: str = "v1"


def _safe_to_datetime_index(date_str_index: Sequence[str]) -> pd.DatetimeIndex:
    return pd.to_datetime(pd.Index(date_str_index), errors="coerce")


def build_features_dataframe(
    store: SQLiteStore,
    tickers: List[str],
    macro_series: List[str],
    start: str,
    end: str,
    cfg: Optional[FeatureConfig],
    logger,
) -> pd.DataFrame:
    """Build a long-form features DataFrame for (ticker, date) within [start, end].

    Returns:
        DataFrame with columns:
          ticker, date, close, adj_close,
          ret_1d, logret_1d,
          vol_20, vol_60,
          mom_126_21, mom_252_21,
          term_spread, vix,
          feature_version, build_time
    """
    cfg = cfg or FeatureConfig()

    start_ts = pd.to_datetime(start)
    end_ts = pd.to_datetime(end)

    # Pull enough history so rolling features are well-defined near `start`.
    hist_start = (start_ts - pd.Timedelta(days=cfg.history_buffer_days)).strftime("%Y-%m-%d")

    prices = store.read_prices_daily(tickers=tickers, start=hist_start, end=end)
    if prices.empty:
        logger.warning("[features] prices_daily is empty for requested tickers/range.")
        return pd.DataFrame(columns=[
            "ticker",
            "date",
            "close",
            "adj_close",
            "ret_1d",
            "logret_1d",
            "vol_20",
            "vol_60",
            "mom_126_21",
            "mom_252_21",
            "term_spread",
            "vix",
            "feature_version",
            "build_time",
        ])

    prices = prices.copy()
    prices["date"] = pd.to_datetime(prices["date"])
    prices.sort_values(["ticker", "date"], inplace=True)

    # Wide price matrix for vectorized feature computation.
    px = prices.pivot(index="date", columns="ticker", values="adj_close").sort_index()
    close = prices.pivot(index="date", columns="ticker", values="close").reindex(px.index)

    # Returns
    ret_1d = px.pct_change()
    logret_1d = np.log(px / px.shift(1))

    # Volatility (annualized, using log returns)
    vol_feats: Dict[str, pd.DataFrame] = {}
    for w in cfg.vol_windows:
        v = logret_1d.rolling(window=w, min_periods=w).std() * np.sqrt(cfg.ann_factor)
        vol_feats[f"vol_{w}"] = v

    # Momentum (skip-window momentum)
    mom_feats: Dict[str, pd.DataFrame] = {}
    for lb in cfg.momentum_lookbacks:
        col = f"mom_{lb}_{cfg.momentum_skip}"
        mom_feats[col] = (px.shift(cfg.momentum_skip) / px.shift(lb) - 1.0)

    # Macro features: pull and forward-fill onto trading calendar.
    macro = store.read_macro_daily(series_ids=macro_series, start=hist_start, end=end)
    macro_pivot = pd.DataFrame(index=px.index)

    if not macro.empty:
        m = macro.copy()
        m["date"] = pd.to_datetime(m["date"])
        m.sort_values(["series_id", "date"], inplace=True)
        mp = m.pivot(index="date", columns="series_id", values="value").sort_index()
        # Align to trading dates and forward-fill (LOCF).
        macro_pivot = mp.reindex(px.index).ffill()

    # term_spread and vix are the only macro-derived features we hardcode (simple + explainable).
    term_spread = pd.Series(index=px.index, dtype=float)
    if "GS10" in macro_pivot.columns and "GS1M" in macro_pivot.columns:
        term_spread = macro_pivot["GS10"] - macro_pivot["GS1M"]

    vix = pd.Series(index=px.index, dtype=float)
    if "VIXCLS" in macro_pivot.columns:
        vix = macro_pivot["VIXCLS"]

    # Build long-form table (ticker, date) with all features.
    frames: List[pd.DataFrame] = []

    def _stack(name: str, df: pd.DataFrame) -> pd.DataFrame:
        # pandas>=2.1 introduces `future_stack=True` to silence the deprecation warning.
        # pandas>=2.2 raises error if dropna is specified with future_stack=True.
        try:
            stacked = df.stack(future_stack=True)
        except TypeError:
            stacked = df.stack(dropna=False)

        out = stacked.rename(name).reset_index()
        out.columns = ["date", "ticker", name]
        return out

    # Base columns
    base = _stack("adj_close", px).merge(_stack("close", close), on=["date", "ticker"], how="left")
    base = base.merge(_stack("ret_1d", ret_1d), on=["date", "ticker"], how="left")
    base = base.merge(_stack("logret_1d", logret_1d), on=["date", "ticker"], how="left")

    for name, df in vol_feats.items():
        base = base.merge(_stack(name, df), on=["date", "ticker"], how="left")

    for name, df in mom_feats.items():
        base = base.merge(_stack(name, df), on=["date", "ticker"], how="left")

    # Macro columns replicated across tickers via merge-on-date.
    macro_long = pd.DataFrame({
        "date": px.index,
        "term_spread": term_spread.values,
        "vix": vix.values,
    })
    base = base.merge(macro_long, on="date", how="left")

    # Filter to requested output range.
    base = base[(base["date"] >= start_ts) & (base["date"] <= end_ts)].copy()

    # Normalize types for DB.
    base["date"] = base["date"].dt.strftime("%Y-%m-%d")
    base["ticker"] = base["ticker"].astype(str)

    # Add metadata.
    base["feature_version"] = cfg.feature_version
    base["build_time"] = datetime.now(timezone.utc).isoformat()

    # Ensure all expected columns exist (even if some lookbacks removed).
    # This makes downstream code resilient.
    for col in [
        "vol_20",
        "vol_60",
        "mom_126_21",
        "mom_252_21",
    ]:
        if col not in base.columns:
            base[col] = np.nan

    # Column ordering
    cols = [
        "ticker",
        "date",
        "close",
        "adj_close",
        "ret_1d",
        "logret_1d",
        "vol_20",
        "vol_60",
        "mom_126_21",
        "mom_252_21",
        "term_spread",
        "vix",
        "feature_version",
        "build_time",
    ]
    base = base[cols]

    return base


def build_and_store_features(
    store: SQLiteStore,
    tickers: List[str],
    macro_series: List[str],
    start: str,
    end: str,
    logger,
    cfg: Optional[FeatureConfig] = None,
) -> Dict:
    """Compute features and upsert into `features_daily`.

    Returns a small summary dict suitable for saving under run artifacts.
    """
    cfg = cfg or FeatureConfig()
    logger.info(
        "[features] building features_daily (version=%s) for %d tickers (%s..%s)",
        cfg.feature_version,
        len(tickers),
        start,
        end,
    )

    df = build_features_dataframe(
        store=store,
        tickers=tickers,
        macro_series=macro_series,
        start=start,
        end=end,
        cfg=cfg,
        logger=logger,
    )

    if df.empty:
        logger.warning("[features] built features dataframe is empty; nothing to upsert.")
        return {
            "status": "no_data",
            "rows": 0,
            "min_date": None,
            "max_date": None,
            "feature_version": cfg.feature_version,
        }

    n = store.upsert_features_daily(df)
    logger.info("[features] upserted %d rows into features_daily.", n)

    return {
        "status": "ok",
        "rows": int(len(df)),
        "min_date": str(df["date"].min()),
        "max_date": str(df["date"].max()),
        "feature_version": cfg.feature_version,
        "tickers": tickers,
        "macro_series": macro_series,
    }
