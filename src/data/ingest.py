"""Ingestion orchestration.

Step 3 target:
- Pull from 2 sources (prices + macro)
- Persist to SQLite using schema keys
- (Optional) when `--update` is set, do incremental windows using load_state

We keep this module strategy/backtest agnostic.
"""

from __future__ import annotations

from datetime import datetime
from typing import Dict, List, Optional

import pandas as pd

from src.db.store import SQLiteStore
from src.data.sources import fetch_macro_fred, fetch_prices_yahoo


def _next_day(date_str: str) -> str:
    dt = pd.to_datetime(date_str) + pd.Timedelta(days=1)
    return dt.strftime("%Y-%m-%d")


def ingest_prices_and_macro(
    store: SQLiteStore,
    tickers: List[str],
    macro_series: List[str],
    start: str,
    end: str,
    update: bool,
    logger,
) -> Dict:
    """Ingest prices + macro data.

    Args:
        store: SQLiteStore instance
        tickers: list of tickers (e.g., ["SPY", "IEF"])
        macro_series: list of FRED series ids (e.g., ["GS10", "GS1M", "VIXCLS"])
        start/end: date strings YYYY-MM-DD
        update: if True, fetch only new dates based on `load_state`
        logger: standard python logger

    Returns:
        summary dict (serializable)
    """
    summary: Dict = {
        "start": start,
        "end": end,
        "update": update,
        "prices": {"by_ticker": {}, "total_rows": 0, "source": "yahoo"},
        "macro": {"by_series": {}, "total_rows": 0, "source": "fred"},
    }

    if not update:
        logger.info("--update not set: skipping network ingestion (using existing DB only).")
        summary["skipped"] = True
        return summary

    # --- Security master ---
    try:
        store.upsert_security_master(tickers=tickers, source="yahoo")
    except Exception as e:
        logger.warning("security_master upsert failed (non-fatal for Step1~3): %s", str(e))

    # --- Prices ingestion (per ticker for correct incremental windows) ---
    for t in tickers:
        state_key = f"prices_daily:{t}"
        last_date = store.get_last_date(state_key)

        if last_date:
            window_start = max(pd.to_datetime(start), pd.to_datetime(_next_day(last_date))).strftime("%Y-%m-%d")
        else:
            window_start = start

        if pd.to_datetime(window_start) > pd.to_datetime(end):
            logger.info("[prices] %s: no new dates to fetch (last=%s).", t, last_date)
            summary["prices"]["by_ticker"][t] = {
                "last_date": last_date,
                "fetch_start": window_start,
                "fetched_rows": 0,
                "status": "up_to_date",
            }
            continue

        logger.info("[prices] fetching %s from %s to %s", t, window_start, end)
        df = fetch_prices_yahoo([t], start=window_start, end=end)

        fetched_rows = int(len(df))
        if fetched_rows == 0:
            logger.warning("[prices] %s: fetched 0 rows (symbol may be missing)", t)
            summary["prices"]["by_ticker"][t] = {
                "last_date": last_date,
                "fetch_start": window_start,
                "fetched_rows": 0,
                "status": "no_data",
            }
            continue

        store.upsert_prices_daily(df)
        summary["prices"]["total_rows"] += fetched_rows
        summary["prices"]["by_ticker"][t] = {
            "last_date": last_date,
            "fetch_start": window_start,
            "fetched_rows": fetched_rows,
            "min_date": str(df["date"].min()),
            "max_date": str(df["date"].max()),
            "status": "ingested",
        }

        # Update load_state based on actual ingested max date.
        store.set_last_date(state_key, str(df["date"].max()))

    # --- Macro ingestion (per series for correct incremental windows) ---
    for sid in macro_series:
        state_key = f"macro_daily:{sid}"
        last_date = store.get_last_date(state_key)

        if last_date:
            window_start = max(pd.to_datetime(start), pd.to_datetime(_next_day(last_date))).strftime("%Y-%m-%d")
        else:
            window_start = start

        if pd.to_datetime(window_start) > pd.to_datetime(end):
            logger.info("[macro] %s: no new dates to fetch (last=%s).", sid, last_date)
            summary["macro"]["by_series"][sid] = {
                "last_date": last_date,
                "fetch_start": window_start,
                "fetched_rows": 0,
                "status": "up_to_date",
            }
            continue

        logger.info("[macro] fetching %s from %s to %s", sid, window_start, end)
        df = fetch_macro_fred([sid], start=window_start, end=end)

        fetched_rows = int(len(df))
        if fetched_rows == 0:
            logger.warning("[macro] %s: fetched 0 rows", sid)
            summary["macro"]["by_series"][sid] = {
                "last_date": last_date,
                "fetch_start": window_start,
                "fetched_rows": 0,
                "status": "no_data",
            }
            continue

        store.upsert_macro_daily(df)
        summary["macro"]["total_rows"] += fetched_rows
        summary["macro"]["by_series"][sid] = {
            "last_date": last_date,
            "fetch_start": window_start,
            "fetched_rows": fetched_rows,
            "min_date": str(df["date"].min()),
            "max_date": str(df["date"].max()),
            "status": "ingested",
        }

        store.set_last_date(state_key, str(df["date"].max()))

    return summary
