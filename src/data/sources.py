"""Public data sources.

- Prices: Yahoo Finance (via yfinance)
- Macro: FRED CSV endpoint
"""

from __future__ import annotations

from datetime import datetime
from typing import List

import pandas as pd
import yfinance as yf


def _to_date_str(x: pd.Series) -> pd.Series:
    """Convert pandas datetime-like series to YYYY-MM-DD strings."""
    return pd.to_datetime(x).dt.strftime("%Y-%m-%d")


def fetch_prices_yahoo(
    tickers: List[str],
    start: str,
    end: str,
) -> pd.DataFrame:
    """Fetch daily OHLCV prices from Yahoo Finance.

    Output schema:
        ticker, date, close, adj_close, volume, source
    """
    frames: List[pd.DataFrame] = []

    for t in tickers:
        ticker = yf.Ticker(t.upper())
        df = ticker.history(start=start, end=end, auto_adjust=False)

        if df.empty:
            continue

        df = df.reset_index()
        out = pd.DataFrame({
            "ticker": t.upper(),
            "date": _to_date_str(df["Date"]),
            "close": df["Close"].astype(float),
            "adj_close": df["Adj Close"].astype(float),
            "volume": pd.to_numeric(df["Volume"], errors="coerce"),
            "source": "yahoo",
        })
        frames.append(out)

    if not frames:
        return pd.DataFrame(columns=["ticker", "date", "close", "adj_close", "volume", "source"])

    return pd.concat(frames, ignore_index=True)


def fetch_macro_fred(
    series_ids: List[str],
    start: str,
    end: str,
) -> pd.DataFrame:
    """Fetch macro time series from FRED (CSV endpoint).

    Output schema:
        series_id, date, value, source

    Notes:
        - This uses the graph CSV endpoint which typically does *not* require an API key.
        - Missing values may appear as '.'; we treat them as NA.
    """
    frames: List[pd.DataFrame] = []
    start_ts = pd.to_datetime(start)
    end_ts = pd.to_datetime(end)

    for sid in series_ids:
        sid_clean = sid.upper().strip()
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid_clean}"

        df = pd.read_csv(url, na_values=".")
        if df.empty:
            continue

        # Expected columns: observation_date, <SERIES_ID>
        # Normalize
        df.columns = [c.strip() for c in df.columns]
        if "observation_date" not in df.columns:
            raise ValueError(f"FRED response missing 'observation_date' for {sid_clean}. cols={df.columns.tolist()}")
        if sid_clean not in df.columns:
            raise ValueError(f"FRED response missing value column for {sid_clean}. cols={df.columns.tolist()}")

        value_col = sid_clean

        df["observation_date"] = pd.to_datetime(df["observation_date"])
        df = df[(df["observation_date"] >= start_ts) & (df["observation_date"] <= end_ts)].copy()
        if df.empty:
            continue

        out = pd.DataFrame({
            "series_id": sid_clean,
            "date": _to_date_str(df["observation_date"]),
            "value": pd.to_numeric(df[value_col], errors="coerce"),
            "source": "fred",
        })
        frames.append(out)

    if not frames:
        return pd.DataFrame(columns=["series_id", "date", "value", "source"])

    return pd.concat(frames, ignore_index=True)
