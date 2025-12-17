"""SQLiteStore.

Step 2 target: small, explicit DB interface.

Why SQLite?
- single-file DB (easy to submit)
- enforces primary keys for de-duplication
- supports incremental update via `load_state`

This store is intentionally *thin*:
- No heavy ORM
- DataFrames in, DataFrames out
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd

from src.db.schema import CREATE_TABLES_SQL


class SQLiteStore:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row

        # Pragmas for safety & performance.
        self.conn.execute("PRAGMA foreign_keys = ON;")
        self.conn.execute("PRAGMA journal_mode = WAL;")
        self.conn.execute("PRAGMA synchronous = NORMAL;")
        self.conn.commit()

    def close(self) -> None:
        try:
            self.conn.commit()
        finally:
            self.conn.close()

    def ensure_schema(self) -> None:
        cur = self.conn.cursor()
        for sql in CREATE_TABLES_SQL:
            cur.execute(sql)
        self.conn.commit()

    # ---------- generic helpers ----------
    def execute(self, sql: str, params: Sequence[Any] = ()) -> None:
        self.conn.execute(sql, params)
        self.conn.commit()

    def fetchone(self, sql: str, params: Sequence[Any] = ()) -> Optional[sqlite3.Row]:
        cur = self.conn.execute(sql, params)
        row = cur.fetchone()
        return row

    def fetchall(self, sql: str, params: Sequence[Any] = ()) -> List[sqlite3.Row]:
        cur = self.conn.execute(sql, params)
        rows = cur.fetchall()
        return list(rows)

    def to_dataframe(self, sql: str, params: Sequence[Any] = ()) -> pd.DataFrame:
        rows = self.fetchall(sql, params)
        if not rows:
            return pd.DataFrame()
        return pd.DataFrame([dict(r) for r in rows])

    @staticmethod
    def _utc_now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()

    # ---------- load_state ----------
    def get_last_date(self, table_name: str) -> Optional[str]:
        row = self.fetchone(
            "SELECT last_date FROM load_state WHERE table_name = ?;",
            (table_name,),
        )
        if row is None:
            return None
        return row["last_date"]

    def set_last_date(self, table_name: str, last_date: str) -> None:
        now = self._utc_now_iso()
        self.conn.execute(
            """
            INSERT OR REPLACE INTO load_state (table_name, last_date, updated_at)
            VALUES (?, ?, ?);
            """,
            (table_name, last_date, now),
        )
        self.conn.commit()

    # ---------- security_master ----------
    def upsert_security_master(
        self,
        tickers: Sequence[str],
        source: str,
        asset_class: str = "ETF",
        currency: str = "USD",
    ) -> int:
        now = self._utc_now_iso()
        rows = [
            (t, None, asset_class, currency, source, now)
            for t in tickers
        ]
        cur = self.conn.cursor()
        cur.executemany(
            """
            INSERT OR REPLACE INTO security_master
            (ticker, name, asset_class, currency, source, created_at)
            VALUES (?, ?, ?, ?, ?, ?);
            """,
            rows,
        )
        self.conn.commit()
        return cur.rowcount

    # ---------- prices_daily ----------
    def upsert_prices_daily(self, df: pd.DataFrame) -> int:
        """Upsert prices into prices_daily.

        Required columns:
            ticker, date, close, adj_close, volume, source
        Optional:
            ingest_time
        """
        if df.empty:
            return 0

        required = {"ticker", "date", "close", "adj_close", "volume", "source"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"prices_daily missing columns: {sorted(missing)}")

        work = df.copy()
        if "ingest_time" not in work.columns:
            work["ingest_time"] = self._utc_now_iso()

        # Ensure python types
        work["ticker"] = work["ticker"].astype(str)
        work["date"] = work["date"].astype(str)

        rows = list(
            work[["ticker", "date", "close", "adj_close", "volume", "source", "ingest_time"]]
            .itertuples(index=False, name=None)
        )

        cur = self.conn.cursor()
        cur.executemany(
            """
            INSERT OR REPLACE INTO prices_daily
            (ticker, date, close, adj_close, volume, source, ingest_time)
            VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            rows,
        )
        self.conn.commit()
        return cur.rowcount

    def get_max_price_date(self, ticker: str) -> Optional[str]:
        row = self.fetchone(
            "SELECT MAX(date) AS max_date FROM prices_daily WHERE ticker = ?;",
            (ticker,),
        )
        if row is None:
            return None
        return row["max_date"]

    # ---------- macro_daily ----------
    def upsert_macro_daily(self, df: pd.DataFrame) -> int:
        """Upsert macro series into macro_daily.

        Required columns:
            series_id, date, value, source
        Optional:
            ingest_time
        """
        if df.empty:
            return 0

        required = {"series_id", "date", "value", "source"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"macro_daily missing columns: {sorted(missing)}")

        work = df.copy()
        if "ingest_time" not in work.columns:
            work["ingest_time"] = self._utc_now_iso()

        work["series_id"] = work["series_id"].astype(str)
        work["date"] = work["date"].astype(str)

        rows = list(
            work[["series_id", "date", "value", "source", "ingest_time"]].itertuples(
                index=False, name=None
            )
        )

        cur = self.conn.cursor()
        cur.executemany(
            """
            INSERT OR REPLACE INTO macro_daily
            (series_id, date, value, source, ingest_time)
            VALUES (?, ?, ?, ?, ?);
            """,
            rows,
        )
        self.conn.commit()
        return cur.rowcount

    def get_max_macro_date(self, series_id: str) -> Optional[str]:
        row = self.fetchone(
            "SELECT MAX(date) AS max_date FROM macro_daily WHERE series_id = ?;",
            (series_id,),
        )
        if row is None:
            return None
        return row["max_date"]

    # ---------- features_daily (Step 5) ----------
    def upsert_features_daily(self, df: pd.DataFrame) -> int:
        """Upsert engineered features into features_daily.

        Required columns:
            ticker, date, close, adj_close,
            ret_1d, logret_1d,
            vol_20, vol_60,
            mom_126_21, mom_252_21,
            term_spread, vix,
            feature_version, build_time
        """
        if df.empty:
            return 0

        required = {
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
        }
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"features_daily missing columns: {sorted(missing)}")

        work = df.copy()
        work["ticker"] = work["ticker"].astype(str)
        work["date"] = work["date"].astype(str)

        rows = list(
            work[
                [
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
            ].itertuples(index=False, name=None)
        )

        cur = self.conn.cursor()
        cur.executemany(
            """
            INSERT OR REPLACE INTO features_daily
            (ticker, date, close, adj_close, ret_1d, logret_1d,
             vol_20, vol_60, mom_126_21, mom_252_21,
             term_spread, vix, feature_version, build_time)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            rows,
        )
        self.conn.commit()
        return cur.rowcount

    def read_features_daily(self, tickers: Sequence[str], start: str, end: str) -> pd.DataFrame:
        """Read features for tickers within [start, end] (inclusive)."""
        if not tickers:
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

        placeholders = ",".join(["?"] * len(tickers))
        sql = f"""
            SELECT ticker, date, close, adj_close, ret_1d, logret_1d,
                   vol_20, vol_60, mom_126_21, mom_252_21,
                   term_spread, vix, feature_version, build_time
            FROM features_daily
            WHERE ticker IN ({placeholders})
              AND date >= ?
              AND date <= ?
            ORDER BY ticker, date;
        """
        params: List[Any] = list(tickers) + [start, end]
        return self.to_dataframe(sql, params)

    # ---------- strategy_weights_daily (Step 6) ----------
    def upsert_strategy_weights_daily(self, df: pd.DataFrame) -> int:
        """Upsert strategy weights into strategy_weights_daily.

        Required columns:
            strategy_id, date, ticker, weight
        Optional:
            score, signal, generated_at
        """
        if df.empty:
            return 0

        required = {"strategy_id", "date", "ticker", "weight"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"strategy_weights_daily missing columns: {sorted(missing)}")

        work = df.copy()
        if "score" not in work.columns:
            work["score"] = pd.NA
        if "signal" not in work.columns:
            work["signal"] = None
        if "generated_at" not in work.columns:
            work["generated_at"] = self._utc_now_iso()

        work["strategy_id"] = work["strategy_id"].astype(str)
        work["ticker"] = work["ticker"].astype(str)
        work["date"] = work["date"].astype(str)

        rows = list(
            work[["strategy_id", "date", "ticker", "weight", "score", "signal", "generated_at"]]
            .itertuples(index=False, name=None)
        )

        cur = self.conn.cursor()
        cur.executemany(
            """
            INSERT OR REPLACE INTO strategy_weights_daily
            (strategy_id, date, ticker, weight, score, signal, generated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            rows,
        )
        self.conn.commit()
        return cur.rowcount

    def read_strategy_weights_daily(
        self,
        strategy_id: str,
        start: str,
        end: str,
        tickers: Optional[Sequence[str]] = None,
    ) -> pd.DataFrame:
        """Read strategy weights within [start, end] for a given strategy_id."""
        if tickers:
            placeholders = ",".join(["?"] * len(tickers))
            sql = f"""
                SELECT strategy_id, date, ticker, weight, score, signal, generated_at
                FROM strategy_weights_daily
                WHERE strategy_id = ?
                  AND ticker IN ({placeholders})
                  AND date >= ?
                  AND date <= ?
                ORDER BY date, ticker;
            """
            params: List[Any] = [strategy_id] + list(tickers) + [start, end]
        else:
            sql = """
                SELECT strategy_id, date, ticker, weight, score, signal, generated_at
                FROM strategy_weights_daily
                WHERE strategy_id = ?
                  AND date >= ?
                  AND date <= ?
                ORDER BY date, ticker;
            """
            params = [strategy_id, start, end]

        return self.to_dataframe(sql, params)

    # ---------- read helpers (for Step 4+ quality checks, features, backtests) ----------
    def read_prices_daily(self, tickers: Sequence[str], start: str, end: str) -> pd.DataFrame:
        """Read price rows for tickers within [start, end] (inclusive).

        Returns a DataFrame ordered by (ticker, date).
        """
        if not tickers:
            return pd.DataFrame(columns=[
                "ticker",
                "date",
                "close",
                "adj_close",
                "volume",
                "source",
                "ingest_time",
            ])

        placeholders = ",".join(["?"] * len(tickers))
        sql = f"""
            SELECT ticker, date, close, adj_close, volume, source, ingest_time
            FROM prices_daily
            WHERE ticker IN ({placeholders})
              AND date >= ?
              AND date <= ?
            ORDER BY ticker, date;
        """
        params: List[Any] = list(tickers) + [start, end]
        return self.to_dataframe(sql, params)

    def read_macro_daily(self, series_ids: Sequence[str], start: str, end: str) -> pd.DataFrame:
        """Read macro rows for series within [start, end] (inclusive).

        Returns a DataFrame ordered by (series_id, date).
        """
        if not series_ids:
            return pd.DataFrame(columns=[
                "series_id",
                "date",
                "value",
                "source",
                "ingest_time",
            ])

        placeholders = ",".join(["?"] * len(series_ids))
        sql = f"""
            SELECT series_id, date, value, source, ingest_time
            FROM macro_daily
            WHERE series_id IN ({placeholders})
              AND date >= ?
              AND date <= ?
            ORDER BY series_id, date;
        """
        params: List[Any] = list(series_ids) + [start, end]
        return self.to_dataframe(sql, params)
