"""SQLite schema definition.

Step 2 target: schema-first design.

We intentionally keep the schema simple and strongly keyed:
- prices_daily: (ticker, date)
- macro_daily: (series_id, date)

We also include a small load_state table to support incremental update.
"""

from __future__ import annotations


CREATE_TABLES_SQL = [
    # --- Security master (static-ish metadata) ---
    """
    CREATE TABLE IF NOT EXISTS security_master (
        ticker TEXT PRIMARY KEY,
        name TEXT,
        asset_class TEXT,
        currency TEXT,
        source TEXT,
        created_at TEXT
    );
    """,

    # --- Daily prices ---
    """
    CREATE TABLE IF NOT EXISTS prices_daily (
        ticker TEXT NOT NULL,
        date TEXT NOT NULL,
        close REAL,
        adj_close REAL,
        volume REAL,
        source TEXT,
        ingest_time TEXT,
        PRIMARY KEY (ticker, date)
    );
    """,

    # --- Macro daily series (FRED) ---
    """
    CREATE TABLE IF NOT EXISTS macro_daily (
        series_id TEXT NOT NULL,
        date TEXT NOT NULL,
        value REAL,
        source TEXT,
        ingest_time TEXT,
        PRIMARY KEY (series_id, date)
    );
    """,


    # --- Daily features (Step 5) ---
    """
    CREATE TABLE IF NOT EXISTS features_daily (
        ticker TEXT NOT NULL,
        date TEXT NOT NULL,
        close REAL,
        adj_close REAL,
        ret_1d REAL,
        logret_1d REAL,
        vol_20 REAL,
        vol_60 REAL,
        mom_126_21 REAL,
        mom_252_21 REAL,
        term_spread REAL,
        vix REAL,
        feature_version TEXT,
        build_time TEXT,
        PRIMARY KEY (ticker, date)
    );
    """,

    # --- Strategy weights (Step 6) ---
    """
    CREATE TABLE IF NOT EXISTS strategy_weights_daily (
        strategy_id TEXT NOT NULL,
        date TEXT NOT NULL,
        ticker TEXT NOT NULL,
        weight REAL,
        score REAL,
        signal TEXT,
        generated_at TEXT,
        PRIMARY KEY (strategy_id, date, ticker)
    );
    """,
    # --- Load state for incremental updates ---
    """
    CREATE TABLE IF NOT EXISTS load_state (
        table_name TEXT PRIMARY KEY,
        last_date TEXT,
        updated_at TEXT
    );
    """,
]
