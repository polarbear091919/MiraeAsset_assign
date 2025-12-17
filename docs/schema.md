# Mini-Factory Schema (Step 2 + extended for Step 5/6)

> Purpose: satisfy the assignment requirement of a **schema/key design document** (table format).

This document starts with the Step 2 raw tables and extends them with Step 5/6 derived tables.

## security_master

| Column | Type | Key | Description |
|---|---|---|---|
| ticker | TEXT | PK | Asset identifier (e.g., `SPY`) |
| name | TEXT |  | Human-readable name (optional) |
| asset_class | TEXT |  | e.g., ETF, Index, Stock |
| currency | TEXT |  | e.g., USD |
| source | TEXT |  | Data source used to populate this record |
| created_at | TEXT |  | UTC ISO timestamp when inserted |

## prices_daily

**Primary Key**: (`ticker`, `date`)

| Column | Type | Key | Description |
|---|---|---|---|
| ticker | TEXT | PK(1) | Asset identifier |
| date | TEXT | PK(2) | Trading date (`YYYY-MM-DD`) |
| close | REAL |  | Close price (vendor) |
| adj_close | REAL |  | Adjusted close (if not provided, set equal to close) |
| volume | REAL |  | Volume (nullable) |
| source | TEXT |  | e.g., `yahoo` |
| ingest_time | TEXT |  | UTC ISO timestamp when ingested |

## macro_daily

**Primary Key**: (`series_id`, `date`)

| Column | Type | Key | Description |
|---|---|---|---|
| series_id | TEXT | PK(1) | Macro series id (e.g., `GS10`) |
| date | TEXT | PK(2) | Observation date (`YYYY-MM-DD`) |
| value | REAL |  | Numeric value |
| source | TEXT |  | e.g., `fred` |
| ingest_time | TEXT |  | UTC ISO timestamp when ingested |

## features_daily (Step 5)

**Primary Key**: (`ticker`, `date`)

Derived from:
- `prices_daily` (returns, volatility, momentum)
- `macro_daily` (term spread, VIX) forward-filled to the trading calendar

| Column | Type | Key | Description |
|---|---|---|---|
| ticker | TEXT | PK(1) | Asset identifier |
| date | TEXT | PK(2) | Trading date (`YYYY-MM-DD`) |
| close | REAL |  | Close (copied from prices for convenience) |
| adj_close | REAL |  | Adj close (copied from prices for convenience) |
| ret_1d | REAL |  | Simple 1D return |
| logret_1d | REAL |  | Log 1D return |
| vol_20 | REAL |  | 20D rolling vol (annualized, log returns) |
| vol_60 | REAL |  | 60D rolling vol (annualized, log returns) |
| mom_126_21 | REAL |  | Momentum: P(t-21)/P(t-126)-1 |
| mom_252_21 | REAL |  | Momentum: P(t-21)/P(t-252)-1 |
| term_spread | REAL |  | GS10 - GS1M (percent points) |
| vix | REAL |  | VIX close level |
| feature_version | TEXT |  | Feature set version tag |
| build_time | TEXT |  | UTC ISO timestamp when built |

## strategy_weights_daily (Step 6)

**Primary Key**: (`strategy_id`, `date`, `ticker`)

Stores target weights **effective on trade date** (already shifted to avoid look-ahead).

| Column | Type | Key | Description |
|---|---|---|---|
| strategy_id | TEXT | PK(1) | Strategy identifier (e.g., `macro_rotation_v1`) |
| date | TEXT | PK(2) | Trade/holding date (`YYYY-MM-DD`) |
| ticker | TEXT | PK(3) | Asset identifier |
| weight | REAL |  | Target portfolio weight (sums to 1 within strategy/date) |
| score | REAL |  | Optional score (e.g., momentum value; can be NULL) |
| signal | TEXT |  | Optional label (e.g., `risk_on`, `risk_off`) |
| generated_at | TEXT |  | UTC ISO timestamp when generated |

## load_state

Stores incremental load cursor per dataset. We use a **string key** approach so one table can track multiple cursors.

**Primary Key**: `table_name`

| Column | Type | Key | Description |
|---|---|---|---|
| table_name | TEXT | PK | Cursor key (e.g., `prices_daily:SPY`, `macro_daily:GS10`) |
| last_date | TEXT |  | Last successfully ingested date (`YYYY-MM-DD`) |
| updated_at | TEXT |  | UTC ISO timestamp when cursor updated |
