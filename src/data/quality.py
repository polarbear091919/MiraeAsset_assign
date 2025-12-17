"""Data quality checks.

Step 4 target (assignment requirement):
- Implement **>= 5** data quality checks.
- Save a quality report as run artifacts.

Design goals:
- Deterministic and reproducible.
- Run on DB data (not only on freshly fetched data), so the pipeline is stable.
- Do not hard-fail by default; instead, classify findings as PASS/WARN/FAIL.

Notes:
- This module is intentionally *strategy-agnostic*. Later steps will reuse the
  same DB reads + QC outputs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.db.store import SQLiteStore


@dataclass
class CheckResult:
    name: str
    dataset: str
    status: str  # PASS / WARN / FAIL / SKIP
    message: str
    metrics: Dict[str, Any]
    n_affected: int = 0
    sample: Optional[List[Dict[str, Any]]] = None


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _as_records(df: pd.DataFrame, n: int = 10) -> List[Dict[str, Any]]:
    if df.empty:
        return []
    work = df.head(n).copy()
    for col in work.columns:
        if pd.api.types.is_datetime64_any_dtype(work[col]):
            work[col] = work[col].dt.strftime("%Y-%m-%d")
    return work.to_dict(orient="records")


def _safe_div(n: float, d: float) -> float:
    if d == 0:
        return float("nan")
    return float(n) / float(d)


def _status_by_threshold(value: float, warn_threshold: float, fail_threshold: float) -> str:
    """Return PASS/WARN/FAIL based on value and thresholds.

    Convention: larger value = worse.
    """
    if np.isnan(value):
        return "SKIP"
    if value > fail_threshold:
        return "FAIL"
    if value > warn_threshold:
        return "WARN"
    return "PASS"


# ---------------------------------------------------------------------------
# Core runner
# ---------------------------------------------------------------------------

def run_quality_checks(
    store: SQLiteStore,
    start: str,
    end: str,
    tickers: Sequence[str],
    macro_series: Sequence[str],
    logger,
) -> Dict[str, Any]:
    """Run data quality checks and return a JSON-serializable report."""

    report: Dict[str, Any] = {
        "generated_at_utc": _utc_now_iso(),
        "window": {"start": start, "end": end},
        "universe": {"tickers": list(tickers), "macro_series": list(macro_series)},
        "datasets": {},
        "checks": [],
        "summary": {},
    }

    prices = store.read_prices_daily(list(tickers), start=start, end=end)
    macro = store.read_macro_daily(list(macro_series), start=start, end=end)

    report["datasets"]["prices_daily"] = _dataset_profile_prices(prices)
    report["datasets"]["macro_daily"] = _dataset_profile_macro(macro)

    checks: List[CheckResult] = []

    # ---- Prices checks ----
    checks.extend(_check_duplicates(prices, dataset="prices_daily", key_cols=["ticker", "date"]))
    checks.append(_check_missing_values_prices(prices))
    checks.append(_check_nonpositive_prices(prices))
    checks.append(_check_weekend_rows(prices, dataset="prices_daily", date_col="date"))
    checks.append(_check_price_date_coverage(prices, start=start, end=end))
    checks.append(_check_price_return_outliers(prices))

    # ---- Macro checks ----
    checks.extend(_check_duplicates(macro, dataset="macro_daily", key_cols=["series_id", "date"]))
    checks.append(_check_missing_values_macro(macro))
    checks.append(_check_weekend_rows(macro, dataset="macro_daily", date_col="date"))
    checks.append(_check_macro_value_ranges(macro))
    checks.append(_check_macro_spikes(macro))

    # Serialize
    report["checks"] = [asdict(c) for c in checks]

    # Summary
    status_counts: Dict[str, int] = {"PASS": 0, "WARN": 0, "FAIL": 0, "SKIP": 0}
    for c in checks:
        status_counts[c.status] = status_counts.get(c.status, 0) + 1

    report["summary"] = {
        "status_counts": status_counts,
        "n_checks": len(checks),
    }

    # Logging (human-readable)
    logger.info("[quality] prices rows=%s, macro rows=%s", len(prices), len(macro))
    logger.info("[quality] status_counts=%s", status_counts)

    # Log FAIL checks explicitly.
    for c in checks:
        if c.status == "FAIL":
            logger.error("[quality][FAIL] %s (%s): %s", c.name, c.dataset, c.message)

    return report


def render_quality_report_md(report: Dict[str, Any]) -> str:
    """Render a compact Markdown report (one-screen summary)."""
    window = report.get("window", {})
    gen = report.get("generated_at_utc", "")
    status_counts = report.get("summary", {}).get("status_counts", {})

    lines: List[str] = []
    lines.append("# Data Quality Report")
    lines.append("")
    lines.append(f"- Generated (UTC): `{gen}`")
    lines.append(f"- Window: `{window.get('start')}` → `{window.get('end')}`")

    # Dataset profiles
    ds = report.get("datasets", {})
    p = ds.get("prices_daily", {})
    m = ds.get("macro_daily", {})
    lines.append("")
    lines.append("## Dataset profile")
    lines.append("")
    lines.append(f"- prices_daily: rows={p.get('rows', 0)}, tickers={p.get('n_tickers', 0)}, date_range={p.get('min_date')} → {p.get('max_date')}")
    lines.append(f"- macro_daily: rows={m.get('rows', 0)}, series={m.get('n_series', 0)}, date_range={m.get('min_date')} → {m.get('max_date')}")

    lines.append("")
    lines.append("## Check summary")
    lines.append("")
    lines.append(f"- PASS: {status_counts.get('PASS', 0)}")
    lines.append(f"- WARN: {status_counts.get('WARN', 0)}")
    lines.append(f"- FAIL: {status_counts.get('FAIL', 0)}")
    lines.append(f"- SKIP: {status_counts.get('SKIP', 0)}")

    lines.append("")
    lines.append("## Checks")
    lines.append("")
    lines.append("| Dataset | Check | Status | Message |")
    lines.append("|---|---|---|---|")

    for c in report.get("checks", []):
        dataset = c.get("dataset", "")
        name = c.get("name", "")
        status = c.get("status", "")
        msg = c.get("message", "")
        # Keep table readable
        msg = msg.replace("\n", " ")
        if len(msg) > 120:
            msg = msg[:117] + "..."
        lines.append(f"| {dataset} | {name} | {status} | {msg} |")

    lines.append("")
    lines.append("---")
    lines.append("This report is generated by `src/data/quality.py` (Step 4).")
    lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Dataset profiles
# ---------------------------------------------------------------------------

def _dataset_profile_prices(prices: pd.DataFrame) -> Dict[str, Any]:
    if prices.empty:
        return {"rows": 0, "n_tickers": 0, "min_date": None, "max_date": None}

    return {
        "rows": int(len(prices)),
        "n_tickers": int(prices["ticker"].nunique()),
        "min_date": str(prices["date"].min()),
        "max_date": str(prices["date"].max()),
    }


def _dataset_profile_macro(macro: pd.DataFrame) -> Dict[str, Any]:
    if macro.empty:
        return {"rows": 0, "n_series": 0, "min_date": None, "max_date": None}

    return {
        "rows": int(len(macro)),
        "n_series": int(macro["series_id"].nunique()),
        "min_date": str(macro["date"].min()),
        "max_date": str(macro["date"].max()),
    }


# ---------------------------------------------------------------------------
# Individual checks (>= 5 required; we provide 10)
# ---------------------------------------------------------------------------

def _check_duplicates(df: pd.DataFrame, dataset: str, key_cols: List[str]) -> List[CheckResult]:
    if df.empty:
        return [
            CheckResult(
                name="duplicate_keys",
                dataset=dataset,
                status="SKIP",
                message="No rows available in the requested window.",
                metrics={"key_cols": key_cols},
            )
        ]

    dup_mask = df.duplicated(subset=key_cols, keep=False)
    n_dup = int(dup_mask.sum())
    status = "PASS" if n_dup == 0 else "FAIL"

    sample = _as_records(df.loc[dup_mask, key_cols].drop_duplicates(), n=10)
    msg = "No duplicated primary keys found." if n_dup == 0 else f"Found duplicated keys (count={n_dup})."

    return [
        CheckResult(
            name="duplicate_keys",
            dataset=dataset,
            status=status,
            message=msg,
            metrics={"key_cols": key_cols, "duplicate_rows": n_dup},
            n_affected=n_dup,
            sample=sample if sample else None,
        )
    ]


def _check_missing_values_prices(prices: pd.DataFrame) -> CheckResult:
    dataset = "prices_daily"
    if prices.empty:
        return CheckResult(
            name="missing_values_critical",
            dataset=dataset,
            status="SKIP",
            message="No rows available in the requested window.",
            metrics={},
        )

    critical_cols = ["close", "adj_close"]
    miss = prices[critical_cols].isna().sum().to_dict()
    miss_total = int(sum(int(v) for v in miss.values()))
    miss_rate = _safe_div(miss_total, len(prices) * len(critical_cols))

    # If any critical value is missing, it can break return calc, but we keep it WARN by default.
    status = _status_by_threshold(miss_rate, warn_threshold=0.0, fail_threshold=0.05)
    msg = "No missing values in critical columns." if miss_total == 0 else f"Missing values detected in {critical_cols}."

    sample = _as_records(prices.loc[prices[critical_cols].isna().any(axis=1), ["ticker", "date"] + critical_cols])

    return CheckResult(
        name="missing_values_critical",
        dataset=dataset,
        status=status,
        message=msg,
        metrics={
            "critical_cols": critical_cols,
            "missing_count_by_col": {k: int(v) for k, v in miss.items()},
            "missing_rate": float(miss_rate),
        },
        n_affected=miss_total,
        sample=sample if sample else None,
    )


def _check_nonpositive_prices(prices: pd.DataFrame) -> CheckResult:
    dataset = "prices_daily"
    if prices.empty:
        return CheckResult(
            name="nonpositive_prices",
            dataset=dataset,
            status="SKIP",
            message="No rows available in the requested window.",
            metrics={},
        )

    cols = ["close", "adj_close"]
    work = prices.copy()
    for c in cols:
        work[c] = pd.to_numeric(work[c], errors="coerce")

    bad = work[(work["close"] <= 0) | (work["adj_close"] <= 0)].copy()
    n_bad = int(len(bad))
    status = "PASS" if n_bad == 0 else "FAIL"
    msg = "All prices are positive." if n_bad == 0 else "Found non-positive prices (<= 0)."

    return CheckResult(
        name="nonpositive_prices",
        dataset=dataset,
        status=status,
        message=msg,
        metrics={"bad_rows": n_bad},
        n_affected=n_bad,
        sample=_as_records(bad[["ticker", "date", "close", "adj_close"]]) if n_bad else None,
    )


def _check_weekend_rows(df: pd.DataFrame, dataset: str, date_col: str) -> CheckResult:
    if df.empty:
        return CheckResult(
            name="weekend_rows",
            dataset=dataset,
            status="SKIP",
            message="No rows available in the requested window.",
            metrics={},
        )

    dates = pd.to_datetime(df[date_col], errors="coerce")
    weekend_mask = dates.dt.weekday >= 5
    n_weekend = int(weekend_mask.sum())

    # Keep this as WARN (some assets like crypto trade on weekends).
    status = "PASS" if n_weekend == 0 else "WARN"
    msg = "No weekend rows." if n_weekend == 0 else "Weekend dates detected. Verify asset class / trading calendar."

    return CheckResult(
        name="weekend_rows",
        dataset=dataset,
        status=status,
        message=msg,
        metrics={"weekend_rows": n_weekend},
        n_affected=n_weekend,
        sample=_as_records(df.loc[weekend_mask].sort_values([date_col]).head(10)) if n_weekend else None,
    )


def _check_price_date_coverage(prices: pd.DataFrame, start: str, end: str) -> CheckResult:
    dataset = "prices_daily"
    if prices.empty:
        return CheckResult(
            name="date_coverage",
            dataset=dataset,
            status="SKIP",
            message="No rows available in the requested window.",
            metrics={},
        )

    # Business days as a rough expected calendar (does not remove market holidays).
    expected = pd.bdate_range(start=start, end=end)
    if len(expected) == 0:
        return CheckResult(
            name="date_coverage",
            dataset=dataset,
            status="SKIP",
            message="No business days in the requested window.",
            metrics={},
        )

    coverage_by_ticker: Dict[str, float] = {}
    for t, df_t in prices.groupby("ticker"):
        actual_dates = pd.to_datetime(df_t["date"].dropna().unique())
        coverage_by_ticker[str(t)] = _safe_div(len(actual_dates), len(expected))

    min_cov = float(np.nanmin(list(coverage_by_ticker.values()))) if coverage_by_ticker else float("nan")

    # Coverage: higher is better (opposite of other metrics)
    if np.isnan(min_cov):
        status = "SKIP"
    elif min_cov < 0.7:
        status = "FAIL"
    elif min_cov < 0.85:
        status = "WARN"
    else:
        status = "PASS"
    msg = "Business-day coverage looks reasonable." if status == "PASS" else "Low date coverage detected for at least one ticker."

    return CheckResult(
        name="date_coverage",
        dataset=dataset,
        status=status,
        message=msg,
        metrics={
            "expected_business_days": int(len(expected)),
            "coverage_by_ticker": coverage_by_ticker,
            "min_coverage": min_cov,
        },
        n_affected=0,
        sample=None,
    )


def _check_price_return_outliers(prices: pd.DataFrame) -> CheckResult:
    dataset = "prices_daily"
    if prices.empty:
        return CheckResult(
            name="return_outliers",
            dataset=dataset,
            status="SKIP",
            message="No rows available in the requested window.",
            metrics={},
        )

    work = prices[["ticker", "date", "adj_close"]].copy()
    work["date"] = pd.to_datetime(work["date"], errors="coerce")
    work["adj_close"] = pd.to_numeric(work["adj_close"], errors="coerce")

    work = work.sort_values(["ticker", "date"]).dropna(subset=["date", "adj_close"])

    work["ret"] = work.groupby("ticker")["adj_close"].pct_change()

    # Very conservative threshold to avoid false positives.
    abs_threshold = 0.25
    out = work[work["ret"].abs() > abs_threshold].copy()
    n_out = int(len(out))

    status = "PASS" if n_out == 0 else "WARN"
    msg = "No extreme daily returns detected." if n_out == 0 else f"Extreme returns detected (|ret| > {abs_threshold:.2f})."

    return CheckResult(
        name="return_outliers",
        dataset=dataset,
        status=status,
        message=msg,
        metrics={"abs_threshold": abs_threshold, "outlier_rows": n_out},
        n_affected=n_out,
        sample=_as_records(out[["ticker", "date", "ret", "adj_close"]]) if n_out else None,
    )


def _check_missing_values_macro(macro: pd.DataFrame) -> CheckResult:
    dataset = "macro_daily"
    if macro.empty:
        return CheckResult(
            name="missing_values",
            dataset=dataset,
            status="SKIP",
            message="No rows available in the requested window.",
            metrics={},
        )

    miss = int(macro["value"].isna().sum())
    miss_rate = _safe_div(miss, len(macro))

    status = _status_by_threshold(miss_rate, warn_threshold=0.0, fail_threshold=0.2)
    msg = "No missing macro values." if miss == 0 else "Missing macro values detected."

    sample = _as_records(macro.loc[macro["value"].isna(), ["series_id", "date", "value"]])

    return CheckResult(
        name="missing_values",
        dataset=dataset,
        status=status,
        message=msg,
        metrics={"missing_count": miss, "missing_rate": float(miss_rate)},
        n_affected=miss,
        sample=sample if sample else None,
    )


def _check_macro_value_ranges(macro: pd.DataFrame) -> CheckResult:
    dataset = "macro_daily"
    if macro.empty:
        return CheckResult(
            name="value_ranges",
            dataset=dataset,
            status="SKIP",
            message="No rows available in the requested window.",
            metrics={},
        )

    # Reasonable ranges for common series (can be expanded later).
    ranges: Dict[str, Tuple[float, float]] = {
        "VIXCLS": (0.0, 150.0),
        "GS10": (-5.0, 25.0),
        "GS1M": (-5.0, 25.0),
    }

    work = macro[["series_id", "date", "value"]].copy()
    work["value"] = pd.to_numeric(work["value"], errors="coerce")

    flagged: List[pd.DataFrame] = []
    for sid, df_s in work.groupby("series_id"):
        if sid in ranges:
            lo, hi = ranges[sid]
            bad = df_s[(df_s["value"].notna()) & ((df_s["value"] < lo) | (df_s["value"] > hi))].copy()
            if not bad.empty:
                bad["range_lo"] = lo
                bad["range_hi"] = hi
                flagged.append(bad)

    if not flagged:
        return CheckResult(
            name="value_ranges",
            dataset=dataset,
            status="PASS",
            message="All values are within reasonable ranges (for known series).",
            metrics={"ranges": ranges, "flagged_rows": 0},
            n_affected=0,
            sample=None,
        )

    out = pd.concat(flagged, ignore_index=True)
    n_bad = int(len(out))

    # Range violations are usually a unit issue => WARN.
    return CheckResult(
        name="value_ranges",
        dataset=dataset,
        status="WARN",
        message="Out-of-range macro values detected for known series. Verify units.",
        metrics={"ranges": ranges, "flagged_rows": n_bad},
        n_affected=n_bad,
        sample=_as_records(out[["series_id", "date", "value", "range_lo", "range_hi"]]),
    )


def _check_macro_spikes(macro: pd.DataFrame) -> CheckResult:
    dataset = "macro_daily"
    if macro.empty:
        return CheckResult(
            name="sudden_spikes",
            dataset=dataset,
            status="SKIP",
            message="No rows available in the requested window.",
            metrics={},
        )

    work = macro[["series_id", "date", "value"]].copy()
    work["date"] = pd.to_datetime(work["date"], errors="coerce")
    work["value"] = pd.to_numeric(work["value"], errors="coerce")
    work = work.sort_values(["series_id", "date"]).dropna(subset=["date"])  # keep NaN value for missing check

    flagged_rows: List[pd.DataFrame] = []
    for sid, df_s in work.groupby("series_id"):
        x = df_s[["date", "value"]].copy()
        x["delta"] = x["value"].diff()

        delta = x["delta"].dropna()
        if len(delta) < 20:
            continue

        med = float(delta.median())
        mad = float((delta - med).abs().median())
        if mad == 0 or np.isnan(mad):
            continue

        # Robust z-score using MAD (approx. normal-consistent scaling).
        z = 0.6745 * (x["delta"] - med) / mad
        x["z_delta"] = z

        bad = x[(x["z_delta"].abs() > 12) & (x["z_delta"].notna())].copy()
        if not bad.empty:
            bad["series_id"] = sid
            flagged_rows.append(bad)

    if not flagged_rows:
        return CheckResult(
            name="sudden_spikes",
            dataset=dataset,
            status="PASS",
            message="No abnormal spikes detected in macro changes (robust z-score on first differences).",
            metrics={"z_threshold": 12, "flagged_rows": 0},
            n_affected=0,
            sample=None,
        )

    out = pd.concat(flagged_rows, ignore_index=True)
    n_bad = int(len(out))

    return CheckResult(
        name="sudden_spikes",
        dataset=dataset,
        status="WARN",
        message="Abnormal spikes detected in macro changes (robust z-score on first differences).",
        metrics={"z_threshold": 12, "flagged_rows": n_bad},
        n_affected=n_bad,
        sample=_as_records(out[["series_id", "date", "value", "delta", "z_delta"]]),
    )
