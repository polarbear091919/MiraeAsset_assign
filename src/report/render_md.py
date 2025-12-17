"""Markdown report generator (Step 8).

Requirement:
- 1-page report (Markdown/HTML/Excel) including:
  - cumulative return
  - annual return / Sharpe / MDD
  - turnover
  - brief interpretation + limitations / improvement directions

We generate a *single* report.md per run.
If multiple strategies are executed, we show a comparison table and overlay plots.
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from typing import Any, Dict, List, Optional

import pandas as pd


def _fmt_pct(x: Any, digits: int = 2) -> str:
    try:
        if x is None:
            return ""
        if pd.isna(x):
            return ""
        return f"{float(x)*100:.{digits}f}%"
    except Exception:
        return str(x)


def _fmt_float(x: Any, digits: int = 3) -> str:
    try:
        if x is None:
            return ""
        if pd.isna(x):
            return ""
        return f"{float(x):.{digits}f}"
    except Exception:
        return str(x)


def _md_table(headers: List[str], rows: List[List[str]]) -> str:
    lines = []
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for r in rows:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def build_metrics_table(
    metrics_map: Dict[str, Dict[str, Any]],
    benchmark_metrics: Optional[Dict[str, Any]] = None,
) -> str:
    """Convert metrics_map to a markdown table with optional benchmark row."""
    headers = [
        "Strategy",
        "Cumulative",
        "CAGR",
        "Sharpe",
        "MDD",
        "Excess CAGR",
        "Info Ratio",
        "Beta",
    ]
    rows: List[List[str]] = []

    # Benchmark row first
    if benchmark_metrics:
        rows.append([
            f"**{benchmark_metrics.get('ticker', 'BM')} (BM)**",
            _fmt_pct(benchmark_metrics.get("cumulative_return")),
            _fmt_pct(benchmark_metrics.get("cagr")),
            _fmt_float(benchmark_metrics.get("sharpe"), 3),
            _fmt_pct(benchmark_metrics.get("mdd")),
            "-", "-", "1.00",
        ])

    for sid, m in metrics_map.items():
        if m.get("status") != "ok":
            rows.append([sid] + ["N/A"] * 7)
            continue

        rows.append([
            sid,
            _fmt_pct(m.get("cumulative_return_net")),
            _fmt_pct(m.get("cagr_net")),
            _fmt_float(m.get("sharpe_net"), 3),
            _fmt_pct(m.get("mdd_net")),
            _fmt_pct(m.get("excess_cagr")),
            _fmt_float(m.get("information_ratio"), 3),
            _fmt_float(m.get("beta"), 2),
        ])

    return _md_table(headers, rows)


def _auto_interpretation(metrics_map: Dict[str, Dict[str, Any]]) -> str:
    """Small auto-generated commentary to keep the report concise."""
    ok = {k: v for k, v in metrics_map.items() if v.get("status") == "ok"}
    if not ok:
        return "- No successful strategy backtest results were produced."

    # Pick "best" by Sharpe
    best = sorted(ok.items(), key=lambda kv: (kv[1].get("sharpe_net", float("-inf"))), reverse=True)[0]
    sid, m = best
    msg = []
    msg.append(f"- Best risk-adjusted result (Sharpe) in this run: **{sid}** (Sharpe={_fmt_float(m.get('sharpe_net'),3)}).")
    # Mention turnover driver
    if m.get("avg_daily_turnover") is not None:
        msg.append(f"- Turnover (avg daily) for {sid}: {_fmt_pct(m.get('avg_daily_turnover'),2)}; costs scale with turnover by design.")
    return "\n".join(msg)


def render_report_md(
    run_meta: Dict[str, Any],
    metrics_map: Dict[str, Dict[str, Any]],
    plot_filenames: Dict[str, str],
    benchmark_metrics: Optional[Dict[str, Any]] = None,
) -> str:
    """Render the final 1-page markdown report."""
    now = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")

    lines: List[str] = []
    lines.append("# Mini-Factory Report")
    lines.append("")
    lines.append(f"- Generated: **{now}**")
    lines.append(f"- Backtest window: **{run_meta.get('start')} ~ {run_meta.get('end')}**")
    lines.append(f"- Benchmark: **{benchmark_metrics.get('ticker', 'N/A')}**" if benchmark_metrics else "- Benchmark: **N/A**")
    lines.append(f"- Strategies: **{', '.join(run_meta.get('strategy_ids', [])) or 'N/A'}**")
    lines.append(f"- Cost model: cost={run_meta.get('cost_bps')} bps, slippage={run_meta.get('slippage_bps')} bps (applied on turnover)")
    lines.append("")
    lines.append("## Performance summary (net)")
    lines.append("")
    lines.append(build_metrics_table(metrics_map, benchmark_metrics))
    lines.append("")

    # Plots
    if plot_filenames.get("equity_curve"):
        lines.append("## Equity curve (net)")
        lines.append("")
        lines.append(f"![Equity Curve]({plot_filenames['equity_curve']})")
        lines.append("")

    if plot_filenames.get("drawdown"):
        lines.append("## Drawdown (net)")
        lines.append("")
        lines.append(f"![Drawdown]({plot_filenames['drawdown']})")
        lines.append("")

    lines.append("## Quick interpretation")
    lines.append("")
    lines.append(_auto_interpretation(metrics_map))
    lines.append("")

    lines.append("## Limitations & improvement directions")
    lines.append("")
    lines.append("- Macro data publication timing is simplified (we use daily alignment / forward-fill).")
    lines.append("- Cost/slippage is a fixed bps model; can be extended with spread/volume-based cost modeling.")
    lines.append("- Universe is limited to a small ETF set for reproducibility; can be expanded.")
    lines.append("- Robustness: add parameter sensitivity and sub-period analysis.")
    lines.append("")

    return "\n".join(lines)
