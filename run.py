"""Mini-Factory entrypoint (Step 1 ~ Step 8).

This repository is designed to satisfy the assignment's emphasis on **process quality**
(design · reproducibility · operations).

Implemented steps:
- Step 1: one-line runnable CLI + run archive (`runs/<run_id>/...`)
- Step 2: schema-first SQLite data layer
- Step 3: ingest **two different public data sources** (prices + macro)
- Step 4: data quality checks (>=5) + saved quality report
- Step 5: feature engineering into `features_daily`
- Step 6: strategy weight generation into `strategy_weights_daily`
    - Cross-sectional momentum (walk-forward parameter selection)
- Step 7: daily backtest (cost/slippage/turnover) from stored weights + prices
- Step 8: auto-generate 1-page Markdown report (metrics + plots)

Example (one-line run):
    python run.py --start 2015-01-01 --end 2025-12-01 --update

Artifacts:
    runs/<run_id>/
      params.json
      logs.txt
      artifacts/
        ingest_summary.json
        quality_report.json
        features_summary.json
        weights_*.csv
        strategies_summary.json
        backtest_*_daily.csv
        backtest_metrics.json
        equity_curve_net.png
        drawdown_net.png
        report.md
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

# Ensure `src/` is importable when running `python run.py` from repo root.
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    DEFAULT_MACRO_SERIES,
    DEFAULT_MOMENTUM_REBALANCE,
    DEFAULT_MOMENTUM_UNIVERSE,
    DEFAULT_TICKERS,
    DEFAULT_WALKFORWARD_TRAIN_YEARS,
)
from src.data.ingest import ingest_prices_and_macro  # noqa: E402
from src.data.quality import render_quality_report_md, run_quality_checks  # noqa: E402
from src.db.store import SQLiteStore  # noqa: E402
from src.features import FeatureConfig, build_and_store_features  # noqa: E402
from src.logging_utils import setup_logger  # noqa: E402
from src.paths import ensure_dir, get_default_db_path, get_runs_dir  # noqa: E402
from src.strategies.momentum import (  # noqa: E402
    MomentumConfig,
    generate_momentum_weights_walkforward,
)


from src.backtest.config import BacktestConfig  # noqa: E402
from src.backtest.engine import run_backtests, compute_benchmark  # noqa: E402
from src.backtest.metrics import compute_benchmark_relative_metrics  # noqa: E402
from src.report.plots import plot_drawdowns, plot_equity_curves  # noqa: E402
from src.report.render_md import render_report_md  # noqa: E402

def _make_run_id() -> str:
    """Timestamp-based run id for stable sorting + uniqueness."""
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    # A short suffix prevents collisions in fast repeated runs.
    import secrets

    suffix = secrets.token_hex(3)  # 6 hex chars
    return f"{ts}_{suffix}"


def parse_args(argv: List[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Mini-Factory (Step 1~6)")

    # --- global window & operational flags ---
    p.add_argument(
        "--start",
        type=str,
        required=True,
        help="Start date (YYYY-MM-DD) for the project window.",
    )
    p.add_argument(
        "--end",
        type=str,
        required=True,
        help="End date (YYYY-MM-DD) for the project window.",
    )
    p.add_argument(
        "--update",
        action="store_true",
        help=(
            "If set, performs network ingestion using incremental cursors in load_state. "
            "If not set, uses existing DB only (no network calls)."
        ),
    )

    # --- data sources ---
    p.add_argument(
        "--tickers",
        type=str,
        default=",".join(DEFAULT_TICKERS),
        help="Comma-separated tickers for price ingestion (e.g., SPY,IEF,QQQ).",
    )
    p.add_argument(
        "--macro_series",
        type=str,
        default=",".join(DEFAULT_MACRO_SERIES),
        help="Comma-separated FRED series ids (e.g., GS10,GS1M,VIXCLS).",
    )

    # --- step 6: momentum strategy params ---
    p.add_argument(
        "--momentum_universe",
        type=str,
        default=",".join(DEFAULT_MOMENTUM_UNIVERSE),
        help="Comma-separated tickers for cross-sectional momentum universe.",
    )
    p.add_argument(
        "--rebalance",
        type=str,
        default=DEFAULT_MOMENTUM_REBALANCE,
        choices=["D", "M", "Q"],
        help="Momentum rebalance frequency: D(daily), M(month-end), Q(quarter-end).",
    )
    p.add_argument(
        "--train_years",
        type=int,
        default=DEFAULT_WALKFORWARD_TRAIN_YEARS,
        help="Walk-forward training window length in years (momentum strategy).",
    )

    # --- step 7/8: backtest + report params ---
    p.add_argument(
        "--cost_bps",
        type=float,
        default=5.0,
        help="Transaction cost in bps (applied on daily turnover).",
    )
    p.add_argument(
        "--slippage_bps",
        type=float,
        default=5.0,
        help="Slippage in bps (applied on daily turnover).",
    )
    p.add_argument(
        "--initial_capital",
        type=float,
        default=1_000_000.0,
        help="Initial capital for equity curve (reporting only).",
    )


    # --- ops ---
    p.add_argument(
        "--db_path",
        type=str,
        default=str(get_default_db_path()),
        help="SQLite DB path (default: data/mini_factory.sqlite).",
    )
    p.add_argument(
        "--log_level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level.",
    )

    return p.parse_args(argv)


def main(argv: List[str]) -> int:
    args = parse_args(argv)

    run_id = _make_run_id()
    runs_dir = get_runs_dir()
    run_dir = runs_dir / run_id
    artifacts_dir = run_dir / "artifacts"

    ensure_dir(artifacts_dir)

    logger = setup_logger(
        name="mini_factory",
        log_file=run_dir / "logs.txt",
        level=args.log_level,
    )

    # Save parameters for reproducibility.
    params_path = run_dir / "params.json"
    params: Dict[str, Any] = {
        "run_id": run_id,
        "utc_time": datetime.now(timezone.utc).isoformat(),
        "args": vars(args),
    }
    params_path.write_text(json.dumps(params, indent=2), encoding="utf-8")

    logger.info("Run started: %s", run_id)
    logger.info("Params saved: %s", params_path)

    # Ensure DB schema exists.
    db_path = Path(args.db_path)
    ensure_dir(db_path.parent)

    store = SQLiteStore(db_path)

    try:
        store.ensure_schema()

        # Normalize inputs
        tickers_user = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
        macro_series = [s.strip().upper() for s in args.macro_series.split(",") if s.strip()]
        momentum_universe = [t.strip().upper() for t in args.momentum_universe.split(",") if t.strip()]

        # Make sure ingestion universe covers all strategy needs.
        tickers = sorted(set(tickers_user + momentum_universe))

        logger.info("DB: %s", db_path)
        logger.info("Tickers (union): %s", tickers)
        logger.info("Macro series: %s", macro_series)

        # Step 3: ingestion (two sources). If --update is not set, this is a no-op and uses existing DB.
        summary = ingest_prices_and_macro(
            store=store,
            tickers=tickers,
            macro_series=macro_series,
            start=args.start,
            end=args.end,
            update=args.update,
            logger=logger,
        )
        out_path = artifacts_dir / "ingest_summary.json"
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        logger.info("Ingestion summary saved: %s", out_path)

        # Step 4: data quality checks (>=5; report saved as artifacts)
        quality = run_quality_checks(
            store=store,
            start=args.start,
            end=args.end,
            tickers=tickers,
            macro_series=macro_series,
            logger=logger,
        )
        q_json_path = artifacts_dir / "quality_report.json"
        q_json_path.write_text(json.dumps(quality, indent=2), encoding="utf-8")
        logger.info("Quality report saved: %s", q_json_path)

        q_md_path = artifacts_dir / "quality_report.md"
        q_md_path.write_text(render_quality_report_md(quality), encoding="utf-8")
        logger.info("Quality report (md) saved: %s", q_md_path)

        # Step 5: feature engineering
        feat_summary = build_and_store_features(
            store=store,
            tickers=tickers,
            macro_series=macro_series,
            start=args.start,
            end=args.end,
            logger=logger,
            cfg=FeatureConfig(),
        )
        feat_path = artifacts_dir / "features_summary.json"
        feat_path.write_text(json.dumps(feat_summary, indent=2), encoding="utf-8")
        logger.info("Features summary saved: %s", feat_path)

        # Step 6: strategy weights (momentum only)
        strat_summaries: Dict[str, Any] = {}

        try:
            cfg = MomentumConfig(
                universe=tuple(momentum_universe),
                rebalance=str(args.rebalance),
                train_years=int(args.train_years),
            )
            w, s = generate_momentum_weights_walkforward(
                store=store,
                start=args.start,
                end=args.end,
                cfg=cfg,
                logger=logger,
            )
            w_path = artifacts_dir / "weights_momentum_walkforward.csv"
            w.to_csv(w_path, index=False)
            logger.info("Momentum weights saved: %s", w_path)

            # Save walk-forward selection detail separately (readability).
            sel = s.get("year_selection", [])
            sel_path = artifacts_dir / "walkforward_momentum_selection.json"
            sel_path.write_text(json.dumps(sel, indent=2), encoding="utf-8")
            logger.info("Walk-forward selection saved: %s", sel_path)

            strat_summaries[s.get("strategy_id", "momentum_walkforward_v1")] = {
                k: v for k, v in s.items() if k != "year_selection"
            }
        except Exception as e:
            logger.error("[strategy:momentum] failed: %s", str(e))
            logger.error("Traceback:\n%s", traceback.format_exc())
            strat_summaries["momentum_walkforward_v1"] = {"status": "error", "error": str(e)}
            raise RuntimeError("Momentum strategy failed or produced no usable data.")

        strat_path = artifacts_dir / "strategies_summary.json"
        strat_path.write_text(json.dumps(strat_summaries, indent=2), encoding="utf-8")
        logger.info("Strategies summary saved: %s", strat_path)


        # Step 7: backtest (cost/slippage/turnover)
        bt_cfg = BacktestConfig(
            cost_bps=float(args.cost_bps),
            slippage_bps=float(args.slippage_bps),
            initial_capital=float(args.initial_capital),
        )

        # Benchmark (SPY)
        benchmark_ticker = "SPY"
        bm_bt, bm_metrics = compute_benchmark(store, benchmark_ticker, args.start, args.end, bt_cfg)
        bm_returns = bm_bt["return"] if not bm_bt.empty else None
        logger.info("Benchmark (%s) computed: CAGR=%.2f%%, Sharpe=%.3f", benchmark_ticker, bm_metrics.get("cagr", 0) * 100, bm_metrics.get("sharpe", 0))

        strategy_ids = [sid for sid, s in strat_summaries.items() if isinstance(s, dict) and s.get("status") == "ok"]
        if not strategy_ids:
            logger.warning("No successful strategies to backtest; skipping Step 7/8.")
        else:
            bt_map, trades_map, metrics_map = run_backtests(
                store=store,
                strategy_ids=strategy_ids,
                start=args.start,
                end=args.end,
                cfg=bt_cfg,
                logger=logger,
            )

            # Add benchmark-relative metrics
            for sid in strategy_ids:
                bt = bt_map.get(sid)
                if bt is not None and not bt.empty and bm_returns is not None:
                    rel = compute_benchmark_relative_metrics(bt["net_return"], bm_returns)
                    metrics_map[sid].update(rel)

            # Save per-strategy backtest outputs
            metrics_path = artifacts_dir / "backtest_metrics.json"
            metrics_path.write_text(json.dumps(metrics_map, indent=2), encoding="utf-8")
            logger.info("Backtest metrics saved: %s", metrics_path)

            for sid in strategy_ids:
                bt = bt_map.get(sid)
                if bt is not None and hasattr(bt, "empty") and not bt.empty:
                    bt_path = artifacts_dir / f"backtest_{sid}_daily.csv"
                    bt.to_csv(bt_path)
                    logger.info("Backtest daily saved: %s", bt_path)

                trades = trades_map.get(sid)
                if trades is not None and hasattr(trades, "empty") and not trades.empty:
                    tr_path = artifacts_dir / f"backtest_{sid}_trades.csv"
                    trades.to_csv(tr_path, index=False)
                    logger.info("Backtest trades saved: %s", tr_path)

            # Build plot inputs (include benchmark)
            equity_map = {}
            dd_map = {}
            if not bm_bt.empty:
                equity_map[f"{benchmark_ticker} (BM)"] = bm_bt["equity"]
                dd_map[f"{benchmark_ticker} (BM)"] = bm_bt["drawdown"]
            for sid in strategy_ids:
                bt = bt_map.get(sid)
                if bt is None or not hasattr(bt, "empty") or bt.empty:
                    continue
                if "equity_net" in bt.columns:
                    equity_map[sid] = bt["equity_net"]
                if "drawdown_net" in bt.columns:
                    dd_map[sid] = bt["drawdown_net"]

            # Step 8: 1-page report (markdown)
            equity_png = artifacts_dir / "equity_curve_net.png"
            dd_png = artifacts_dir / "drawdown_net.png"
            plot_equity_curves(equity_map, equity_png)
            plot_drawdowns(dd_map, dd_png)

            report_md = render_report_md(
                run_meta={
                    "run_id": run_id,
                    "start": args.start,
                    "end": args.end,
                    "strategy_ids": strategy_ids,
                    "cost_bps": bt_cfg.cost_bps,
                    "slippage_bps": bt_cfg.slippage_bps,
                    "initial_capital": bt_cfg.initial_capital,
                },
                metrics_map=metrics_map,
                plot_filenames={
                    "equity_curve": equity_png.name,
                    "drawdown": dd_png.name,
                },
                benchmark_metrics=bm_metrics,
            )
            report_path = artifacts_dir / "report.md"
            report_path.write_text(report_md, encoding="utf-8")
            logger.info("Report saved: %s", report_path)

        logger.info("Run finished successfully: %s", run_id)
        return 0

    except Exception as e:
        # Log full traceback for "fail readable" requirement.
        logger.error("Run failed: %s", str(e))
        logger.error("Traceback:\n%s", traceback.format_exc())
        return 1

    finally:
        store.close()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
