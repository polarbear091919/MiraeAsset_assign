# Mini-Factory Report

- Generated: **2025-12-17 06:44:55 UTC**
- Backtest window: **2000-01-01 ~ 2024-12-01**
- Benchmark: **SPY**
- Strategies: **momentum_walkforward_v1**
- Cost model: cost=5.0 bps, slippage=5.0 bps (applied on turnover)

## Performance summary (net)

| Strategy | Cumulative | CAGR | Sharpe | MDD | Excess CAGR | Info Ratio | Beta |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **SPY (BM)** | 574.24% | 7.98% | 0.484 | -55.19% | - | - | 1.00 |
| momentum_walkforward_v1 | 840.81% | 9.43% | 0.591 | -44.54% | 0.72% | 0.145 | 0.83 |

## Equity curve (net)

![Equity Curve](equity_curve_net.png)

## Drawdown (net)

![Drawdown](drawdown_net.png)

## Quick interpretation

- Best risk-adjusted result (Sharpe) in this run: **momentum_walkforward_v1** (Sharpe=0.591).
- Turnover (avg daily) for momentum_walkforward_v1: 0.89%; costs scale with turnover by design.

## Limitations & improvement directions

- Macro data publication timing is simplified (we use daily alignment / forward-fill).
- Cost/slippage is a fixed bps model; can be extended with spread/volume-based cost modeling.
- Universe is limited to a small ETF set for reproducibility; can be expanded.
- Robustness: add parameter sensitivity and sub-period analysis.
