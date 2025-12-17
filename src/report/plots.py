"""Plot utilities for Step 8 report.

We save plots as PNG into runs/<run_id>/artifacts/ so the report markdown can
reference them with relative paths.

We intentionally use matplotlib only (lightweight dependency).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import matplotlib.pyplot as plt
import pandas as pd


def plot_equity_curves(
    equity_map: Dict[str, pd.Series],
    out_path: Path,
    title: str = "Cumulative Portfolio Value",
    ylabel: str = "Portfolio Value ($)",
) -> None:
    """Plot multiple equity curves on one figure."""
    if not equity_map:
        return

    plt.figure(figsize=(10, 5))
    for name, s in equity_map.items():
        if s is None or len(s) == 0:
            continue
        plt.plot(s.index, s.values, label=name)

    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_drawdowns(
    dd_map: Dict[str, pd.Series],
    out_path: Path,
    title: str = "Drawdown (Net)",
    ylabel: str = "Drawdown",
) -> None:
    """Plot multiple drawdown series on one figure."""
    if not dd_map:
        return

    plt.figure(figsize=(10, 4))
    for name, s in dd_map.items():
        if s is None or len(s) == 0:
            continue
        plt.plot(s.index, s.values, label=name)

    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()
