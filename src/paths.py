"""Path utilities.

The goal is to make the project runnable from the repository root without
assuming a specific working directory structure.
"""

from __future__ import annotations

from pathlib import Path


def get_project_root() -> Path:
    # `src/paths.py` -> project root is two levels up: mini_factory/
    return Path(__file__).resolve().parents[1]


def get_data_dir() -> Path:
    return get_project_root() / "data"


def get_runs_dir() -> Path:
    return get_project_root() / "runs"


def get_default_db_path() -> Path:
    return get_data_dir() / "mini_factory.sqlite"


def ensure_dir(path: Path) -> None:
    """Create directory (if missing).

    If `path` points to a file, call this with its parent.
    """
    path.mkdir(parents=True, exist_ok=True)
