"""
Shared helpers of the plot scripts: reading the result CSV files and saving a figure.
"""

import sys
from pathlib import Path
from typing import Any

EXPERIMENT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = Path(__file__).resolve().parent / "output"

sys.path.insert(0, str(EXPERIMENT_DIR))


def save(fig: Any, name: str, dpi: int = 200, pad_inches: float = 0.1) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / name
    fig.savefig(path, bbox_inches="tight", pad_inches=pad_inches, dpi=dpi)
    print(f"Saved {path}")
    return path


def read_results(experiment: str) -> list[dict[str, Any]]:
    """
    Reads results/<experiment>.csv (see results/README.md).

    Returns:
        list[dict[str, Any]]: One row per run, with `size` and `seed` as int (or None) and `test_regret` as float.
    """
    import csv

    with open(EXPERIMENT_DIR / "results" / f"{experiment}.csv") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["size"] = int(row["size"]) if row["size"] else None
        row["seed"] = int(row["seed"])
        row["test_regret"] = float(row["test_regret"])
    return rows
